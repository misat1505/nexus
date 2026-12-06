#!/usr/bin/env python3
"""
Charts and tables for the thesis "Analysis of the impact of selected rendering
strategies on Core Web Vitals metrics in web applications".

Input : benchmarks/benchmark-output/lighthouse-runs/<runId>/   (output of benchmark-sites.ts)
Output: visualization/plots/<runId>/aplikacje/<app>/*.png   (one app, all its strategies)
        visualization/plots/<runId>/przekrojowe/*.png       (all apps together)
        visualization/plots/<runId>/tables/*.csv

The analysis is robust and meant for small samples (10 runs per site x profile):

  1. central value      : median of the runs (no runs are discarded)
  2. CI of one median   : exact distribution-free CI from order statistics
  3. CI of derived stats: percentile bootstrap of medians, resampling whole runs
                          (the same run indices for all metrics of one run)
  4. strategy vs strategy: exact permutation Mann-Whitney test, Cliff's delta,
                          Hodges-Lehmann shift, Holm correction
  5. additivity         : D = observed - (cpu_only + net_only - baseline) in
                          milliseconds with a bootstrap CI (+ relative deviation)

Usage:
    uv run generate_plots.py                       # latest run
    uv run generate_plots.py --run 2026-10-30T14-26-56-144Z
    uv run generate_plots.py --only apps           # per-application charts only
    uv run generate_plots.py --formats png,pdf --boot 10000

All logs are in English; all text on the charts is in Polish. See README.md.

Definitions
-----------
Baseline profile   : 1x CPU, 100 Mbps (best case).
Stress levels      : CPU -> 2x, 3x, 4x, 6x CPU at 100 Mbps
                     NET -> 10 Mbps, 1 Mbps, 100 kbps at 1x CPU
Combined profiles  : 2x CPU + 10 Mbps, 3x CPU + 1 Mbps, 4x CPU + 100 kbps
Retention q        : min(1, median_baseline / median_level) for one metric and level
                     (q = 0.5: the metric got 2x slower; capped because "faster than
                     baseline" under stress is noise).
Resilience R       : geometric mean of q over all stress levels of one axis (CPU or
                     NET) and over LCP, FCP, SI, TTI. 100% = no degradation.
                     TBT / CLS / TTFB are not part of R (TBT ~ 0 at baseline).
Additivity models  : additive       b + (m_c - b) + (m_n - b)
                     multiplicative m_c * m_n / b
                     bottleneck     max(m_c, m_n)
"""

from __future__ import annotations

import argparse
import copy
import csv
import itertools
import json
import logging
import math
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from math import comb
from pathlib import Path
from urllib.parse import urlparse

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

log = logging.getLogger("plots")

HERE = Path(__file__).resolve().parent
DEFAULT_RUNS_DIR = HERE.parent / "benchmark-output" / "lighthouse-runs"
DEFAULT_OUT_DIR = HERE / "plots"

# ─── configuration (extend here when new sites are added) ─────────────────────

# site id -> (application, label shown on charts). Unknown sites fall back to
# (site id, site id), so adding a site to the benchmark never breaks this script.
SITE_META: dict[str, tuple[str, str]] = {
    "linkup-next": ("Nexus", "Nexus (Next.js, SSG)"),
    "linkup-frontend": ("Nexus", "Nexus (React, CSR)"),
    "linea-csr": ("Linea", "Linea (CSR)"),
    "linea-next": ("Linea", "Linea (Next.js)"),
    "pokedex-csr": ("Pokédex", "Pokédex CSR"),
    "pokedex-ssr": ("Pokédex", "Pokédex SSR"),
    "pokedex-ssg": ("Pokédex", "Pokédex SSG"),
    "react-router-ssr": ("React Router", "React Router SSR"),
    "react-router-csr": ("React Router", "React Router CSR"),
}

# site id -> technology shown next to the strategy name in legends and axis labels
SITE_TECH: dict[str, str] = {
    "linkup-next": "Next.js",
    "linkup-frontend": "React",
}

STRATEGY_ORDER = ["csr", "ssr", "ssg"]
STRATEGY_STYLE = {
    # Okabe-Ito colour-blind safe palette
    "csr": {
        "name": "CSR",
        "long": "CSR (renderowanie po stronie klienta)",
        "color": "#D55E00",
    },
    "ssr": {
        "name": "SSR",
        "long": "SSR (renderowanie po stronie serwera)",
        "color": "#0072B2",
    },
    "ssg": {"name": "SSG", "long": "SSG (generowanie statyczne)", "color": "#009E73"},
}
APP_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "h"]

# (metric id, full Polish name, short name)
METRICS: dict[str, tuple[str, str]] = {
    "largest-contentful-paint": ("Largest Contentful Paint", "LCP"),
    "first-contentful-paint": ("First Contentful Paint", "FCP"),
    "speed-index": ("Speed Index", "SI"),
    "total-blocking-time": ("Total Blocking Time", "TBT"),
    "max-potential-fid": ("Max Potential FID", "MPFID"),
    "cumulative-layout-shift": ("Cumulative Layout Shift", "CLS"),
    "interactive": ("Time to Interactive", "TTI"),
    "server-response-time": ("Czas odpowiedzi serwera", "TTFB"),
}
CORE_METRICS = [
    "largest-contentful-paint",
    "first-contentful-paint",
    "speed-index",
    "interactive",
]
LCP = "largest-contentful-paint"

COMBINED_MARKERS = ["o", "s", "^", "D", "v"]
MODEL_NAMES = {
    "add": "Model addytywny",
    "mult": "Model multiplikatywny",
    "max": "Model wąskiego gardła",
}
MODEL_COLORS = {"add": "#4C78A8", "mult": "#B279A2", "max": "#F58518"}

ADDITIVE_TOLERANCE = 0.15  # |observed / sum - 1| <= tolerance is "practically additive"


# ─── data model ───────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Profile:
    id: str
    cpu: int
    kbps: int
    group: str


@dataclass
class Site:
    id: str
    url: str
    mode: str
    app: str
    label: str
    # profile id -> metric id -> per-run values (successful runs only)
    runs: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)


@dataclass
class Dataset:
    run_id: str
    sites: list[Site]
    profiles: dict[str, Profile]
    baseline: Profile
    cpu_levels: list[Profile]  # increasing CPU slowdown at baseline network
    net_levels: list[Profile]  # decreasing bandwidth at baseline CPU
    combined: list[Profile]  # both degraded
    by_key: dict[tuple[int, int], Profile]
    apps: list[str]

    def mean(self, site: Site, profile: Profile, metric: str) -> float:
        return float(np.mean(site.runs[profile.id][metric]))

    def std(self, site: Site, profile: Profile, metric: str) -> float:
        v = site.runs[profile.id][metric]
        return float(np.std(v, ddof=1)) if len(v) > 1 else 0.0

    def array(self, site: Site, profile: Profile, metric: str) -> np.ndarray:
        return site.runs[profile.id][metric]


def pick_run_dir(runs_dir: Path, run: str | None) -> Path:
    if run:
        d = runs_dir / run
        if not d.is_dir():
            sys.exit(f"Run directory not found: {d}")
        return d
    candidates = (
        sorted(p for p in runs_dir.iterdir() if p.is_dir()) if runs_dir.is_dir() else []
    )
    if not candidates:
        sys.exit(f"No runs found in {runs_dir}")
    return candidates[-1]


def load_dataset(run_dir: Path) -> Dataset:
    files = sorted(run_dir.glob("*/*/*.json"))
    if not files:
        sys.exit(
            f"No result files found in {run_dir} (expected <mode>/<site>/<profile>.json)"
        )
    log.info("Loading %d result files from %s", len(files), run_dir)

    sites: dict[str, Site] = {}
    profiles: dict[str, Profile] = {}

    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        s, p = d["site"], d["profile"]
        profile = Profile(
            id=p["id"],
            cpu=int(p["cpuSlowdownMultiplier"]),
            kbps=int(p["network"]["downloadThroughputKbps"]),
            group=p.get("group", ""),
        )
        profiles[profile.id] = profile

        ok_runs = [r for r in d["runs"] if r.get("ok") and r.get("metrics")]
        if len(ok_runs) < len(d["runs"]):
            log.warning(
                "%s / %s: %d of %d runs failed and were skipped",
                s["id"],
                profile.id,
                len(d["runs"]) - len(ok_runs),
                len(d["runs"]),
            )
        if any(r.get("redirected") for r in d["runs"]):
            log.warning(
                "%s / %s: some runs were redirected away from the requested URL",
                s["id"],
                profile.id,
            )
        if not ok_runs:
            log.warning("%s / %s: no successful runs, skipping", s["id"], profile.id)
            continue

        app, label = SITE_META.get(s["id"], (s["id"], s["id"]))
        site = sites.setdefault(
            s["id"],
            Site(id=s["id"], url=s["url"], mode=s["renderMode"], app=app, label=label),
        )
        site.runs[profile.id] = {
            m: np.array(
                [
                    r["metrics"][m]["value"]
                    for r in ok_runs
                    if r["metrics"][m]["value"] is not None
                ],
                dtype=float,
            )
            for m in METRICS
        }

    # structure of the experiment, derived from the data
    base_kbps = max(p.kbps for p in profiles.values())
    by_key = {(p.cpu, p.kbps): p for p in profiles.values()}
    baseline = by_key.get((1, base_kbps))
    if baseline is None:
        sys.exit("Baseline profile (1x CPU, best network) not found in the data")
    cpu_levels = sorted(
        (p for p in profiles.values() if p.kbps == base_kbps and p.cpu > 1),
        key=lambda p: p.cpu,
    )
    net_levels = sorted(
        (p for p in profiles.values() if p.cpu == 1 and p.kbps < base_kbps),
        key=lambda p: -p.kbps,
    )
    combined = sorted(
        (p for p in profiles.values() if p.cpu > 1 and p.kbps < base_kbps),
        key=lambda p: (p.cpu, -p.kbps),
    )

    complete: list[Site] = []
    needed = [baseline, *cpu_levels, *net_levels, *combined]
    for site in sites.values():
        missing = [p.id for p in needed if p.id not in site.runs]
        if missing:
            log.warning(
                "Skipping site %s: missing profiles %s", site.id, ", ".join(missing)
            )
        else:
            complete.append(site)
    if not complete:
        sys.exit("No site has a complete set of profiles")

    complete.sort(
        key=lambda s: (
            STRATEGY_ORDER.index(s.mode) if s.mode in STRATEGY_ORDER else 99,
            s.app,
            s.label,
        )
    )
    apps: list[str] = []
    for s in complete:
        if s.app not in apps:
            apps.append(s.app)

    log.info(
        "Run %s: %d sites, %d profiles (baseline %s; CPU levels %s; NET levels %s; combined %s)",
        run_dir.name,
        len(complete),
        len(profiles),
        baseline.id,
        [p.cpu for p in cpu_levels],
        [p.kbps for p in net_levels],
        [p.id for p in combined],
    )
    for mode in STRATEGY_ORDER:
        names = [s.id for s in complete if s.mode == mode]
        log.info("  %s: %d sites (%s)", mode.upper(), len(names), ", ".join(names))
    return Dataset(
        run_dir.name,
        complete,
        profiles,
        baseline,
        cpu_levels,
        net_levels,
        combined,
        by_key,
        apps,
    )


# ─── formatting helpers (Polish typography on charts) ─────────────────────────


def pl(x: float, nd: int = 1) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def fmt_time(v: float, _pos: int | None = None) -> str:
    if v >= 1000:
        sec = v / 1000
        # exact tick values (1,25 s) keep their decimals; measured values get one
        for nd in (0, 1, 2):
            if abs(sec - round(sec, nd)) < 1e-9:
                return f"{pl(sec, nd)} s"
        return f"{pl(sec, 1)} s"
    return f"{pl(v, 0)} ms"


def fmt_time_label(v: float) -> str:
    """Bar value label: two decimals below 10 s so that close bars stay distinguishable."""
    if v >= 1000:
        sec = v / 1000
        return f"{pl(sec, 2 if sec < 10 else 1)} s"
    return f"{pl(v, 0)} ms"


def fmt_pct(v: float, _pos: int | None = None) -> str:
    p = v * 100
    return f"{pl(p, 0 if p >= 10 or p == int(p) else 1)} %"


def fmt_ratio(v: float, _pos: int | None = None) -> str:
    return f"{pl(v, 0 if v >= 10 or v == int(v) else 1)}×"


def fmt_kbps(v: float, _pos: int | None = None) -> str:
    return f"{pl(v / 1000, 0)} Mb/s" if v >= 1000 else f"{pl(v, 0)} kb/s"


def setup_style() -> None:
    plt.rcParams.update(
        {
            "mathtext.fontset": "dejavusans",
            "mathtext.default": "regular",
            "figure.dpi": 100,
            "savefig.dpi": 300,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#dddddd",
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def strat_color(site: Site) -> str:
    return STRATEGY_STYLE.get(site.mode, {"color": "#777777"})["color"]


def app_marker(ds: Dataset, site: Site) -> str:
    return APP_MARKERS[ds.apps.index(site.app) % len(APP_MARKERS)]


def strategy_handles(ds: Dataset) -> list[Patch]:
    modes = [m for m in STRATEGY_ORDER if any(s.mode == m for s in ds.sites)]
    return [
        Patch(facecolor=STRATEGY_STYLE[m]["color"], label=STRATEGY_STYLE[m]["long"])
        for m in modes
    ]


class Saver:
    def __init__(
        self, out_dir: Path, formats: list[str], _root: Saver | None = None
    ) -> None:
        self.out_dir = out_dir
        self.formats = formats
        self._root = _root or self
        self.count = 0
        out_dir.mkdir(parents=True, exist_ok=True)

    def sub(self, *parts: str) -> Saver:
        return Saver(self.out_dir.joinpath(*parts), self.formats, self._root)

    def __call__(self, fig: plt.Figure, name: str) -> None:
        for fmt in self.formats:
            fig.savefig(self.out_dir / f"{name}.{fmt}", bbox_inches="tight")
        plt.close(fig)
        self._root.count += 1
        log.info("Saved %s", (self.out_dir / name).relative_to(self._root.out_dir))


# ─── per-application comparison (one app, several rendering strategies) ──────

STRATEGY_MARKERS = {"csr": "o", "ssr": "s", "ssg": "^"}
# stacked "sum of separate degradations": baseline, + CPU delta, + network delta
STACK_COLORS = ("#d9d9d9", "#8c8c8c", "#3d3d3d")


def slugify(text: str) -> str:
    norm = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", norm.lower()).strip("-")


def strat_name(site: Site) -> str:
    return STRATEGY_STYLE.get(site.mode, {"name": site.mode.upper()})["name"]


def strat_label(site: Site) -> str:
    """Strategy name with the technology when known, e.g. 'CSR (React)'."""
    tech = SITE_TECH.get(site.id)
    return f"{strat_name(site)} ({tech})" if tech else strat_name(site)


def frac(num: str, den: str) -> str:
    """Matplotlib mathtext fraction with upright text, e.g. SSR over CSR."""

    def up(t: str) -> str:
        return r"\mathrm{" + t.replace(" ", r"\ ") + "}"

    return r"$\frac{" + up(num) + "}{" + up(den) + "}$"


def site_host(site: Site) -> str:
    u = urlparse(site.url)
    return (u.netloc + u.path).rstrip("/")


def label_line_ends(
    ax: plt.Axes, x: float, items: list[tuple[float, str, str]], min_gap: float = 0.075
) -> None:
    """Direct value labels at the right end of lines on a log-y axis, nudged apart."""
    lo, hi = ax.get_ylim()
    span = math.log10(hi / lo)
    fracs = sorted(
        ((math.log10(y / lo) / span, txt, col) for y, txt, col in items),
        key=lambda t: t[0],
    )
    pos: list[float] = []
    for f, _, _ in fracs:
        pos.append(f if not pos else max(f, pos[-1] + min_gap))
    over = max(0.0, pos[-1] - 0.97) if pos else 0.0  # shift stack down if it overflows
    for p, (_, txt, col) in zip(pos, fracs):
        ax.text(
            x,
            lo * 10 ** ((p - over) * span),
            txt,
            color=col,
            fontsize=9,
            fontweight="bold",
            va="center",
            ha="left",
            clip_on=False,
        )


ALPHA = 0.05
TTI = "interactive"
OUTLIER_Z = (
    3.0  # robust z-score (|x - median| / (1.4826 * MAD)) above which a run is flagged
)
# two-sided alpha = 0.05 critical values of |Spearman rho| for small n (exact tables)
_SPEARMAN_CRIT = {5: 1.0, 6: 0.886, 7: 0.786, 8: 0.738, 9: 0.700, 10: 0.648}


def drift_crit(n: int) -> float:
    """Critical |Spearman rho| for a trend in run order with n runs."""
    return _SPEARMAN_CRIT.get(n, 1.96 / math.sqrt(max(n - 1, 1)))


PRACTICAL_TOL = (
    ADDITIVE_TOLERANCE  # |D| / predicted <= tolerance is "practically additive"
)
EXACT_PERM_LIMIT = 400_000  # above this many permutations fall back to Monte Carlo
MC_PERMS = 200_000


# ─── robust descriptive statistics ────────────────────────────────────────────


def median_ci_ranks(n: int, alpha: float = ALPHA) -> tuple[int, int, float]:
    """Exact distribution-free CI for the median: [x_(k), x_(n+1-k)].

    Coverage is 1 - 2 * P(Bin(n, 1/2) <= k-1); k is the largest value whose
    coverage is still >= 1 - alpha. Returns 0-based indices and the true coverage.
    """
    best = 1
    for k in range(1, n // 2 + 1):
        p = sum(comb(n, j) for j in range(k)) / 2**n
        if 2 * p <= alpha:
            best = k
        else:
            break
    coverage = 1 - 2 * sum(comb(n, j) for j in range(best)) / 2**n
    return best - 1, n - best, coverage


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = midranks(a), midranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


@dataclass
class Cell:
    """Descriptive statistics of the runs of one (site, profile, metric)."""

    n: int
    median: float
    mean: float
    trimmed: float  # mean after dropping the lowest and the highest run
    lo: float  # exact CI of the median
    hi: float
    coverage: float
    mad_sd: float  # 1.4826 * MAD, robust analogue of the standard deviation
    outliers: int  # runs with robust z-score > OUTLIER_Z (kept in the data)
    drift: float  # Spearman rho between run order and value


def describe(v: np.ndarray) -> Cell:
    n = len(v)
    s = np.sort(v)
    i_lo, i_hi, cov = median_ci_ranks(n)
    med = float(np.median(v))
    mad_sd = 1.4826 * float(np.median(np.abs(v - med)))
    outliers = int(np.sum(np.abs(v - med) / mad_sd > OUTLIER_Z)) if mad_sd > 0 else 0
    return Cell(
        n=n,
        median=med,
        mean=float(np.mean(v)),
        trimmed=float(np.mean(s[1:-1])) if n > 2 else float(np.mean(v)),
        lo=float(s[i_lo]),
        hi=float(s[i_hi]),
        coverage=cov,
        mad_sd=mad_sd,
        outliers=outliers,
        drift=spearman(np.arange(n, dtype=float), v) if n > 2 else 0.0,
    )


class Robust:
    """Medians, exact CIs and cached bootstrap distributions of medians.

    The bootstrap resamples whole runs: for one (site, profile) the same random
    run indices are applied to every metric with the same number of runs, so the
    correlation between metrics measured in the same Lighthouse run is kept.
    Different profiles come from independent browser sessions and are resampled
    independently.
    """

    def __init__(self, ds: Dataset, n_boot: int, seed: int) -> None:
        self.ds = ds
        self.n_boot = n_boot
        self.rng = np.random.default_rng(seed)
        self._cells: dict[tuple[str, str, str], Cell] = {}
        self._idx: dict[tuple[str, str, int], np.ndarray] = {}
        self._boot: dict[tuple[str, str, str], np.ndarray] = {}

    def cell(self, s: Site, p: Profile, m: str) -> Cell:
        key = (s.id, p.id, m)
        if key not in self._cells:
            self._cells[key] = describe(self.ds.array(s, p, m))
        return self._cells[key]

    def med(self, s: Site, p: Profile, m: str) -> float:
        return self.cell(s, p, m).median

    def ci(self, s: Site, p: Profile, m: str) -> tuple[float, float]:
        c = self.cell(s, p, m)
        return c.lo, c.hi

    def boot_med(self, s: Site, p: Profile, m: str) -> np.ndarray:
        key = (s.id, p.id, m)
        if key not in self._boot:
            arr = self.ds.array(s, p, m)
            ikey = (s.id, p.id, len(arr))
            if ikey not in self._idx:
                self._idx[ikey] = self.rng.integers(
                    0, len(arr), size=(self.n_boot, len(arr))
                )
            self._boot[key] = np.median(arr[self._idx[ikey]], axis=1)
        return self._boot[key]

    def degradation(self, s: Site, level: Profile, metrics: list[str]) -> float:
        """Geometric mean over metrics of median(level) / median(baseline); not capped."""
        base = self.ds.baseline
        return math.exp(
            float(
                np.mean(
                    [
                        math.log(self.med(s, level, m) / self.med(s, base, m))
                        for m in metrics
                    ]
                )
            )
        )


# ─── resilience (median based) ────────────────────────────────────────────────


@dataclass
class Resilience:
    value: float
    lo: float
    hi: float


def resilience(
    rb: Robust, s: Site, levels: list[Profile], metrics: list[str]
) -> Resilience:
    """Geometric mean of q = min(1, median_baseline / median_level) over levels and metrics."""
    base = rb.ds.baseline
    point, boots = [], []
    for m in metrics:
        b_med, b_boot = rb.med(s, base, m), rb.boot_med(s, base, m)
        for lv in levels:
            point.append(-max(0.0, math.log(rb.med(s, lv, m) / b_med)))
            boots.append(-np.maximum(0.0, np.log(rb.boot_med(s, lv, m) / b_boot)))
    dist = np.exp(np.mean(boots, axis=0))
    return Resilience(
        math.exp(float(np.mean(point))),
        float(np.percentile(dist, 100 * ALPHA / 2)),
        float(np.percentile(dist, 100 * (1 - ALPHA / 2))),
    )


def compute_resilience(ds: Dataset, rb: Robust) -> dict[str, dict[str, Resilience]]:
    return {
        s.id: {
            "cpu": resilience(rb, s, ds.cpu_levels, CORE_METRICS),
            "net": resilience(rb, s, ds.net_levels, CORE_METRICS),
        }
        for s in ds.sites
    }


# ─── additivity of CPU and network degradation ────────────────────────────────


@dataclass
class Add:
    site: Site
    combined: Profile
    metric: str
    base: float
    m_cpu: float
    m_net: float
    observed: float
    pred_add: float
    pred_mult: float
    pred_max: float
    interaction: float  # (obs - base) / (d_cpu + d_net); nan if the sum is <= 0
    d: float  # observed - additive prediction [ms]
    d_lo: float
    d_hi: float
    rel: float  # observed / additive prediction - 1
    rel_lo: float
    rel_hi: float

    @property
    def category(self) -> str:
        if self.d_lo > 0:
            return "super-additive"
        if self.d_hi < 0:
            return "sub-additive"
        return "additive"

    @property
    def practically_additive(self) -> bool:
        return math.isfinite(self.rel) and abs(self.rel) <= PRACTICAL_TOL


def additivity(ds: Dataset, rb: Robust, metrics: list[str]) -> list[Add]:
    out: list[Add] = []
    for s in ds.sites:
        for comb_p in ds.combined:
            cpu_p = ds.by_key.get((comb_p.cpu, ds.baseline.kbps))
            net_p = ds.by_key.get((1, comb_p.kbps))
            if cpu_p is None or net_p is None:
                log.warning(
                    "No single-factor profiles for %s, skipping additivity", comb_p.id
                )
                continue
            for m in metrics:
                b, mc, mn, mcn = (
                    rb.med(s, p, m) for p in (ds.baseline, cpu_p, net_p, comb_p)
                )
                bb, bc, bn, bcn = (
                    rb.boot_med(s, p, m) for p in (ds.baseline, cpu_p, net_p, comb_p)
                )
                pred = mc + mn - b
                pred_b = bc + bn - bb
                d_b = bcn - pred_b
                with np.errstate(divide="ignore", invalid="ignore"):
                    rel_b = np.where(pred_b > 0, bcn / pred_b - 1, np.nan)
                lo_q, hi_q = 100 * ALPHA / 2, 100 * (1 - ALPHA / 2)
                has_rel = np.isfinite(rel_b).sum() > 0.9 * len(rel_b) and pred > 0
                d_sum = (mc - b) + (mn - b)
                out.append(
                    Add(
                        site=s,
                        combined=comb_p,
                        metric=m,
                        base=b,
                        m_cpu=mc,
                        m_net=mn,
                        observed=mcn,
                        pred_add=pred,
                        pred_mult=mc * mn / b,
                        pred_max=max(mc, mn),
                        interaction=(mcn - b) / d_sum if d_sum > 0 else float("nan"),
                        d=mcn - pred,
                        d_lo=float(np.percentile(d_b, lo_q)),
                        d_hi=float(np.percentile(d_b, hi_q)),
                        rel=mcn / pred - 1 if pred > 0 else float("nan"),
                        rel_lo=(
                            float(np.nanpercentile(rel_b, lo_q))
                            if has_rel
                            else float("nan")
                        ),
                        rel_hi=(
                            float(np.nanpercentile(rel_b, hi_q))
                            if has_rel
                            else float("nan")
                        ),
                    )
                )
    return out


# ─── strategy vs strategy tests (exact permutation Mann-Whitney) ──────────────

_COMBO_CACHE: dict[tuple[int, int], np.ndarray] = {}


def midranks(a: np.ndarray) -> np.ndarray:
    _, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    return (np.cumsum(cnt) - (cnt - 1) / 2)[inv]


def permutation_pvalue(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> float:
    """Two-sided exact permutation test on the rank sum (Mann-Whitney U), ties handled."""
    n1, n2 = len(x), len(y)
    n = n1 + n2
    ranks = midranks(np.concatenate([x, y]))
    t_obs = ranks[:n1].sum()
    expected = n1 * (n + 1) / 2
    if comb(n, n1) <= EXACT_PERM_LIMIT:
        if (n, n1) not in _COMBO_CACHE:
            _COMBO_CACHE[(n, n1)] = np.array(
                list(itertools.combinations(range(n), n1)), dtype=np.int16
            )
        sums = ranks[_COMBO_CACHE[(n, n1)]].sum(axis=1)
        return float(np.mean(np.abs(sums - expected) >= abs(t_obs - expected) - 1e-9))
    perms = np.argsort(rng.random((MC_PERMS, n)), axis=1)[:, :n1]
    sums = ranks[perms].sum(axis=1)
    return float(
        (np.sum(np.abs(sums - expected) >= abs(t_obs - expected) - 1e-9) + 1)
        / (MC_PERMS + 1)
    )


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """P(y > x) - P(y < x); positive means y (second strategy) is slower."""
    diff = y[:, None] - x[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / diff.size)


def holm(p: list[float]) -> list[float]:
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


@dataclass
class Cmp:
    app: str
    metric: str
    profile: Profile
    a: Site  # first strategy (reference)
    b: Site  # second strategy
    med_a: float
    med_b: float
    ratio: float  # med_b / med_a ( > 1: b slower )
    shift: float  # Hodges-Lehmann estimate of b - a [ms]
    delta: float  # Cliff's delta
    p: float
    p_holm: float = 1.0


def compare_strategies(
    ds: Dataset, rb: Robust, metrics: list[str], seed: int
) -> list[Cmp]:
    rng = np.random.default_rng(seed)
    profiles = [ds.baseline, *ds.cpu_levels, *ds.net_levels, *ds.combined]
    out: list[Cmp] = []
    for app in ds.apps:
        sites = [s for s in ds.sites if s.app == app]
        if len({s.mode for s in sites}) < 2:
            continue
        for m in metrics:
            family: list[Cmp] = []
            for a, b in itertools.combinations(sites, 2):
                if a.mode == b.mode:
                    continue
                for p in profiles:
                    x, y = ds.array(a, p, m), ds.array(b, p, m)
                    family.append(
                        Cmp(
                            app,
                            m,
                            p,
                            a,
                            b,
                            rb.med(a, p, m),
                            rb.med(b, p, m),
                            rb.med(b, p, m) / rb.med(a, p, m),
                            float(np.median(y[:, None] - x[None, :])),
                            cliffs_delta(x, y),
                            permutation_pvalue(x, y, rng),
                        )
                    )
            for c, adj in zip(family, holm([c.p for c in family])):
                c.p_holm = adj
            out.extend(family)
    return out


# ─── shared plot helpers ──────────────────────────────────────────────────────


def sample_notes(ds: Dataset, sites: list[Site]) -> tuple[str, str]:
    """Chart texts with the real number of runs and the real coverage of the median CI.

    The number of runs per (site, profile) is 10 unless outlier runs were excluded
    or some runs failed, so these numbers must not be hardcoded.
    """
    ns = [len(s.runs[pid][LCP]) for s in sites for pid in s.runs]
    covs = [100 * median_ci_ranks(n)[2] for n in set(ns)]
    n_txt = str(min(ns)) if min(ns) == max(ns) else f"{min(ns)}–{max(ns)}"
    c_lo, c_hi = min(covs), max(covs)
    c_txt = (
        pl(c_lo, 1)
        if round(c_lo, 1) == round(c_hi, 1)
        else f"{pl(c_lo, 0)}–{pl(c_hi, 0)}"
    )
    return (
        n_txt,
        f"przedział ufności mediany, pokrycie {c_txt} % (statystyki pozycyjne)",
    )


def yerr(rb: Robust, s: Site, p: Profile, m: str) -> list[list[float]]:
    lo, hi = rb.ci(s, p, m)
    med = rb.med(s, p, m)
    return [[med - lo], [hi - med]]


def stars(p: float) -> str:
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < ALPHA else ""


def fmt_eff(v: float) -> str:
    """Signed time difference, e.g. '+1,2 s' or '−350 ms'."""
    sign = "+" if v >= 0 else "−"
    return sign + fmt_time(abs(v))


def level_labels(levels: list[Profile], axis: str) -> list[str]:
    return (
        [f"{p.cpu}×" for p in levels]
        if axis == "cpu"
        else [fmt_kbps(p.kbps) for p in levels]
    )


# ─── per-application charts ───────────────────────────────────────────────────


def plot_app_overview(
    ds: Dataset, rb: Robust, res: dict, sites: list[Site], app: str, save: Saver
) -> None:
    n = len(sites)
    width = 0.8 / n
    fig = plt.figure(figsize=(15, 5.8), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.8, 1])
    ax1, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

    metrics = [
        LCP,
        "first-contentful-paint",
        "speed-index",
        TTI,
        "server-response-time",
    ]
    labels: list[tuple[float, float, float]] = []
    for j, s in enumerate(sites):
        xs = np.arange(len(metrics)) + (j - (n - 1) / 2) * width
        for x, m in zip(xs, metrics):
            med = rb.med(s, ds.baseline, m)
            _, hi = rb.ci(s, ds.baseline, m)
            ax1.bar(
                x,
                med,
                width * 0.92,
                yerr=yerr(rb, s, ds.baseline, m),
                color=strat_color(s),
                capsize=3,
                error_kw={"elinewidth": 1, "ecolor": "#333333"},
            )
            labels.append((x, med, hi))
    # value labels: inside the bar (rotated) when it is tall enough, otherwise above
    # the whisker. A label above a wide whisker would be read as the whisker's value.
    top = max(hi for _, _, hi in labels) * 1.1
    ax1.set_ylim(0, top)
    for x, med, hi in labels:
        if med > 0.2 * top:
            ax1.text(
                x,
                0.02 * top,
                fmt_time_label(med),
                rotation=90,
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color="white",
            )
        else:
            ax1.text(
                x,
                hi,
                fmt_time_label(med),
                ha="center",
                va="bottom",
                fontsize=8.5 if n < 3 else 7.5,
            )
    ax1.set_xticks(range(len(metrics)), [METRICS[m][1] for m in metrics])
    ax1.yaxis.set_major_formatter(FuncFormatter(fmt_time))
    n_txt, ci_note = sample_notes(ds, sites)
    ax1.set_ylabel(f"Mediana z {n_txt} pomiarów\n(wąsy: {ci_note})")
    ax1.set_title("Metryki w profilu bazowym (1× CPU, 100 Mb/s)")
    ax1.grid(axis="x", visible=False)

    groups = [("cpu", "Spowolnienie CPU"), ("net", "Ograniczenie sieci")]
    for j, s in enumerate(sites):
        xs = np.arange(len(groups)) + (j - (n - 1) / 2) * width
        for x, (key, _) in zip(xs, groups):
            r = res[s.id][key]
            ax2.bar(
                x,
                r.value,
                width * 0.92,
                color=strat_color(s),
                yerr=[[r.value - r.lo], [r.hi - r.value]],
                capsize=3,
                error_kw={"elinewidth": 1, "ecolor": "#333333"},
            )
            ax2.text(x, r.hi, fmt_pct(r.value), ha="center", va="bottom", fontsize=9)
    ax2.set_xticks(range(len(groups)), [g[1] for g in groups])
    ax2.set_ylim(0, 1.12)
    ax2.yaxis.set_major_formatter(FuncFormatter(fmt_pct))
    ax2.set_ylabel(
        "Wskaźnik odporności (100 % = brak degradacji)\n(wąsy: 95 % przedział ufności, bootstrap)"
    )
    ax2.set_title("Odporność na pogorszenie warunków")
    ax2.grid(axis="x", visible=False)

    fig.suptitle(
        f"{app}: profil bazowy i odporność – porównanie strategii renderowania (mediany)",
        fontsize=13,
        fontweight="bold",
    )
    fig.legend(
        handles=[
            Patch(facecolor=strat_color(s), label=f"{strat_label(s)} – {site_host(s)}")
            for s in sites
        ],
        loc="outside lower center",
        ncol=n,
    )
    save(fig, "01_wydajnosc_i_odpornosc")


def plot_app_degradation(
    ds: Dataset, rb: Robust, sites: list[Site], app: str, save: Saver
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), layout="constrained")
    for row, axis in enumerate(["cpu", "net"]):
        levels = [ds.baseline, *(ds.cpu_levels if axis == "cpu" else ds.net_levels)]
        what = "spowolnienie CPU" if axis == "cpu" else "ograniczenie sieci"
        xlabel = "Spowolnienie procesora" if axis == "cpu" else "Przepustowość sieci"
        x = np.arange(len(levels))
        for col, kind in enumerate([LCP, TTI, "relative"]):
            ax = axes[row][col]
            ends: list[tuple[float, str, str]] = []
            for s in sites:
                color = strat_color(s)
                if kind == "relative":
                    ys = np.array(
                        [1.0] + [rb.degradation(s, p, CORE_METRICS) for p in levels[1:]]
                    )
                else:
                    ys = np.array([rb.med(s, p, kind) for p in levels])
                    lo = np.array([rb.ci(s, p, kind)[0] for p in levels])
                    hi = np.array([rb.ci(s, p, kind)[1] for p in levels])
                    ax.fill_between(
                        x, np.maximum(lo, ys * 0.05), hi, color=color, alpha=0.15, lw=0
                    )
                ax.plot(
                    x,
                    ys,
                    color=color,
                    marker=STRATEGY_MARKERS.get(s.mode, "o"),
                    lw=2.2,
                    ms=7,
                    mec="white",
                    mew=0.8,
                )
                ends.append(
                    (
                        float(ys[-1]),
                        fmt_ratio(ys[-1]) if kind == "relative" else fmt_time(ys[-1]),
                        color,
                    )
                )
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
            ax.yaxis.set_minor_formatter(NullFormatter())
            if kind == "relative":
                ax.axhline(1, color="#333333", lw=0.8)
                ax.yaxis.set_major_formatter(FuncFormatter(fmt_ratio))
                ax.set_ylabel("Krotność wartości bazowej (skala log.)")
                title = f"Względna degradacja – {what}\n(śr. geom. median LCP, FCP, SI, TTI)"
            else:
                ax.yaxis.set_major_formatter(FuncFormatter(fmt_time))
                ax.set_ylabel("Mediana (skala log.)")
                title = f"{METRICS[kind][1]} – {what}"
            ax.set_xticks(x, level_labels(levels, axis))
            ax.set_xlim(-0.25, len(levels) - 1 + 0.75)
            ax.set_xlabel(xlabel)
            ax.set_title(title)
            ax.set_ylim(*ax.get_ylim())
            label_line_ends(ax, len(levels) - 1 + 0.15, ends)
    fig.suptitle(
        f"{app}: degradacja metryk ładowania – porównanie strategii renderowania\n"
        f"(linia: mediana, obszar: {sample_notes(ds, sites)[1]})",
        fontsize=13,
        fontweight="bold",
    )
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                color=strat_color(s),
                lw=2.2,
                marker=STRATEGY_MARKERS.get(s.mode, "o"),
                markersize=7,
                label=f"{strat_label(s)} – {site_host(s)}",
            )
            for s in sites
        ],
        loc="outside lower center",
        ncol=len(sites),
    )
    save(fig, "02_degradacja")


def plot_app_additivity(
    ds: Dataset, adds: list[Add], sites: list[Site], app: str, save: Saver
) -> None:
    metrics = [LCP, TTI]
    combos = ds.combined
    fig, axes = plt.subplots(
        len(metrics),
        len(combos),
        figsize=(5.6 * len(combos), 5.0 * len(metrics)),
        layout="constrained",
        squeeze=False,
    )
    bw = 0.36
    hatched: list[bool] = []
    for mi, m in enumerate(metrics):
        for ci, comb_p in enumerate(combos):
            ax = axes[mi][ci]
            tops: list[float] = []
            notes: list[tuple[int, float, str, bool, bool]] = []
            for k, s in enumerate(sites):
                r = next(
                    (
                        x
                        for x in adds
                        if x.site is s and x.combined is comb_p and x.metric == m
                    ),
                    None,
                )
                if r is None:
                    continue
                xl, xr = k - 0.2, k + 0.2
                pred = r.pred_add
                if r.m_cpu >= r.base and r.m_net >= r.base:
                    dc, dn = r.m_cpu - r.base, r.m_net - r.base
                    ax.bar(xl, r.base, bw, color=STACK_COLORS[0], edgecolor="white")
                    ax.bar(
                        xl,
                        dc,
                        bw,
                        bottom=r.base,
                        color=STACK_COLORS[1],
                        edgecolor="white",
                    )
                    ax.bar(
                        xl,
                        dn,
                        bw,
                        bottom=r.base + dc,
                        color=STACK_COLORS[2],
                        edgecolor="white",
                    )
                else:
                    # one stress level was (by noise) faster than the baseline, so the
                    # sum cannot be drawn as a stack of positive parts
                    hatched.append(True)
                    ax.bar(
                        xl,
                        max(pred, 0.0),
                        bw,
                        facecolor=STACK_COLORS[0],
                        edgecolor=STACK_COLORS[1],
                        hatch="///",
                        linewidth=0,
                    )
                ax.bar(xr, r.observed, bw, color=strat_color(s), edgecolor="white")
                top = max(pred, r.observed)
                tops.append(top)
                ax.text(
                    xl,
                    pred,
                    fmt_time_label(pred),
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                )
                ax.text(
                    xr,
                    r.observed,
                    fmt_time_label(r.observed),
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                )
                big = math.isfinite(r.rel) and not r.practically_additive
                significant = big and r.category != "additive"
                i_txt = (
                    f"I = {pl(r.interaction, 2)}"
                    if math.isfinite(r.interaction)
                    else "I: brak"
                )
                notes.append(
                    (
                        k,
                        top,
                        f"{i_txt}\nΔ = {fmt_eff(r.d)}",
                        significant,
                        big,
                    )
                )
            ymax = max(tops) * 1.45 if tops else 1.0
            ax.set_ylim(0, ymax)
            for k, top, txt, significant, big in notes:
                ax.text(
                    k,
                    top + 0.075 * ymax,
                    txt,
                    ha="center",
                    va="bottom",
                    fontsize=9.5,
                    fontweight="bold" if significant else "normal",
                    fontstyle="italic" if big and not significant else "normal",
                    color="#222222" if big else "#777777",
                    linespacing=1.3,
                )
            ax.yaxis.set_major_formatter(FuncFormatter(fmt_time))
            ax.set_xticks(range(len(sites)), [strat_label(s) for s in sites])
            ax.set_xlim(-0.6, len(sites) - 0.4)
            ax.grid(axis="x", visible=False)
            if mi == 0:
                ax.set_title(f"{comb_p.cpu}× CPU + {fmt_kbps(comb_p.kbps)}")
            if ci == 0:
                ax.set_ylabel(f"{METRICS[m][1]} (mediana)")
    fig.suptitle(
        f"{app}: czy pogorszenia CPU i sieci się sumują?\n"
        "lewy słupek: suma pogorszeń z osobnych pomiarów, prawy: pomiar łączny;  "
        "Δ = zmierzone − suma;  I = Δ zmierzona / (Δ CPU + Δ sieć)\n"
        f"pogrubione: Δ istotna (95 % CI bez 0) i większa niż {pl(PRACTICAL_TOL * 100, 0)} % sumy;  "
        f"kursywa: większa niż {pl(PRACTICAL_TOL * 100, 0)} %, ale statystycznie niepewna;  "
        f"szare: w granicach ±{pl(PRACTICAL_TOL * 100, 0)} %",
        fontsize=11.5,
        fontweight="bold",
    )
    handles = [
        Patch(facecolor=STACK_COLORS[0], label="Profil bazowy (suma)"),
        Patch(facecolor=STACK_COLORS[1], label="+ pogorszenie od samego CPU (suma)"),
        Patch(facecolor=STACK_COLORS[2], label="+ pogorszenie od samej sieci (suma)"),
    ] + [
        Patch(facecolor=strat_color(s), label=f"Zmierzone: {strat_label(s)}")
        for s in sites
    ]
    if hatched:
        handles.append(
            Patch(
                facecolor=STACK_COLORS[0],
                edgecolor=STACK_COLORS[1],
                hatch="///",
                label="Suma, gdy jedna składowa jest ujemna (szum pomiaru)",
            )
        )
    fig.legend(handles=handles, loc="outside lower center", ncol=3 + len(sites) // 2)
    save(fig, "03_addytywnosc")


def plot_app_comparison(ds: Dataset, cmps: list[Cmp], app: str, save: Saver) -> None:
    mine = [c for c in cmps if c.app == app]
    if not mine:
        return
    metrics = [LCP, TTI]
    profiles = [ds.baseline, *ds.cpu_levels, *ds.net_levels, *ds.combined]
    pairs: list[tuple[Site, Site]] = []
    for c in mine:
        if (c.a, c.b) not in pairs:
            pairs.append((c.a, c.b))
    fig, axes = plt.subplots(
        len(metrics),
        1,
        figsize=(15, 3.4 + 1.25 * len(pairs) * len(metrics)),
        layout="constrained",
        squeeze=False,
    )
    cmap = plt.get_cmap("RdBu_r")
    bounds = np.cumsum([1, len(ds.cpu_levels), len(ds.net_levels), len(ds.combined)])
    names = ["bazowy", "tylko CPU", "tylko sieć", "CPU + sieć"]
    for ax, m in zip(axes[:, 0], metrics):
        mat = np.full((len(pairs), len(profiles)), np.nan)
        txt = [[("", False)] * len(profiles) for _ in pairs]
        for c in mine:
            if c.metric != m:
                continue
            i, j = pairs.index((c.a, c.b)), profiles.index(c.profile)
            mat[i, j] = math.log2(c.ratio)
            txt[i][j] = (f"{pl(c.ratio, 2)}×\n{stars(c.p_holm)}", c.p_holm < ALPHA)
        im = ax.imshow(mat, cmap=cmap, vmin=-2, vmax=2, aspect="auto")
        for i in range(len(pairs)):
            for j in range(len(profiles)):
                t, sig = txt[i][j]
                ax.text(
                    j,
                    i,
                    t,
                    ha="center",
                    va="center",
                    fontsize=9,
                    linespacing=1.1,
                    fontweight="bold" if sig else "normal",
                    color=(
                        ("white" if abs(mat[i, j]) > 1.4 else "#111111")
                        if sig
                        else "#777777"
                    ),
                )
        ax.set_yticks(
            range(len(pairs)),
            [frac(strat_label(b), strat_label(a)) for a, b in pairs],
            fontsize=13,
        )
        ax.set_xticks(
            range(len(profiles)),
            [f"{p.cpu}× CPU\n{fmt_kbps(p.kbps)}" for p in profiles],
            fontsize=8.5,
        )
        edges = [0.5 + b - 1 for b in bounds[:-1]]
        for e in edges:
            ax.axvline(e, color="white", lw=5)
        starts = [0, *[int(b) for b in bounds[:-1]]]
        for k, nm in enumerate(names):
            ax.text(
                (starts[k] + (bounds[k] - 1)) / 2,
                -0.62,
                nm,
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
                color="#444444",
            )
        ax.set_title(f"{METRICS[m][1]}", pad=36, loc="left")
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    cb = fig.colorbar(im, ax=axes[:, 0].tolist(), pad=0.01, ticks=[-2, -1, 0, 1, 2])
    cb.ax.set_yticklabels(["0,25×", "0,5×", "1×", "2×", "4×"])
    cb.set_label("iloraz median (skala log.)")
    fig.suptitle(
        f"{app}: porównanie strategii renderowania w poszczególnych profilach\n"
        "wartość: iloraz median strategii z licznika i z mianownika ułamka (czerwony: licznik wolniejszy, niebieski: szybszy); "
        "pogrubione: różnica istotna\n* p < 0,05   ** p < 0,01   *** p < 0,001   "
        "(dokładny test permutacyjny Manna–Whitneya, poprawka Holma)",
        fontsize=11.5,
        fontweight="bold",
    )
    save(fig, "04_porownanie_strategii")


# ─── cross-application charts ─────────────────────────────────────────────────


def plot_resilience_bars(ds: Dataset, res: dict, save: Saver) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), layout="constrained")
    for ax, key, title in [
        (axes[0], "cpu", "Odporność na spowolnienie CPU"),
        (axes[1], "net", "Odporność na ograniczenie sieci"),
    ]:
        order = sorted(ds.sites, key=lambda s: res[s.id][key].value)
        ys = np.arange(len(order))
        vals = np.array([res[s.id][key].value for s in order])
        lo = np.array([res[s.id][key].lo for s in order])
        hi = np.array([res[s.id][key].hi for s in order])
        ax.barh(
            ys,
            vals,
            color=[strat_color(s) for s in order],
            height=0.7,
            xerr=[vals - lo, hi - vals],
            error_kw={"elinewidth": 1.2, "capsize": 3, "ecolor": "#222222"},
        )
        for y, v, h in zip(ys, vals, hi):
            ax.text(
                h * (1.08 if key == "net" else 1) + (0 if key == "net" else 0.012),
                y,
                fmt_pct(v),
                va="center",
                fontsize=9,
            )
        ax.set_yticks(ys, [s.label for s in order])
        ax.grid(axis="y", visible=False)
        ax.set_title(title)
        if key == "net":
            ax.set_xscale("log")
            ax.set_xlim(max(0.001, vals.min() * 0.5), 1.6)
            ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_xlabel(
                "Wskaźnik odporności (skala logarytmiczna; 100 % = brak degradacji)"
            )
        else:
            ax.set_xlim(0, 1.12)
            ax.set_xlabel("Wskaźnik odporności (100 % = brak degradacji)")
        ax.xaxis.set_major_formatter(FuncFormatter(fmt_pct))
    fig.suptitle(
        "Wskaźnik odporności stron (średnia geometryczna zachowanej wydajności z median; LCP, FCP, SI, TTI;\n"
        "95 % przedział ufności – bootstrap pełnych przebiegów)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.legend(handles=strategy_handles(ds), loc="outside lower center", ncol=3)
    save(fig, "05_odpornosc_stron")


def place_labels(
    ax: plt.Axes,
    fig: plt.Figure,
    pts: dict[str, tuple[float, float]],
    labels: dict[str, str],
) -> None:
    fig.canvas.draw()
    px = {k: ax.transData.transform(v) for k, v in pts.items()}
    placed: list[tuple[float, float, float, float]] = []
    fs = 8.5
    offsets = [
        (12, 8, "left"),
        (12, -22, "left"),
        (-12, 8, "right"),
        (-12, -22, "right"),
        (12, 28, "left"),
        (-12, 28, "right"),
        (12, -42, "left"),
        (-12, -42, "right"),
    ]
    for k in sorted(px, key=lambda k: px[k][0]):
        w, h = len(labels[k]) * fs * 0.62 * 100 / 72, fs * 1.5 * 100 / 72
        x0, y0 = px[k]
        for dx, dy, ha in offsets:
            bx0 = x0 + dx if ha == "left" else x0 + dx - w
            box = (bx0, y0 + dy, bx0 + w, y0 + dy + h)
            hit_label = any(
                not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3])
                for b in placed
            )
            hit_point = any(
                box[0] - 8 < qx < box[2] + 8 and box[1] - 8 < qy < box[3] + 8
                for qx, qy in px.values()
            )
            if not hit_label and not hit_point:
                break
        placed.append(box)
        ax.annotate(
            labels[k],
            pts[k],
            xytext=(dx * 72 / 100, dy * 72 / 100),
            textcoords="offset points",
            ha=ha,
            fontsize=fs,
        )


def plot_resilience_scatter(ds: Dataset, res: dict, save: Saver) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 7), layout="constrained")
    for s in ds.sites:
        x, y = res[s.id]["cpu"], res[s.id]["net"]
        ax.errorbar(
            x.value,
            y.value,
            xerr=[[x.value - x.lo], [x.hi - x.value]],
            yerr=[[y.value - y.lo], [y.hi - y.value]],
            color=strat_color(s),
            ecolor=strat_color(s),
            elinewidth=1,
            alpha=0.8,
            capsize=0,
            fmt=app_marker(ds, s),
            ms=10,
            mec="white",
            mew=0.8,
        )
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_pct))
    ax.xaxis.set_major_formatter(FuncFormatter(fmt_pct))
    ax.margins(0.12)
    place_labels(
        ax,
        fig,
        {s.id: (res[s.id]["cpu"].value, res[s.id]["net"].value) for s in ds.sites},
        {s.id: s.label for s in ds.sites},
    )
    ax.set_xlabel("Odporność na spowolnienie CPU  →  większa odporność")
    ax.set_ylabel(
        "Odporność na ograniczenie sieci  →  większa odporność (skala logarytmiczna)"
    )
    ax.set_title(
        "Odporność stron na pogorszenie warunków: CPU vs sieć (mediany, 95 % przedziały ufności)",
        fontsize=12,
    )
    ax.legend(
        handles=strategy_handles(ds)
        + [
            Line2D(
                [],
                [],
                color="#555555",
                marker=APP_MARKERS[i % len(APP_MARKERS)],
                ls="",
                markersize=8,
                label=a,
            )
            for i, a in enumerate(ds.apps)
        ],
        loc="lower right",
        fontsize=8.5,
    )
    save(fig, "06_odpornosc_cpu_vs_siec")


def plot_strategy_summary(ds: Dataset, res: dict, save: Saver) -> None:
    modes = [m for m in STRATEGY_ORDER if any(s.mode == m for s in ds.sites)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8), layout="constrained")
    for ax, key, title in [
        (axes[0], "cpu", "Odporność na spowolnienie CPU"),
        (axes[1], "net", "Odporność na ograniczenie sieci"),
    ]:
        for i, mode in enumerate(modes):
            group = [s for s in ds.sites if s.mode == mode]
            vals = [res[s.id][key].value for s in group]
            offs = np.linspace(-0.18, 0.18, len(group)) if len(group) > 1 else [0.0]
            for s, v, o in zip(group, vals, offs):
                ax.scatter(
                    i + o,
                    v,
                    s=90,
                    color=STRATEGY_STYLE[mode]["color"],
                    marker=app_marker(ds, s),
                    edgecolor="white",
                    linewidth=0.8,
                    zorder=3,
                )
            med = float(np.median(vals))
            ax.hlines(med, i - 0.32, i + 0.32, color="#111111", lw=2.2, zorder=4)
            ax.text(
                i + 0.36, med, fmt_pct(med), va="center", fontsize=9, fontweight="bold"
            )
            ax.text(
                i,
                0.0,
                f"n = {len(group)}",
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=8.5,
                color="#444444",
            )
        ax.set_xticks(range(len(modes)), [STRATEGY_STYLE[m]["name"] for m in modes])
        ax.set_xlim(-0.6, len(modes) - 0.2)
        ax.set_title(title)
        ax.set_ylabel(
            "Wskaźnik odporności" + (" (skala logarytmiczna)" if key == "net" else "")
        )
        if key == "net":
            ax.set_yscale("log")
            ax.set_ylim(0.05, 1.0)
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
            ax.yaxis.set_minor_formatter(NullFormatter())
        else:
            ax.set_ylim(0, 1.0)
        ax.yaxis.set_major_formatter(FuncFormatter(fmt_pct))
        ax.grid(axis="x", visible=False)
    handles = [
        Line2D(
            [],
            [],
            color="#111111",
            lw=2.2,
            label="Mediana odporności stron danej strategii",
        )
    ] + [
        Line2D(
            [],
            [],
            color="#555555",
            marker=APP_MARKERS[i % len(APP_MARKERS)],
            ls="",
            markersize=8,
            label=a,
        )
        for i, a in enumerate(ds.apps)
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3 + len(ds.apps) // 2)
    fig.suptitle(
        "Odporność w podziale na strategie renderowania (każdy punkt = jedna strona)",
        fontsize=13,
        fontweight="bold",
    )
    save(fig, "07_odpornosc_strategii")


def plot_additivity_models(ds: Dataset, adds: list[Add], save: Saver) -> None:
    rows = [r for r in adds if r.metric == LCP]
    if not rows:
        return
    fig, axes = plt.subplots(
        1, 3, figsize=(16, 5.7), layout="constrained", sharex=True, sharey=True
    )
    lo = min(min(r.observed, r.pred_add, r.pred_mult, r.pred_max) for r in rows) * 0.7
    hi = max(max(r.observed, r.pred_add, r.pred_mult, r.pred_max) for r in rows) * 1.4
    for ax, model in zip(axes, ["add", "mult", "max"]):
        ax.plot([lo, hi], [lo, hi], color="#222222", lw=1)
        ax.fill_between(
            [lo, hi],
            [lo * 0.75, hi * 0.75],
            [lo * 1.25, hi * 1.25],
            color="#bbbbbb",
            alpha=0.3,
            lw=0,
        )
        errs = []
        for r in rows:
            pred = getattr(r, f"pred_{model}")
            errs.append(abs(math.log(r.observed / pred)))
            ax.scatter(
                pred,
                r.observed,
                s=70,
                color=strat_color(r.site),
                marker=COMBINED_MARKERS[ds.combined.index(r.combined) % 5],
                edgecolor="white",
                linewidth=0.7,
                zorder=3,
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        for a in (ax.xaxis, ax.yaxis):
            a.set_major_locator(LogLocator(base=10, subs=(1.0,)))
            a.set_major_formatter(FuncFormatter(fmt_time))
            a.set_minor_formatter(NullFormatter())
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(
            f"{MODEL_NAMES[model]}\nmediana błędu bezwzględnego: "
            f"{pl((math.exp(float(np.median(errs))) - 1) * 100, 0)} %",
            fontsize=10.5,
        )
        ax.set_xlabel("LCP przewidziane przez model (mediany)")
    axes[0].set_ylabel("LCP zmierzone w profilu złożonym (mediana)")
    handles = (
        strategy_handles(ds)
        + [
            Line2D(
                [],
                [],
                color="#555555",
                marker=COMBINED_MARKERS[i % 5],
                ls="",
                markersize=8,
                label=f"{p.cpu}× CPU + {fmt_kbps(p.kbps)}",
            )
            for i, p in enumerate(ds.combined)
        ]
        + [Patch(facecolor="#bbbbbb", alpha=0.4, label="±25 % od idealnej zgodności")]
    )
    fig.legend(handles=handles, loc="outside lower center", ncol=4)
    fig.suptitle(
        "Czy łączne pogorszenie CPU i sieci jest sumą pogorszeń? Zmierzone vs przewidziane LCP",
        fontsize=13,
        fontweight="bold",
    )
    save(fig, "08_addytywnosc_zmierzone_vs_przewidziane")


def plot_model_errors(ds: Dataset, adds: list[Add], save: Saver) -> None:
    """Model accuracy per combined profile.

    Pooling all profiles hides the informative cases: at 4x CPU + 100 kb/s the network
    delay is orders of magnitude larger than the CPU delay, so almost any model fits.
    """
    combos = ds.combined
    fig, axes = plt.subplots(
        1,
        len(combos),
        figsize=(5.8 * len(combos), 5.6),
        layout="constrained",
        sharey=True,
        squeeze=False,
    )
    width = 0.26
    for ax, comb_p in zip(axes[0], combos):
        for j, model in enumerate(["add", "mult", "max"]):
            vals = [model_error(adds, m, model, comb_p) for m in CORE_METRICS]
            xs = np.arange(len(CORE_METRICS)) + (j - 1) * width
            ax.bar(
                xs,
                vals,
                width * 0.95,
                color=MODEL_COLORS[model],
                label=MODEL_NAMES[model],
            )
            for x, v in zip(xs, vals):
                ax.text(x, v, f"{pl(v, 0)} %", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(
            np.arange(len(CORE_METRICS)), [METRICS[m][1] for m in CORE_METRICS]
        )
        ax.set_title(f"{comb_p.cpu}× CPU + {fmt_kbps(comb_p.kbps)}")
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("Mediana błędu bezwzględnego przewidywania [%]")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3)
    fig.suptitle(
        "Dokładność modeli łącznego pogorszenia w podziale na profil złożony "
        f"(mediana błędu po {len(ds.sites)} stronach)",
        fontsize=12.5,
        fontweight="bold",
    )
    save(fig, "09_addytywnosc_blad_modeli")


def model_error(adds: list[Add], metric: str, model: str, comb_p: Profile) -> float:
    """Median absolute relative prediction error [%] of one model."""
    errs = [
        abs(math.log(r.observed / getattr(r, f"pred_{model}")))
        for r in adds
        if r.metric == metric and r.combined is comb_p
    ]
    return (math.exp(float(np.median(errs))) - 1) * 100


def plot_additivity_deviation(ds: Dataset, adds: list[Add], save: Saver) -> None:
    rows = [r for r in adds if r.metric == LCP]
    if not rows:
        return
    combos = ds.combined
    spread = 0.26
    fig, ax = plt.subplots(figsize=(14, 6), layout="constrained")
    ylo, yhi = -0.6, 1.0
    ax.axhspan(
        -PRACTICAL_TOL, PRACTICAL_TOL, color="#bbbbbb", alpha=0.35, lw=0, zorder=0
    )
    ax.axhline(0, color="#222222", lw=1.2, zorder=1)
    for i in range(1, len(ds.sites)):
        ax.axvline(i - 0.5, color="#e4e4e4", lw=0.8, zorder=0)
    for j, comb_p in enumerate(combos):
        for i, s in enumerate(ds.sites):
            r = next(x for x in rows if x.site is s and x.combined is comb_p)
            if not math.isfinite(r.rel):
                continue
            x = i + (j - (len(combos) - 1) / 2) * spread
            col = strat_color(s)
            ax.plot(
                [x, x],
                [max(r.rel_lo, ylo), min(r.rel_hi, yhi)],
                color=col,
                lw=1.6,
                alpha=0.9,
                zorder=2,
            )
            ax.scatter(
                x,
                min(max(r.rel, ylo), yhi),
                s=75,
                marker=COMBINED_MARKERS[j % 5],
                zorder=3,
                facecolor=col if r.category != "additive" else "white",
                edgecolor=col,
                linewidth=1.6,
            )
    ax.set_ylim(ylo, yhi)
    ax.yaxis.set_major_formatter(
        FuncFormatter(
            lambda v, _: (
                f"{'+' if v > 0 else '−' if v < 0 else ''}{pl(abs(v) * 100, 0)} %"
            )
        )
    )
    ax.set_xlim(-0.6, len(ds.sites) - 0.4)
    ax.set_xticks(
        range(len(ds.sites)), [s.label for s in ds.sites], rotation=30, ha="right"
    )
    ax.set_ylabel(
        r"Odchylenie zmierzonego LCP od sumy pogorszeń"
        + "\n"
        + "(zmierzone / suma − 1)"
    )
    ax.grid(axis="x", visible=False)
    ax.text(
        1.005,
        0.97,
        "> 0: super-addytywne\n(pogorszenia się wzmacniają)",
        transform=ax.transAxes,
        fontsize=8.5,
        va="top",
        color="#444444",
    )
    ax.text(
        1.005,
        0.03,
        "< 0: sub-addytywne\n(opóźnienia się nakładają)",
        transform=ax.transAxes,
        fontsize=8.5,
        va="bottom",
        color="#444444",
    )
    handles = [
        Line2D(
            [],
            [],
            color="#555555",
            marker=COMBINED_MARKERS[j % 5],
            ls="",
            markersize=8,
            label=f"{p.cpu}× CPU + {fmt_kbps(p.kbps)}",
        )
        for j, p in enumerate(combos)
    ]
    handles += [
        Line2D(
            [],
            [],
            color="#555555",
            marker="o",
            ls="",
            markersize=8,
            label="różnica istotna (CI nie zawiera 0)",
        ),
        Line2D(
            [],
            [],
            color="#555555",
            marker="o",
            mfc="white",
            ls="",
            markersize=8,
            mew=1.6,
            label="różnica nieistotna statystycznie",
        ),
        Patch(
            facecolor="#bbbbbb",
            alpha=0.5,
            label=f"praktycznie addytywne (±{pl(PRACTICAL_TOL * 100, 0)} %)",
        ),
    ] + strategy_handles(ds)
    fig.legend(handles=handles, loc="outside lower center", ncol=4)
    fig.suptitle(
        "Odchylenie od addytywności dla LCP (mediany; pionowe odcinki: 95 % przedział ufności, bootstrap)",
        fontsize=12.5,
        fontweight="bold",
    )
    save(fig, "10_addytywnosc_odchylenie")


def plot_estimator_choice(ds: Dataset, rb: Robust, save: Saver, note: str = "") -> None:
    cells = [
        (s, p, rb.cell(s, p, m))
        for s in ds.sites
        for p in ds.profiles.values()
        for m in CORE_METRICS
    ]
    gap = np.array([(c.mean - c.median) / c.median * 100 for _, _, c in cells])
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), layout="constrained")
    ax = axes[0]
    ax.hist(gap, bins=np.arange(-10, 50, 2.5), color="#4C78A8", edgecolor="white")
    ax.axvline(0, color="#222222", lw=1)
    ax.set_xlabel("(średnia − mediana) / mediana [%]")
    ax.set_ylabel("Liczba kombinacji strona × profil × metryka")
    ax.set_title("Różnica między średnią a medianą")
    ax.text(
        0.97,
        0.95,
        f"mediana: {pl(float(np.median(gap)), 1)} %\n90. percentyl: "
        f"{pl(float(np.percentile(gap, 90)), 1)} %\nmaksimum: {pl(float(gap.max()), 0)} %",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9.5,
    )

    def share(keyfn, order, names, ax, title):
        vals = []
        for k in order:
            sel = [c for s, p, c in cells if keyfn(s, p) == k]
            vals.append(100 * np.mean([c.outliers > 0 for c in sel]))
        ax.bar(range(len(order)), vals, color="#E15759", width=0.6)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{pl(v, 0)} %", ha="center", va="bottom", fontsize=9.5)
        ax.set_xticks(range(len(order)), names)
        ax.set_ylim(0, max(vals) * 1.2)
        ax.set_ylabel("Udział przypadków z ≥ 1 pomiarem odstającym [%]")
        ax.set_title(title)
        ax.grid(axis="x", visible=False)

    groups = ["baseline", "cpu", "network", "combined"]
    share(
        lambda s, p: p.group,
        groups,
        ["bazowy", "tylko CPU", "tylko sieć", "CPU + sieć"],
        axes[1],
        "Pomiary odstające wg profilu",
    )
    modes = [m for m in STRATEGY_ORDER if any(s.mode == m for s in ds.sites)]
    share(
        lambda s, p: s.mode,
        modes,
        [STRATEGY_STYLE[m]["name"] for m in modes],
        axes[2],
        "Pomiary odstające wg strategii",
    )
    fig.suptitle(
        f"Dobór estymatora{note}: rozkłady czasów są prawoskośne, odstające pomiary występują często "
        f"(kryterium: > {pl(OUTLIER_Z, 0)}·MAD)",
        fontsize=12.5,
        fontweight="bold",
    )
    save(fig, "11_dobor_estymatora")


# ─── tables + log summaries ───────────────────────────────────────────────────


def write_tables(
    out_dir: Path, ds: Dataset, rb: Robust, res: dict, adds: list[Add], cmps: list[Cmp]
) -> None:
    tdir = out_dir / "tables"
    tdir.mkdir(parents=True, exist_ok=True)

    def w(name: str, header: list[str], rows: list[list]) -> None:
        with open(tdir / name, "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(header)
            wr.writerows(rows)

    r4 = lambda v: (
        round(v, 4)
        if isinstance(v, float) and math.isfinite(v)
        else ("" if isinstance(v, float) else v)
    )

    w(
        "summary_median.csv",
        [
            "site_id",
            "render_mode",
            "profile",
            "metric",
            "n",
            "median",
            "median_ci_lo",
            "median_ci_hi",
            "ci_coverage",
            "mean",
            "trimmed_mean_1",
            "mad_sd",
            "outliers_3mad",
            "drift_spearman",
            "drift_significant",
        ],
        [
            [
                s.id,
                s.mode,
                p.id,
                m,
                c.n,
                *(r4(round(v, 2)) for v in (c.median, c.lo, c.hi)),
                r4(round(c.coverage, 4)),
                r4(round(c.mean, 2)),
                r4(round(c.trimmed, 2)),
                r4(round(c.mad_sd, 2)),
                c.outliers,
                r4(round(c.drift, 3)),
                abs(c.drift) > drift_crit(c.n),
            ]
            for s in ds.sites
            for p in ds.profiles.values()
            for m in METRICS
            for c in [rb.cell(s, p, m)]
        ],
    )

    w(
        "resilience_scores.csv",
        [
            "site_id",
            "app",
            "render_mode",
            "cpu_resilience",
            "cpu_ci_lo",
            "cpu_ci_hi",
            "net_resilience",
            "net_ci_lo",
            "net_ci_hi",
        ],
        [
            [
                s.id,
                s.app,
                s.mode,
                *(
                    r4(round(v, 4))
                    for v in (
                        res[s.id]["cpu"].value,
                        res[s.id]["cpu"].lo,
                        res[s.id]["cpu"].hi,
                        res[s.id]["net"].value,
                        res[s.id]["net"].lo,
                        res[s.id]["net"].hi,
                    )
                ),
            ]
            for s in ds.sites
        ],
    )

    w(
        "additivity.csv",
        [
            "site_id",
            "render_mode",
            "combined_profile",
            "metric",
            "baseline",
            "cpu_only",
            "net_only",
            "observed",
            "pred_additive",
            "pred_multiplicative",
            "pred_bottleneck",
            "interaction_I",
            "diff_D_ms",
            "diff_ci_lo",
            "diff_ci_hi",
            "rel_deviation",
            "rel_ci_lo",
            "rel_ci_hi",
            "category",
            "practically_additive",
        ],
        [
            [
                r.site.id,
                r.site.mode,
                r.combined.id,
                r.metric,
                *(
                    round(v, 2)
                    for v in (
                        r.base,
                        r.m_cpu,
                        r.m_net,
                        r.observed,
                        r.pred_add,
                        r.pred_mult,
                        r.pred_max,
                    )
                ),
                r4(round(r.interaction, 3)),
                round(r.d, 2),
                round(r.d_lo, 2),
                round(r.d_hi, 2),
                r4(round(r.rel, 4)),
                r4(round(r.rel_lo, 4)),
                r4(round(r.rel_hi, 4)),
                r.category,
                r.practically_additive,
            ]
            for r in adds
        ],
    )

    w(
        "strategy_comparisons.csv",
        [
            "app",
            "metric",
            "profile",
            "strategy_a",
            "site_a",
            "strategy_b",
            "site_b",
            "median_a",
            "median_b",
            "ratio_b_over_a",
            "hodges_lehmann_shift_ms",
            "cliffs_delta",
            "p_exact",
            "p_holm",
            "significant",
        ],
        [
            [
                c.app,
                c.metric,
                c.profile.id,
                strat_name(c.a),
                c.a.id,
                strat_name(c.b),
                c.b.id,
                round(c.med_a, 2),
                round(c.med_b, 2),
                round(c.ratio, 3),
                round(c.shift, 2),
                round(c.delta, 3),
                round(c.p, 5),
                round(c.p_holm, 5),
                c.p_holm < ALPHA,
            ]
            for c in cmps
        ],
    )
    log.info("Saved tables to %s", tdir)


def log_summaries(
    ds: Dataset,
    rb: Robust,
    res: dict,
    adds: list[Add],
    cmps: list[Cmp],
    raw: tuple[Dataset, Robust] | None = None,
) -> None:
    # estimator diagnostics always use the data BEFORE any run exclusion
    ds0, rb0 = raw or (ds, rb)
    cells = [
        rb0.cell(s, p, m)
        for s in ds0.sites
        for p in ds0.profiles.values()
        for m in CORE_METRICS
    ]
    gap = np.array([abs(c.mean - c.median) / c.median * 100 for c in cells])
    log.info(
        "Estimator check over %d site x profile x metric cells (n=%d runs each, median CI coverage %.1f%%):",
        len(cells),
        cells[0].n,
        cells[0].coverage * 100,
    )
    log.info(
        "  |mean - median| / median: median %.1f%%, p90 %.1f%%, max %.1f%%",
        np.median(gap),
        np.percentile(gap, 90),
        gap.max(),
    )
    log.info(
        "  cells with >= 1 outlier (>%.0f MAD): %.0f%%;  cells with significant run-order drift: %.0f%%",
        OUTLIER_Z,
        100 * np.mean([c.outliers > 0 for c in cells]),
        100 * np.mean([abs(c.drift) > drift_crit(c.n) for c in cells]),
    )

    log.info(
        "Resilience scores (geometric mean retention of medians, %s):",
        "/".join(METRICS[m][1] for m in CORE_METRICS),
    )
    for s in sorted(ds.sites, key=lambda s: -res[s.id]["cpu"].value):
        r = res[s.id]
        log.info(
            "  %-18s [%s]  CPU %5.1f%% [%5.1f-%5.1f]   NET %5.1f%% [%5.1f-%5.1f]",
            s.id,
            s.mode,
            r["cpu"].value * 100,
            r["cpu"].lo * 100,
            r["cpu"].hi * 100,
            r["net"].value * 100,
            r["net"].lo * 100,
            r["net"].hi * 100,
        )
    for mode in STRATEGY_ORDER:
        g = [s for s in ds.sites if s.mode == mode]
        if g:
            log.info(
                "  strategy %s (n=%d sites): median of site scores CPU %.1f%%, NET %.1f%%",
                mode.upper(),
                len(g),
                100 * float(np.median([res[s.id]["cpu"].value for s in g])),
                100 * float(np.median([res[s.id]["net"].value for s in g])),
            )

    log.info(
        "Additivity of CPU and network degradation (D = observed - additive prediction):"
    )
    for m in CORE_METRICS:
        sub = [r for r in adds if r.metric == m]
        cats = {
            c: sum(1 for r in sub if r.category == c)
            for c in ("sub-additive", "additive", "super-additive")
        }
        prac = sum(1 for r in sub if r.practically_additive)
        err = {
            k: (
                math.exp(
                    float(
                        np.median(
                            [
                                abs(math.log(r.observed / getattr(r, f"pred_{k}")))
                                for r in sub
                            ]
                        )
                    )
                )
                - 1
            )
            * 100
            for k in ("add", "mult", "max")
        }
        log.info(
            "  %-4s cases=%d  %s  practically additive (|dev|<=%.0f%%): %d  median abs. error: "
            "additive %.0f%%, multiplicative %.0f%%, bottleneck %.0f%%",
            METRICS[m][1],
            len(sub),
            cats,
            PRACTICAL_TOL * 100,
            prac,
            err["add"],
            err["mult"],
            err["max"],
        )

    for m in (LCP, TTI):
        for comb_p in ds.combined:
            err = {k: model_error(adds, m, k, comb_p) for k in ("add", "mult", "max")}
            log.info(
                "  %-4s %-17s median abs. error: additive %.0f%%, multiplicative %.0f%%, bottleneck %.0f%%",
                METRICS[m][1],
                comb_p.id,
                err["add"],
                err["mult"],
                err["max"],
            )
    if cmps:
        log.info(
            "Strategy comparisons within applications (exact permutation Mann-Whitney, Holm-corrected):"
        )
        for app in ds.apps:
            for m in (LCP, TTI):
                sub = [c for c in cmps if c.app == app and c.metric == m]
                if sub:
                    log.info(
                        "  %-13s %-4s %2d of %2d comparisons significant",
                        app,
                        METRICS[m][1],
                        sum(c.p_holm < ALPHA for c in sub),
                        len(sub),
                    )


# ─── optional exclusion of outlier runs (sensitivity analysis) ────────────────

EXCLUDE_Z = 3.5  # modified z-score threshold (Iglewicz & Hoaglin)
# A run must also deviate from the median by more than this share of the median.
# Without the floor, very stable pairs (tiny MAD) lose runs that are only a few
# percent away from the median.
EXCLUDE_MIN_REL = 0.15
Removed = tuple[
    Site, Profile, int, float, float, float
]  # + run no., value, z, rel. dev.


def exclude_outlier_runs(
    ds: Dataset,
    z_max: float = EXCLUDE_Z,
    min_rel: float = EXCLUDE_MIN_REL,
    ref: str = LCP,
) -> list[Removed]:
    """Drop whole runs whose reference metric is an outlier within its (site, profile).

    One uniform, pre-specified rule for every pair: a run is removed when its
    modified z-score |x - median| / (1.4826 * MAD) on `ref` exceeds z_max AND it
    deviates from the median by more than min_rel * median (two-sided). A flagged
    run is removed for all metrics, so the runs stay aligned for the joint bootstrap.
    Returns (site, profile, run number, value, z, relative deviation) per removed run.
    """
    removed: list[Removed] = []
    for site in ds.sites:
        for pid, metrics in site.runs.items():
            x = metrics[ref]
            mad = 1.4826 * float(np.median(np.abs(x - np.median(x))))
            if mad == 0:
                continue
            med = float(np.median(x))
            z = (x - med) / mad
            rel = np.abs(x - med) / med
            keep = ~((np.abs(z) > z_max) & (rel > min_rel))
            if keep.all():
                continue
            removed.extend(
                (
                    site,
                    ds.profiles[pid],
                    int(i) + 1,
                    float(x[i]),
                    float(z[i]),
                    float(rel[i]),
                )
                for i in np.where(~keep)[0]
            )
            for m, arr in metrics.items():
                if len(arr) == len(x):
                    metrics[m] = arr[keep]
                else:
                    log.warning(
                        "%s / %s / %s: run counts differ, run exclusion skipped",
                        site.id,
                        pid,
                        m,
                    )
    return removed


# ─── main ─────────────────────────────────────────────────────────────────────


def plot_per_app(
    ds: Dataset, rb: Robust, res: dict, adds: list[Add], cmps: list[Cmp], save: Saver
) -> None:
    for app in ds.apps:
        sites = [s for s in ds.sites if s.app == app]
        if len({s.mode for s in sites}) < 2:
            log.info("Skipping per-app charts for %s (only one strategy)", app)
            continue
        log.info(
            "Per-app charts for %s: %s", app, ", ".join(strat_name(s) for s in sites)
        )
        sub = save.sub("aplikacje", slugify(app))
        plot_app_overview(ds, rb, res, sites, app, sub)
        plot_app_degradation(ds, rb, sites, app, sub)
        plot_app_additivity(ds, adds, sites, app, sub)
        plot_app_comparison(ds, cmps, app, sub)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--runs-dir",
        type=Path,
        default=DEFAULT_RUNS_DIR,
        help="directory with lighthouse-runs/<runId>",
    )
    ap.add_argument("--run", help="run id (default: latest)")
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output directory (default: plots/<runId>)",
    )
    ap.add_argument("--formats", default="png", help="comma-separated: png,pdf,svg")
    ap.add_argument("--boot", type=int, default=5000, help="bootstrap resamples")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--exclude-outliers",
        action="store_true",
        help="sensitivity analysis: drop outlier runs (modified z-score on LCP) in "
        "every site x profile; results go to plots/<runId>-bez-odstajacych",
    )
    ap.add_argument(
        "--exclude-z",
        type=float,
        default=EXCLUDE_Z,
        help="modified z-score threshold for --exclude-outliers (default 3.5)",
    )
    ap.add_argument(
        "--exclude-min-rel",
        type=float,
        default=EXCLUDE_MIN_REL,
        help="minimum relative deviation from the median for --exclude-outliers (default 0.15)",
    )
    ap.add_argument(
        "--only",
        choices=["all", "apps", "overview"],
        default="all",
        help="apps: per-application charts; overview: cross-application charts",
    )
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    setup_style()

    run_dir = pick_run_dir(args.runs_dir, args.run)
    ds = load_dataset(run_dir)
    ds_raw = copy.deepcopy(ds) if args.exclude_outliers else ds  # before exclusion
    removed: list[Removed] = []
    if args.exclude_outliers:
        removed = exclude_outlier_runs(ds, args.exclude_z, args.exclude_min_rel)
        pairs = {(r[0].id, r[1].id) for r in removed}
        n_pairs = len(ds.sites) * len(ds.profiles)
        log.info(
            "Outlier exclusion (modified z > %.1f and deviation > %.0f%% of the median, on LCP): "
            "removed %d runs in %d of %d pairs",
            args.exclude_z,
            100 * args.exclude_min_rel,
            len(removed),
            len(pairs),
            n_pairs,
        )
        for st in ds.sites:
            mine = [r for r in removed if r[0] is st]
            if mine:
                log.info("  %-18s %d runs removed", st.id, len(mine))
    suffix = "-bez-odstajacych" if args.exclude_outliers else ""
    out_dir = args.out or DEFAULT_OUT_DIR / f"{ds.run_id}{suffix}"
    save = Saver(out_dir, [f.strip() for f in args.formats.split(",") if f.strip()])

    rb = Robust(ds, args.boot, args.seed)
    log.info(
        "Computing medians, exact CIs, bootstrap (%d resamples of whole runs) and tests",
        args.boot,
    )
    res = compute_resilience(ds, rb)
    adds = additivity(ds, rb, CORE_METRICS)
    cmps = compare_strategies(ds, rb, CORE_METRICS, args.seed)
    rb_raw = Robust(ds_raw, args.boot, args.seed) if args.exclude_outliers else rb
    log_summaries(ds, rb, res, adds, cmps, raw=(ds_raw, rb_raw))
    write_tables(out_dir, ds, rb, res, adds, cmps)
    if args.exclude_outliers:
        with open(
            out_dir / "tables" / "excluded_runs.csv", "w", newline="", encoding="utf-8"
        ) as f:
            wr = csv.writer(f)
            wr.writerow(
                [
                    "site_id",
                    "profile",
                    "run_number",
                    "lcp_ms",
                    "modified_z",
                    "rel_deviation",
                ]
            )
            for st, pf, i, v, z, rd in removed:
                wr.writerow([st.id, pf.id, i, round(v, 1), round(z, 2), round(rd, 3)])

    log.info("Generating charts into %s", out_dir)
    if args.only in ("all", "apps"):
        plot_per_app(ds, rb, res, adds, cmps, save)
    if args.only in ("all", "overview"):
        ov = save.sub("przekrojowe")
        plot_resilience_bars(ds, res, ov)
        plot_resilience_scatter(ds, res, ov)
        plot_strategy_summary(ds, res, ov)
        plot_additivity_models(ds, adds, ov)
        plot_model_errors(ds, adds, ov)
        plot_additivity_deviation(ds, adds, ov)
        plot_estimator_choice(
            ds_raw,
            rb_raw,
            ov,
            note=" (dane przed wykluczeniem)" if args.exclude_outliers else "",
        )
    log.info("Done: %d charts written to %s", save.count, out_dir)


if __name__ == "__main__":
    main()