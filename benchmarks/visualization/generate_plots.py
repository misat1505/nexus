#!/usr/bin/env python3
"""
Charts for the thesis "Analysis of the impact of selected rendering strategies
on Core Web Vitals metrics in web applications".

Input : benchmarks/benchmark-output/lighthouse-runs/<runId>/   (output of benchmark-sites.ts)
Output: visualization/plots/<runId>/aplikacje/<app>/*.png   (one app, all its strategies)
        visualization/plots/<runId>/przekrojowe/*.png       (all apps together)
        visualization/plots/<runId>/tables/*.csv

Usage:
    uv run generate_plots.py                       # latest run
    uv run generate_plots.py --run 2026-10-30T14-26-56-144Z
    uv run generate_plots.py --formats png,pdf --boot 5000
    uv run generate_plots.py --only apps           # per-application charts only

All logs are in English; all text on the charts is in Polish (for the thesis).

------------------------------------------------------------------------------
Definitions
------------------------------------------------------------------------------
Baseline profile   : 1x CPU, 100 Mbps (best case).
Stress levels      : CPU   -> 2x, 3x, 4x, 6x CPU at 100 Mbps
                     NET   -> 10 Mbps, 1 Mbps, 100 kbps at 1x CPU
Combined profiles  : 2x CPU + 10 Mbps, 3x CPU + 1 Mbps, 4x CPU + 100 kbps

Retention q        : q = min(1, baseline / value) for a single metric and level,
                     i.e. the share of baseline speed that is retained
                     (q = 0.5 means the metric got 2x slower). Capped at 1
                     because "faster than baseline" under stress is noise.
Resilience R       : geometric mean of q over all stress levels of one axis
                     (CPU or NET) and over the core timing metrics
                     (LCP, FCP, SI, TTI). R in (0, 1]; 1 = no degradation.
                     95% CIs come from a bootstrap over the individual runs.
                     TBT / CLS / TTFB are NOT part of R (TBT is ~0 at baseline,
                     so ratios are meaningless; CLS and TTFB are not timing
                     degradations); they are shown separately.

Additivity test    : for a combined profile (c, n), with b = baseline mean,
                     m_c = mean at CPU-only stress, m_n = mean at NET-only stress,
                     m_cn = observed mean at the combined stress:
                       additive model       : b + (m_c - b) + (m_n - b)
                       multiplicative model : m_c * m_n / b
                       bottleneck model     : max(m_c, m_n)
                     interaction ratio I = (m_cn - b) / ((m_c - b) + (m_n - b))
                       I ~ 1 additive, I < 1 sub-additive (delays overlap),
                       I > 1 super-additive (delays amplify each other).
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import re
import sys
import unicodedata
from dataclasses import dataclass, field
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
    "linkup-next": ("LinkUp", "LinkUp (Next.js)"),
    "linkup-frontend": ("LinkUp", "LinkUp (frontend)"),
    "linea-csr": ("Linea", "Linea (CSR)"),
    "linea-next": ("Linea", "Linea (Next.js)"),
    "pokedex-csr": ("Pokédex", "Pokédex CSR"),
    "pokedex-ssr": ("Pokédex", "Pokédex SSR"),
    "pokedex-ssg": ("Pokédex", "Pokédex SSG"),
    "react-router-ssr": ("React Router", "React Router SSR"),
    "react-router-csr": ("React Router", "React Router CSR"),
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

ADDITIVE_TOLERANCE = 0.15  # |I - 1| <= tolerance is called "additive" in the log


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


# ─── statistics ───────────────────────────────────────────────────────────────


class Bootstrap:
    """Cached bootstrap distributions of per-profile means (resampling runs)."""

    def __init__(self, ds: Dataset, n_boot: int, seed: int) -> None:
        self.ds = ds
        self.n = n_boot
        self.rng = np.random.default_rng(seed)
        self._cache: dict[tuple[str, str, str], np.ndarray] = {}

    def means(self, site: Site, profile: Profile, metric: str) -> np.ndarray:
        key = (site.id, profile.id, metric)
        if key not in self._cache:
            arr = self.ds.array(site, profile, metric)
            idx = self.rng.integers(0, len(arr), size=(self.n, len(arr)))
            self._cache[key] = arr[idx].mean(axis=1)
        return self._cache[key]


@dataclass
class Resilience:
    value: float
    lo: float
    hi: float


def resilience(
    ds: Dataset, boot: Bootstrap, site: Site, levels: list[Profile], metrics: list[str]
) -> Resilience:
    """Geometric mean of capped retention q = min(1, baseline/value) (see module docstring)."""
    point, boots = [], []
    for m in metrics:
        b_mean = ds.mean(site, ds.baseline, m)
        b_boot = boot.means(site, ds.baseline, m)
        for lv in levels:
            point.append(-max(0.0, math.log(ds.mean(site, lv, m) / b_mean)))
            boots.append(-np.maximum(0.0, np.log(boot.means(site, lv, m) / b_boot)))
    value = math.exp(float(np.mean(point)))
    dist = np.exp(np.mean(boots, axis=0))
    return Resilience(
        value, float(np.percentile(dist, 2.5)), float(np.percentile(dist, 97.5))
    )


def degradation_factor(
    ds: Dataset, site: Site, level: Profile, metrics: list[str]
) -> float:
    """Geometric mean (over metrics) of value(level) / value(baseline); not capped."""
    return math.exp(
        float(
            np.mean(
                [
                    math.log(ds.mean(site, level, m) / ds.mean(site, ds.baseline, m))
                    for m in metrics
                ]
            )
        )
    )


@dataclass
class Additivity:
    site: Site
    combined: Profile
    cpu_only: Profile
    net_only: Profile
    metric: str
    base: float
    m_cpu: float
    m_net: float
    observed: float
    pred_add: float
    pred_mult: float
    pred_max: float
    interaction: float
    ci_lo: float
    ci_hi: float
    reliable: bool  # sum of single degradations is clearly > 0 (bootstrap)

    @property
    def category(self) -> str:
        if not self.reliable:
            return "unreliable"
        if self.ci_hi < 1:
            return "sub-additive"
        if self.ci_lo > 1:
            return "super-additive"
        return "additive"


def additivity(ds: Dataset, boot: Bootstrap, metrics: list[str]) -> list[Additivity]:
    out: list[Additivity] = []
    for site in ds.sites:
        for comb in ds.combined:
            cpu_p = ds.by_key.get((comb.cpu, ds.baseline.kbps))
            net_p = ds.by_key.get((1, comb.kbps))
            if cpu_p is None or net_p is None:
                log.warning(
                    "No single-factor profiles for %s, skipping additivity", comb.id
                )
                continue
            for m in metrics:
                b, mc, mn, mcn = (
                    ds.mean(site, p, m) for p in (ds.baseline, cpu_p, net_p, comb)
                )
                d_pred = (mc - b) + (mn - b)
                bb, bc, bn, bcn = (
                    boot.means(site, p, m) for p in (ds.baseline, cpu_p, net_p, comb)
                )
                d_pred_b = (bc - bb) + (bn - bb)
                with np.errstate(divide="ignore", invalid="ignore"):
                    inter_b = np.where(d_pred_b > 0, (bcn - bb) / d_pred_b, np.nan)
                reliable = bool(np.percentile(d_pred_b, 2.5) > 0)
                interaction = (mcn - b) / d_pred if d_pred > 0 else float("nan")
                lo, hi = (
                    (
                        float(np.nanpercentile(inter_b, 2.5)),
                        float(np.nanpercentile(inter_b, 97.5)),
                    )
                    if np.isfinite(inter_b).any()
                    else (float("nan"), float("nan"))
                )
                out.append(
                    Additivity(
                        site,
                        comb,
                        cpu_p,
                        net_p,
                        m,
                        b,
                        mc,
                        mn,
                        mcn,
                        pred_add=b + d_pred,
                        pred_mult=mc * mn / b,
                        pred_max=max(mc, mn),
                        interaction=interaction,
                        ci_lo=lo,
                        ci_hi=hi,
                        reliable=reliable,
                    )
                )
    return out


# ─── formatting helpers (Polish typography on charts) ─────────────────────────


def pl(x: float, nd: int = 1) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def fmt_time(v: float, _pos: int | None = None) -> str:
    if v >= 1000:
        return f"{pl(v / 1000, 1 if v % 1000 else 0)} s"
    return f"{pl(v, 0)} ms"


def fmt_pct(v: float, _pos: int | None = None) -> str:
    p = v * 100
    return f"{pl(p, 0 if p >= 10 or p == int(p) else 1)} %"


def fmt_ratio(v: float, _pos: int | None = None) -> str:
    return f"{pl(v, 0 if v >= 10 or v == int(v) else 1)}×"


def fmt_kbps(v: float, _pos: int | None = None) -> str:
    return f"{pl(v / 1000, 0)} Mb/s" if v >= 1000 else f"{pl(v, 0)} kb/s"


def log_time_axis(ax: plt.Axes, axis: str = "y") -> None:
    a = ax.yaxis if axis == "y" else ax.xaxis
    (ax.set_yscale if axis == "y" else ax.set_xscale)("log")
    a.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    a.set_major_formatter(FuncFormatter(fmt_time))
    a.set_minor_formatter(NullFormatter())


def setup_style() -> None:
    plt.rcParams.update(
        {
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


def line_legend_handles(ds: Dataset) -> list:
    handles: list = [
        Line2D(
            [],
            [],
            color=STRATEGY_STYLE[m]["color"],
            lw=2.2,
            label=STRATEGY_STYLE[m]["long"],
        )
        for m in STRATEGY_ORDER
        if any(s.mode == m for s in ds.sites)
    ]
    handles += [
        Line2D(
            [],
            [],
            color="#555555",
            marker=APP_MARKERS[i % len(APP_MARKERS)],
            ls="",
            markersize=7,
            label=app,
        )
        for i, app in enumerate(ds.apps)
    ]
    return handles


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


# ─── charts ───────────────────────────────────────────────────────────────────


def plot_baseline(ds: Dataset, save: Saver) -> None:
    panels = [
        LCP,
        "first-contentful-paint",
        "speed-index",
        "interactive",
        "total-blocking-time",
        "server-response-time",
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2), layout="constrained", sharey=True)
    ys = np.arange(len(ds.sites))[::-1]
    for ax, metric in zip(axes.flat, panels):
        vals = [ds.mean(s, ds.baseline, metric) for s in ds.sites]
        errs = [ds.std(s, ds.baseline, metric) for s in ds.sites]
        ax.barh(
            ys,
            vals,
            xerr=errs,
            color=[strat_color(s) for s in ds.sites],
            height=0.7,
            error_kw={"elinewidth": 1, "capsize": 2, "ecolor": "#333333"},
        )
        top = max(v + e for v, e in zip(vals, errs))
        for y, v, e in zip(ys, vals, errs):
            ax.text(v + e + top * 0.015, y, f"{pl(v, 0)}", va="center", fontsize=8)
        ax.set_xlim(0, top * 1.15)
        ax.set_title(f"{METRICS[metric][1]}")
        ax.set_xlabel("ms")
        ax.set_yticks(ys, [s.label for s in ds.sites])
        ax.grid(axis="y", visible=False)
    fig.suptitle(
        "Wydajność bazowa stron (profil: 1× CPU, 100 Mb/s) – średnia ± odchylenie standardowe",
        fontsize=13,
        fontweight="bold",
    )
    fig.legend(handles=strategy_handles(ds), loc="outside lower center", ncol=3)
    save(fig, "01_wydajnosc_bazowa")


def _line_axes(ax, ds, xs, getter, metric_or_none=None):
    for s in ds.sites:
        ys = [getter(s, p) for p in xs]
        ax.plot(
            range(len(xs)),
            ys,
            color=strat_color(s),
            marker=app_marker(ds, s),
            lw=1.8,
            ms=6,
            alpha=0.9,
        )


def plot_degradation(ds: Dataset, save: Saver, axis: str) -> None:
    levels = [ds.baseline, *(ds.cpu_levels if axis == "cpu" else ds.net_levels)]
    xlabels = (
        [f"{p.cpu}×" for p in levels]
        if axis == "cpu"
        else [fmt_kbps(p.kbps) for p in levels]
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), layout="constrained")
    for ax, metric in zip(axes.flat, CORE_METRICS):
        _line_axes(ax, ds, levels, lambda s, p, m=metric: ds.mean(s, p, m))
        log_time_axis(ax, "y")
        ax.set_xticks(range(len(levels)), xlabels)
        ax.set_title(METRICS[metric][1])
        ax.set_ylabel("Wartość metryki (skala logarytmiczna)")
        ax.set_xlabel(
            "Spowolnienie procesora" if axis == "cpu" else "Przepustowość sieci"
        )
    title = (
        "Wpływ spowolnienia procesora na metryki ładowania (sieć: 100 Mb/s)"
        if axis == "cpu"
        else "Wpływ ograniczenia przepustowości sieci na metryki ładowania (CPU: 1×)"
    )
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.legend(
        handles=line_legend_handles(ds),
        loc="outside lower center",
        ncol=3 + len(ds.apps) // 2,
    )
    save(fig, "02_degradacja_cpu" if axis == "cpu" else "03_degradacja_sieci")


def plot_relative_degradation(ds: Dataset, save: Saver) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), layout="constrained")
    for ax, axis in zip(axes, ["cpu", "net"]):
        levels = [ds.baseline, *(ds.cpu_levels if axis == "cpu" else ds.net_levels)]
        for s in ds.sites:
            ys = [1.0] + [
                degradation_factor(ds, s, p, CORE_METRICS) for p in levels[1:]
            ]
            ax.plot(
                range(len(levels)),
                ys,
                color=strat_color(s),
                marker=app_marker(ds, s),
                lw=1.8,
                ms=6,
                alpha=0.9,
            )
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_major_formatter(FuncFormatter(fmt_ratio))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.axhline(1, color="#333333", lw=0.8)
        ax.set_xticks(
            range(len(levels)),
            (
                [f"{p.cpu}×" for p in levels]
                if axis == "cpu"
                else [fmt_kbps(p.kbps) for p in levels]
            ),
        )
        ax.set_xlabel(
            "Spowolnienie procesora" if axis == "cpu" else "Przepustowość sieci"
        )
        ax.set_ylabel("Współczynnik degradacji (krotność wartości bazowej)")
        ax.set_title(
            "Odporność na spowolnienie CPU"
            if axis == "cpu"
            else "Odporność na ograniczenie sieci"
        )
    fig.suptitle(
        "Względna degradacja metryk ładowania (średnia geometryczna LCP, FCP, SI i TTI względem profilu bazowego)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.legend(
        handles=line_legend_handles(ds),
        loc="outside lower center",
        ncol=3 + len(ds.apps) // 2,
    )
    save(fig, "04_wzgledna_degradacja")


def compute_resilience(
    ds: Dataset, boot: Bootstrap
) -> dict[str, dict[str, Resilience]]:
    res: dict[str, dict[str, Resilience]] = {}
    for s in ds.sites:
        res[s.id] = {
            "cpu": resilience(ds, boot, s, ds.cpu_levels, CORE_METRICS),
            "net": resilience(ds, boot, s, ds.net_levels, CORE_METRICS),
            "cpu_lcp": resilience(ds, boot, s, ds.cpu_levels, [LCP]),
            "net_lcp": resilience(ds, boot, s, ds.net_levels, [LCP]),
        }
    return res


def plot_resilience_bars(ds: Dataset, res: dict, save: Saver) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), layout="constrained")
    for ax, key, title in [
        (axes[0], "cpu", "Odporność na spowolnienie CPU"),
        (axes[1], "net", "Odporność na ograniczenie sieci"),
    ]:
        order = sorted(ds.sites, key=lambda s: res[s.id][key].value)  # best on top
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
        "Wskaźnik odporności stron (średnia geometryczna zachowanej wydajności; LCP, FCP, SI, TTI; 95 % przedział ufności)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.legend(handles=strategy_handles(ds), loc="outside lower center", ncol=3)
    save(fig, "05_odpornosc_stron")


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
    fig.canvas.draw()
    # greedy label placement: try several offsets, keep the first that overlaps no earlier label/point
    pxs = {
        s.id: ax.transData.transform((res[s.id]["cpu"].value, res[s.id]["net"].value))
        for s in ds.sites
    }
    placed: list[tuple[float, float, float, float]] = []
    fs = 8.5
    for s in sorted(ds.sites, key=lambda s: pxs[s.id][0]):
        w, h = len(s.label) * fs * 0.62 * 100 / 72, fs * 1.5 * 100 / 72
        x0, y0 = pxs[s.id]
        for dx, dy, ha in [
            (12, 8, "left"),
            (12, -22, "left"),
            (-12, 8, "right"),
            (-12, -22, "right"),
            (12, 28, "left"),
            (-12, 28, "right"),
            (12, -42, "left"),
            (-12, -42, "right"),
        ]:
            bx0 = x0 + dx if ha == "left" else x0 + dx - w
            box = (bx0, y0 + dy, bx0 + w, y0 + dy + h)
            hits_label = any(
                not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3])
                for b in placed
            )
            hits_point = any(
                box[0] - 8 < px < box[2] + 8 and box[1] - 8 < py < box[3] + 8
                for px, py in pxs.values()
            )
            if not hits_label and not hits_point:
                break
        placed.append(box)
        ax.annotate(
            s.label,
            (res[s.id]["cpu"].value, res[s.id]["net"].value),
            xytext=(dx * 72 / 100, dy * 72 / 100),
            textcoords="offset points",
            ha=ha,
            fontsize=fs,
        )
    ax.set_xlabel("Odporność na spowolnienie CPU  →  większa odporność")
    ax.set_ylabel(
        "Odporność na ograniczenie sieci  →  większa odporność (skala logarytmiczna)"
    )
    ax.set_title("Odporność stron na pogorszenie warunków: CPU vs sieć", fontsize=13)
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
                label=app,
            )
            for i, app in enumerate(ds.apps)
        ],
        loc="lower right",
        fontsize=8.5,
    )
    save(fig, "06_odpornosc_cpu_vs_siec")


def gmean(xs) -> float:
    return math.exp(float(np.mean(np.log(xs))))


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
            g = gmean(vals)
            ax.hlines(g, i - 0.32, i + 0.32, color="#111111", lw=2.2, zorder=4)
            ax.text(
                i + 0.36, g, f"{fmt_pct(g)}", va="center", fontsize=9, fontweight="bold"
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
        Line2D([], [], color="#111111", lw=2.2, label="Średnia geometryczna strategii")
    ] + [
        Line2D(
            [],
            [],
            color="#555555",
            marker=APP_MARKERS[i % len(APP_MARKERS)],
            ls="",
            markersize=8,
            label=app,
        )
        for i, app in enumerate(ds.apps)
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3 + len(ds.apps) // 2)
    fig.suptitle(
        "Odporność w podziale na strategie renderowania (każdy punkt = jedna strona)",
        fontsize=13,
        fontweight="bold",
    )
    save(fig, "07_odpornosc_strategii")


def plot_within_app(ds: Dataset, res: dict, save: Saver) -> None:
    apps = [a for a in ds.apps if len({s.mode for s in ds.sites if s.app == a}) >= 2]
    if not apps:
        log.warning(
            "No application with 2+ rendering strategies, skipping within-app comparison"
        )
        return
    modes = [m for m in STRATEGY_ORDER if any(s.mode == m for s in ds.sites)]
    width = 0.8 / len(modes)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6), layout="constrained")
    for ax, kind in zip(axes, ["lcp", "cpu", "net"]):
        for j, mode in enumerate(modes):
            for i, app in enumerate(apps):
                site = next(
                    (s for s in ds.sites if s.app == app and s.mode == mode), None
                )
                if site is None:
                    continue
                x = i - 0.4 + width * (j + 0.5)
                if kind == "lcp":
                    v, e = (
                        ds.mean(site, ds.baseline, LCP),
                        ds.std(site, ds.baseline, LCP),
                    )
                    ax.bar(
                        x,
                        v,
                        width * 0.92,
                        yerr=e,
                        color=STRATEGY_STYLE[mode]["color"],
                        capsize=3,
                        error_kw={"elinewidth": 1},
                    )
                    ax.text(x, v + e, pl(v, 0), ha="center", va="bottom", fontsize=8)
                else:
                    r = res[site.id][kind]
                    ax.bar(
                        x,
                        r.value,
                        width * 0.92,
                        color=STRATEGY_STYLE[mode]["color"],
                        yerr=[[r.value - r.lo], [r.hi - r.value]],
                        capsize=3,
                        error_kw={"elinewidth": 1},
                    )
                    ax.text(
                        x, r.hi, fmt_pct(r.value), ha="center", va="bottom", fontsize=8
                    )
        ax.set_xticks(range(len(apps)), apps)
        ax.grid(axis="x", visible=False)
        if kind == "lcp":
            ax.set_title("LCP w profilu bazowym")
            ax.set_ylabel("ms")
        else:
            ax.set_title(
                "Odporność na spowolnienie CPU"
                if kind == "cpu"
                else "Odporność na ograniczenie sieci"
            )
            if kind == "net":
                ax.set_yscale("log")
                ax.set_ylim(0.05, 1.0)
                ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
                ax.yaxis.set_minor_formatter(NullFormatter())
            else:
                ax.set_ylim(0, 1.1)
            ax.yaxis.set_major_formatter(FuncFormatter(fmt_pct))
    fig.legend(handles=strategy_handles(ds), loc="outside lower center", ncol=3)
    fig.suptitle(
        "Porównanie strategii renderowania w obrębie tej samej aplikacji",
        fontsize=13,
        fontweight="bold",
    )
    save(fig, "08_porownanie_w_ramach_aplikacji")


def plot_additivity_models(ds: Dataset, rows: list[Additivity], save: Saver) -> None:
    lcp_rows = [r for r in rows if r.metric == LCP]
    if not lcp_rows:
        return
    fig, axes = plt.subplots(
        1, 3, figsize=(16, 5.7), layout="constrained", sharex=True, sharey=True
    )
    lo = (
        min(min(r.observed, r.pred_add, r.pred_mult, r.pred_max) for r in lcp_rows)
        * 0.7
    )
    hi = (
        max(max(r.observed, r.pred_add, r.pred_mult, r.pred_max) for r in lcp_rows)
        * 1.4
    )
    combos = ds.combined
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
        for r in lcp_rows:
            pred = getattr(r, f"pred_{model}")
            errs.append(abs(math.log(r.observed / pred)))
            ax.scatter(
                pred,
                r.observed,
                s=70,
                color=strat_color(r.site),
                marker=COMBINED_MARKERS[combos.index(r.combined) % 5],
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
        med = math.exp(float(np.median(errs))) - 1
        ax.set_title(
            f"{MODEL_NAMES[model]}\nmediana błędu bezwzględnego: {pl(med * 100, 0)} %",
            fontsize=10.5,
        )
        ax.set_xlabel("LCP przewidziane przez model")
    axes[0].set_ylabel("LCP zmierzone (profil złożony)")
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
            for i, p in enumerate(combos)
        ]
        + [Patch(facecolor="#bbbbbb", alpha=0.4, label="±25 % od idealnej zgodności")]
    )
    fig.legend(handles=handles, loc="outside lower center", ncol=4)
    fig.suptitle(
        "Czy łączne pogorszenie CPU i sieci jest sumą pogorszeń? Zmierzone vs przewidziane LCP",
        fontsize=13,
        fontweight="bold",
    )
    save(fig, "09_addytywnosc_zmierzone_vs_przewidziane")


def plot_model_errors(ds: Dataset, rows: list[Additivity], save: Saver) -> None:
    metrics = CORE_METRICS
    fig, ax = plt.subplots(figsize=(11, 5.6), layout="constrained")
    width = 0.26
    for j, model in enumerate(["add", "mult", "max"]):
        vals = []
        for m in metrics:
            errs = [
                abs(math.log(r.observed / getattr(r, f"pred_{model}")))
                for r in rows
                if r.metric == m
            ]
            vals.append((math.exp(float(np.median(errs))) - 1) * 100)
        xs = np.arange(len(metrics)) + (j - 1) * width
        ax.bar(
            xs, vals, width * 0.95, color=MODEL_COLORS[model], label=MODEL_NAMES[model]
        )
        for x, v in zip(xs, vals):
            ax.text(x, v, f"{pl(v, 0)} %", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(np.arange(len(metrics)), [METRICS[m][1] for m in metrics])
    ax.set_ylabel("Mediana błędu bezwzględnego przewidywania [%]")
    ax.set_title(
        "Dokładność modeli łącznego pogorszenia (wszystkie strony i profile złożone)",
        fontsize=12.5,
    )
    ax.grid(axis="x", visible=False)
    ax.legend()
    save(fig, "10_addytywnosc_blad_modeli")


def plot_interaction_bars(ds: Dataset, rows: list[Additivity], save: Saver) -> None:
    lcp_rows = [r for r in rows if r.metric == LCP]
    if not lcp_rows:
        return
    combos = ds.combined
    spread = 0.26
    fig, ax = plt.subplots(figsize=(14, 6), layout="constrained")
    ymin, ymax = 0.25, 4.0
    ax.axhspan(
        1 - ADDITIVE_TOLERANCE,
        1 + ADDITIVE_TOLERANCE,
        color="#bbbbbb",
        alpha=0.35,
        lw=0,
        zorder=0,
    )
    ax.axhline(1, color="#222222", lw=1.2, zorder=1)
    for i in range(1, len(ds.sites)):
        ax.axvline(i - 0.5, color="#e4e4e4", lw=0.8, zorder=0)
    for j, comb in enumerate(combos):
        for i, s in enumerate(ds.sites):
            r = next(x for x in lcp_rows if x.site is s and x.combined is comb)
            if not math.isfinite(r.interaction):
                continue  # sum of single degradations <= 0: ratio undefined
            x = i + (j - (len(combos) - 1) / 2) * spread
            val = min(max(r.interaction, ymin), ymax)
            col = strat_color(s)
            if math.isfinite(r.ci_lo):
                ax.plot(
                    [x, x],
                    [max(r.ci_lo, ymin), min(r.ci_hi, ymax)],
                    color=col,
                    lw=1.6,
                    alpha=0.9,
                    zorder=2,
                )
            ax.scatter(
                x,
                val,
                s=75,
                marker=COMBINED_MARKERS[j % 5],
                zorder=3,
                facecolor=col if r.reliable else "white",
                edgecolor=col,
                linewidth=1.6,
            )
    ax.set_yscale("log", base=2)
    ax.set_ylim(ymin, ymax)
    ax.set_yticks([0.25, 0.5, 1, 2, 4], ["0,25", "0,5", "1", "2", "4"])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(-0.6, len(ds.sites) - 0.4)
    ax.set_xticks(
        range(len(ds.sites)), [s.label for s in ds.sites], rotation=30, ha="right"
    )
    ax.set_ylabel("Współczynnik interakcji I = Δ zmierzona / (Δ CPU + Δ sieć)")
    ax.grid(axis="x", visible=False)
    ax.text(
        1.005,
        0.97,
        "I > 1: super-addytywne\n(pogorszenia się wzmacniają)",
        transform=ax.transAxes,
        fontsize=8.5,
        va="top",
        color="#444444",
    )
    ax.text(
        1.005,
        0.03,
        "I < 1: sub-addytywne\n(opóźnienia się nakładają)",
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
            mfc="white",
            ls="",
            markersize=8,
            mew=1.6,
            label="mało wiarygodne (suma pogorszeń nieodróżnialna od zera)",
        ),
        Patch(
            facecolor="#bbbbbb",
            alpha=0.5,
            label=f"zakres „addytywny” (1 ± {pl(ADDITIVE_TOLERANCE, 2)})",
        ),
    ]
    handles += strategy_handles(ds)
    fig.legend(handles=handles, loc="outside lower center", ncol=4)
    fig.suptitle(
        "Współczynnik interakcji CPU × sieć dla LCP (I = 1: pogorszenia się sumują; pionowe odcinki: 95 % przedział ufności)",
        fontsize=12.5,
        fontweight="bold",
    )
    save(fig, "11_addytywnosc_wspolczynnik_interakcji")


def plot_interaction_heatmap(ds: Dataset, rows: list[Additivity], save: Saver) -> None:
    combos = ds.combined
    cols = [(c, m) for c in combos for m in CORE_METRICS]
    mat = np.full((len(ds.sites), len(cols)), np.nan)
    rel = np.zeros_like(mat, dtype=bool)
    for r in rows:
        if (
            r.metric not in CORE_METRICS
            or not math.isfinite(r.interaction)
            or r.interaction <= 0
        ):
            continue
        i, j = ds.sites.index(r.site), cols.index((r.combined, r.metric))
        mat[i, j] = math.log2(r.interaction)
        rel[i, j] = r.reliable
    fig, ax = plt.subplots(figsize=(15, 6.2), layout="constrained")
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if np.isnan(mat[i, j]):
                ax.text(
                    j, i, "–", ha="center", va="center", fontsize=8, color="#777777"
                )
                continue
            txt = pl(2 ** mat[i, j], 2) + ("" if rel[i, j] else "*")
            ax.text(
                j,
                i,
                txt,
                ha="center",
                va="center",
                fontsize=8,
                color="#111111" if abs(mat[i, j]) < 1.4 else "white",
                fontweight="normal" if rel[i, j] else "light",
            )
    ax.set_yticks(range(len(ds.sites)), [s.label for s in ds.sites])
    ax.set_xticks(range(len(cols)), [METRICS[m][1] for _, m in cols])
    for k, c in enumerate(combos):
        ax.text(
            (k + 0.5) * len(CORE_METRICS) - 0.5,
            -0.9,
            f"{c.cpu}× CPU + {fmt_kbps(c.kbps)}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
        if k:
            ax.axvline(k * len(CORE_METRICS) - 0.5, color="white", lw=4)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, pad=0.01, ticks=[-2, -1, 0, 1, 2])
    cb.ax.set_yticklabels(["0,25", "0,5", "1", "2", "4"])
    cb.set_label("Współczynnik interakcji I (skala logarytmiczna)")
    ax.set_title(
        "Współczynnik interakcji CPU × sieć dla metryk ładowania\n(niebieski: sub-addytywne, czerwony: super-addytywne; * – mało wiarygodne)",
        fontsize=12,
        pad=34,
    )
    save(fig, "12_addytywnosc_mapa_cieplna")


def plot_cpu_responsiveness(ds: Dataset, save: Saver) -> None:
    levels = [ds.baseline, *ds.cpu_levels]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), layout="constrained")
    for ax, metric, title in [
        (axes[0], "total-blocking-time", "Total Blocking Time (TBT)"),
        (axes[1], "max-potential-fid", "Max Potential FID"),
    ]:
        for s in ds.sites:
            ax.plot(
                range(len(levels)),
                [ds.mean(s, p, metric) for p in levels],
                color=strat_color(s),
                marker=app_marker(ds, s),
                lw=1.8,
                ms=6,
                alpha=0.9,
            )
        ax.set_yscale("symlog", linthresh=50)
        ticks = [0, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
        ax.set_yticks(ticks, [fmt_time(t) if t else "0 ms" for t in ticks])
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(0, ax.get_ylim()[1])
        ax.set_xticks(range(len(levels)), [f"{p.cpu}×" for p in levels])
        ax.set_xlabel("Spowolnienie procesora (sieć: 100 Mb/s)")
        ax.set_ylabel("Wartość metryki (skala symlog)")
        ax.set_title(title)
    fig.legend(
        handles=line_legend_handles(ds),
        loc="outside lower center",
        ncol=3 + len(ds.apps) // 2,
    )
    fig.suptitle(
        "Blokowanie wątku głównego a spowolnienie procesora",
        fontsize=13,
        fontweight="bold",
    )
    save(fig, "13_blokowanie_watku_a_cpu")


# ─── per-application comparison (one app, several rendering strategies) ──────

STRATEGY_MARKERS = {"csr": "o", "ssr": "s", "ssg": "^"}
# stacked "sum of separate degradations": baseline, + CPU delta, + network delta
STACK_COLORS = ("#d9d9d9", "#8c8c8c", "#3d3d3d")


def slugify(text: str) -> str:
    norm = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", norm.lower()).strip("-")


def strat_name(site: Site) -> str:
    return STRATEGY_STYLE.get(site.mode, {"name": site.mode.upper()})["name"]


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


def plot_app_overview(
    ds: Dataset, res: dict, sites: list[Site], app: str, save: Saver
) -> None:
    n = len(sites)
    width = 0.8 / n
    fig = plt.figure(figsize=(15, 5.8), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.8, 1])
    ax1, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

    metrics = [LCP, "first-contentful-paint", "speed-index", "interactive"]
    metrics.append("server-response-time")
    for j, s in enumerate(sites):
        xs = np.arange(len(metrics)) + (j - (n - 1) / 2) * width
        vals = [ds.mean(s, ds.baseline, m) for m in metrics]
        errs = [ds.std(s, ds.baseline, m) for m in metrics]
        ax1.bar(
            xs,
            vals,
            width * 0.92,
            yerr=errs,
            color=strat_color(s),
            capsize=3,
            error_kw={"elinewidth": 1, "ecolor": "#333333"},
        )
        for x, v, e in zip(xs, vals, errs):
            ax1.text(x, v + e, fmt_time(v), ha="center", va="bottom", fontsize=8.5)
    ax1.set_xticks(range(len(metrics)), [METRICS[m][1] for m in metrics])
    ax1.yaxis.set_major_formatter(FuncFormatter(fmt_time))
    ax1.set_ylim(0, ax1.get_ylim()[1] * 1.08)
    ax1.set_ylabel("Średnia ± odchylenie standardowe")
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
    ax2.set_ylabel("Wskaźnik odporności (100 % = brak degradacji)")
    ax2.set_title("Odporność na pogorszenie warunków")
    ax2.grid(axis="x", visible=False)

    fig.suptitle(
        f"{app}: profil bazowy i odporność – porównanie strategii renderowania",
        fontsize=13,
        fontweight="bold",
    )
    fig.legend(
        handles=[
            Patch(facecolor=strat_color(s), label=f"{strat_name(s)} – {site_host(s)}")
            for s in sites
        ],
        loc="outside lower center",
        ncol=n,
    )
    save(fig, "01_wydajnosc_i_odpornosc")


def plot_app_degradation(ds: Dataset, sites: list[Site], app: str, save: Saver) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), layout="constrained")
    for row, axis in enumerate(["cpu", "net"]):
        levels = [ds.baseline, *(ds.cpu_levels if axis == "cpu" else ds.net_levels)]
        xlabels = (
            [f"{p.cpu}×" for p in levels]
            if axis == "cpu"
            else [fmt_kbps(p.kbps) for p in levels]
        )
        what = "spowolnienie CPU" if axis == "cpu" else "ograniczenie sieci"
        xlabel = "Spowolnienie procesora" if axis == "cpu" else "Przepustowość sieci"
        x = np.arange(len(levels))
        for col, kind in enumerate([LCP, "interactive", "relative"]):
            ax = axes[row][col]
            ends: list[tuple[float, str, str]] = []
            for s in sites:
                color = strat_color(s)
                if kind == "relative":
                    ys = np.array(
                        [1.0]
                        + [
                            degradation_factor(ds, s, p, CORE_METRICS)
                            for p in levels[1:]
                        ]
                    )
                else:
                    ys = np.array([ds.mean(s, p, kind) for p in levels])
                    sd = np.array([ds.std(s, p, kind) for p in levels])
                    ax.fill_between(
                        x,
                        np.maximum(ys - sd, ys * 0.05),
                        ys + sd,
                        color=color,
                        alpha=0.15,
                        lw=0,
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
                txt = fmt_ratio(ys[-1]) if kind == "relative" else fmt_time(ys[-1])
                ends.append((float(ys[-1]), txt, color))
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
            ax.yaxis.set_minor_formatter(NullFormatter())
            if kind == "relative":
                ax.axhline(1, color="#333333", lw=0.8)
                ax.yaxis.set_major_formatter(FuncFormatter(fmt_ratio))
                ax.set_ylabel("Krotność wartości bazowej (skala log.)")
                title = f"Względna degradacja – {what}\n(śr. geom. LCP, FCP, SI, TTI)"
            else:
                ax.yaxis.set_major_formatter(FuncFormatter(fmt_time))
                ax.set_ylabel("Wartość (skala log.)")
                title = f"{METRICS[kind][1]} – {what}"
            ax.set_xticks(x, xlabels)
            ax.set_xlim(-0.25, len(levels) - 1 + 0.75)
            ax.set_xlabel(xlabel)
            ax.set_title(title)
            ax.set_ylim(*ax.get_ylim())
            label_line_ends(ax, len(levels) - 1 + 0.15, ends)
    fig.suptitle(
        f"{app}: degradacja metryk ładowania – porównanie strategii renderowania\n"
        "(linia: średnia, obszar: ± odchylenie standardowe)",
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
                label=f"{strat_name(s)} – {site_host(s)}",
            )
            for s in sites
        ],
        loc="outside lower center",
        ncol=len(sites),
    )
    save(fig, "02_degradacja")


def plot_app_additivity(
    ds: Dataset, rows: list[Additivity], sites: list[Site], app: str, save: Saver
) -> None:
    metrics = [LCP, "interactive"]
    combos = ds.combined
    fig, axes = plt.subplots(
        len(metrics),
        len(combos),
        figsize=(5.6 * len(combos), 4.8 * len(metrics)),
        layout="constrained",
        squeeze=False,
    )
    bw = 0.36
    for mi, m in enumerate(metrics):
        for ci, comb in enumerate(combos):
            ax = axes[mi][ci]
            tops: list[float] = []
            for k, s in enumerate(sites):
                r = next(
                    (
                        x
                        for x in rows
                        if x.site is s and x.combined is comb and x.metric == m
                    ),
                    None,
                )
                if r is None:
                    continue
                dc = max(0.0, r.m_cpu - r.base)
                dn = max(0.0, r.m_net - r.base)
                xl, xr = k - 0.2, k + 0.2
                ax.bar(xl, r.base, bw, color=STACK_COLORS[0], edgecolor="white")
                ax.bar(
                    xl, dc, bw, bottom=r.base, color=STACK_COLORS[1], edgecolor="white"
                )
                ax.bar(
                    xl,
                    dn,
                    bw,
                    bottom=r.base + dc,
                    color=STACK_COLORS[2],
                    edgecolor="white",
                )
                ax.bar(xr, r.observed, bw, color=strat_color(s), edgecolor="white")
                pred = r.base + dc + dn
                top = max(pred, r.observed)
                tops.append(top)
                ax.text(
                    xl, pred, fmt_time(pred), ha="center", va="bottom", fontsize=8.5
                )
                ax.text(
                    xr,
                    r.observed,
                    fmt_time(r.observed),
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                )
                if math.isfinite(r.interaction):
                    txt = f"I = {pl(r.interaction, 2)}" + ("" if r.reliable else "*")
                else:
                    txt = "I: brak"
                ax.text(
                    k,
                    top * 1.14,
                    txt,
                    ha="center",
                    va="bottom",
                    fontsize=10,
                    fontweight="bold",
                    color="#222222" if r.reliable else "#888888",
                )
            ax.set_ylim(0, max(tops) * 1.32 if tops else 1)
            ax.yaxis.set_major_formatter(FuncFormatter(fmt_time))
            ax.set_xticks(range(len(sites)), [strat_name(s) for s in sites])
            ax.set_xlim(-0.6, len(sites) - 0.4)
            ax.grid(axis="x", visible=False)
            if mi == 0:
                ax.set_title(f"{comb.cpu}× CPU + {fmt_kbps(comb.kbps)}")
            if ci == 0:
                ax.set_ylabel(METRICS[m][1])
    fig.suptitle(
        f"{app}: czy pogorszenia CPU i sieci się sumują?\n"
        "lewy słupek: suma pogorszeń z osobnych pomiarów, prawy: pomiar łączny; "
        "I = Δ zmierzona / (Δ CPU + Δ sieć); * – mało wiarygodne; brak – suma pogorszeń ≤ 0",
        fontsize=12,
        fontweight="bold",
    )
    handles = [
        Patch(facecolor=STACK_COLORS[0], label="Profil bazowy (suma)"),
        Patch(facecolor=STACK_COLORS[1], label="+ pogorszenie od samego CPU (suma)"),
        Patch(facecolor=STACK_COLORS[2], label="+ pogorszenie od samej sieci (suma)"),
    ] + [
        Patch(facecolor=strat_color(s), label=f"Zmierzone: {strat_name(s)}")
        for s in sites
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3 + len(sites) // 2)
    save(fig, "03_addytywnosc")


def plot_per_app(ds: Dataset, res: dict, rows: list[Additivity], save: Saver) -> None:
    for app in ds.apps:
        sites = [s for s in ds.sites if s.app == app]
        if len({s.mode for s in sites}) < 2:
            log.info("Skipping per-app charts for %s (only one strategy)", app)
            continue
        log.info(
            "Per-app charts for %s: %s", app, ", ".join(strat_name(s) for s in sites)
        )
        sub = save.sub("aplikacje", slugify(app))
        plot_app_overview(ds, res, sites, app, sub)
        plot_app_degradation(ds, sites, app, sub)
        plot_app_additivity(ds, rows, sites, app, sub)


# ─── tables + log summaries ───────────────────────────────────────────────────


def write_tables(out_dir: Path, ds: Dataset, res: dict, rows: list[Additivity]) -> None:
    tdir = out_dir / "tables"
    tdir.mkdir(parents=True, exist_ok=True)

    with open(tdir / "resilience_scores.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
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
                "cpu_resilience_lcp_only",
                "net_resilience_lcp_only",
            ]
        )
        for s in ds.sites:
            r = res[s.id]
            w.writerow(
                [
                    s.id,
                    s.app,
                    s.mode,
                    *(
                        round(v, 4)
                        for v in (
                            r["cpu"].value,
                            r["cpu"].lo,
                            r["cpu"].hi,
                            r["net"].value,
                            r["net"].lo,
                            r["net"].hi,
                            r["cpu_lcp"].value,
                            r["net_lcp"].value,
                        )
                    ),
                ]
            )

    with open(tdir / "additivity.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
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
                "interaction",
                "interaction_ci_lo",
                "interaction_ci_hi",
                "reliable",
                "category",
            ]
        )
        for r in rows:
            w.writerow(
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
                    *(
                        round(v, 3) if math.isfinite(v) else ""
                        for v in (r.interaction, r.ci_lo, r.ci_hi)
                    ),
                    r.reliable,
                    r.category,
                ]
            )
    log.info("Saved tables to %s", tdir)


def log_summaries(ds: Dataset, res: dict, rows: list[Additivity]) -> None:
    log.info(
        "Resilience scores (geometric mean retention, %s):",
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
                "  strategy %s (n=%d): geometric mean CPU %.1f%%, NET %.1f%%",
                mode.upper(),
                len(g),
                gmean([res[s.id]["cpu"].value for s in g]) * 100,
                gmean([res[s.id]["net"].value for s in g]) * 100,
            )

    log.info("Additivity of CPU and network degradation:")
    for m in CORE_METRICS:
        sub = [r for r in rows if r.metric == m]
        cats = {
            c: sum(1 for r in sub if r.category == c)
            for c in ["sub-additive", "additive", "super-additive", "unreliable"]
        }
        inter = [
            r.interaction for r in sub if r.reliable and math.isfinite(r.interaction)
        ]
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
            "  %-4s cases=%d  %s  median I (reliable)=%s  median abs. error: additive %.0f%%, multiplicative %.0f%%, bottleneck %.0f%%",
            METRICS[m][1],
            len(sub),
            cats,
            f"{np.median(inter):.2f}" if inter else "n/a",
            err["add"],
            err["mult"],
            err["max"],
        )


# ─── main ─────────────────────────────────────────────────────────────────────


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
    ap.add_argument(
        "--boot",
        type=int,
        default=2000,
        help="bootstrap resamples for confidence intervals",
    )
    ap.add_argument("--seed", type=int, default=42)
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
    out_dir = args.out or DEFAULT_OUT_DIR / ds.run_id
    save = Saver(out_dir, [f.strip() for f in args.formats.split(",") if f.strip()])

    boot = Bootstrap(ds, args.boot, args.seed)
    log.info(
        "Computing resilience scores and additivity (bootstrap: %d resamples)",
        args.boot,
    )
    res = compute_resilience(ds, boot)
    rows = additivity(ds, boot, CORE_METRICS)
    log_summaries(ds, res, rows)
    write_tables(out_dir, ds, res, rows)

    log.info("Generating charts into %s", out_dir)
    if args.only in ("all", "apps"):
        plot_per_app(ds, res, rows, save)
    if args.only in ("all", "overview"):
        ov = save.sub("przekrojowe")
        plot_baseline(ds, ov)
        plot_degradation(ds, ov, "cpu")
        plot_degradation(ds, ov, "net")
        plot_relative_degradation(ds, ov)
        plot_resilience_bars(ds, res, ov)
        plot_resilience_scatter(ds, res, ov)
        plot_strategy_summary(ds, res, ov)
        plot_within_app(ds, res, ov)
        plot_additivity_models(ds, rows, ov)
        plot_model_errors(ds, rows, ov)
        plot_interaction_bars(ds, rows, ov)
        plot_interaction_heatmap(ds, rows, ov)
        plot_cpu_responsiveness(ds, ov)
    log.info("Done: %d charts written to %s", save.count, out_dir)


if __name__ == "__main__":
    main()