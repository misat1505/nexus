# Wizualizacja wyników benchmarków

Skrypty generujące wykresy i tabele do pracy magisterskiej *„Analiza wpływu wybranych strategii
renderowania na metryki Core Web Vitals w aplikacjach internetowych”* na podstawie wyników
`benchmarks/benchmark-sites.ts` (`benchmark-output/lighthouse-runs/<runId>/`).

Cały kod jest w jednym pliku: `generate_plots.py` (analiza oparta na medianach i metodach dla małych prób, opis niżej).

## Uruchomienie

```bash
cd benchmarks/visualization
uv sync
uv run generate_plots.py                      # ostatni run
uv run generate_plots.py --run 2026-10-30T14-26-56-144Z
uv run generate_plots.py --only apps          # tylko wykresy per aplikacja
uv run generate_plots.py --formats png,pdf --boot 10000
```

Opcje: `--runs-dir`, `--run`, `--out`, `--formats` (`png,pdf,svg`), `--boot` (liczba prób bootstrapu,
domyślnie 5000), `--seed` (domyślnie 42, wyniki są powtarzalne), `--only {all,apps,overview}`.

Logi skryptu są po angielsku, teksty na wykresach po polsku.

## Wyniki

```
plots/<runId>/
  aplikacje/<aplikacja>/            # jedna aplikacja, wszystkie jej strategie na jednym wykresie
    01_wydajnosc_i_odpornosc.png    # mediany metryk w profilu bazowym + wskaźniki odporności
    02_degradacja.png               # LCP, TTI i względna degradacja vs spowolnienie CPU / sieci
    03_addytywnosc.png              # suma pogorszeń vs pomiar łączny (CPU + sieć)
    04_porownanie_strategii.png     # mapa ciepła: iloraz median i istotność (test permutacyjny)
  przekrojowe/                      # wszystkie aplikacje razem
    05_odpornosc_stron.png
    06_odpornosc_cpu_vs_siec.png
    07_odpornosc_strategii.png
    08_addytywnosc_zmierzone_vs_przewidziane.png
    09_addytywnosc_blad_modeli.png
    10_addytywnosc_odchylenie.png
    11_dobor_estymatora.png         # uzasadnienie użycia mediany (rozkłady, pomiary odstające)
  tables/
    summary_median.csv              # każda para strona × profil × metryka: mediana, CI, średnia, ...
    resilience_scores.csv
    additivity.csv
    strategy_comparisons.csv
```

Aplikacje z jedną strategią są pomijane na wykresach per aplikacja. Nowe strony z kilkoma
strategiami dostają je automatycznie.

### Dodawanie stron i opisy na wykresach

W `generate_plots.py` (sekcja `configuration`) są dwa słowniki, oba opcjonalne – bez wpisu użyte
zostanie id strony:

* `SITE_META` – id strony → (nazwa aplikacji, etykieta na wykresach). Strony o tej samej nazwie
  aplikacji trafiają na wspólne wykresy per aplikacja. Aplikacja **Nexus** to `linkup-frontend`
  (CSR, React) i `linkup-next` (SSG, Next.js).
* `SITE_TECH` – id strony → technologia dopisywana do strategii w legendach i podpisach,
  np. `CSR (React)`, `SSG (Next.js)`.

Na wykresie `04_porownanie_strategii` wiersze to ułamki: strategia z licznika względem strategii
z mianownika (np. SSG / CSR), a wartość w komórce to iloraz median. Wartość poniżej 1 (niebieski)
oznacza, że strategia z licznika jest szybsza.

## Metodyka

Na parę (strona, profil) przypada 10 pomiarów. Rozkłady czasów ładowania są prawoskośne i zawierają
pomiary odstające (zimne starty, jitter sieci), dlatego skrypt nie używa średniej ani testów
zakładających normalność.

### 1. Estymator: mediana, bez odrzucania pomiarów

Wszystkie pomiary pozostają w analizie. Pomiary odstające (|x − mediana| > 3·1,4826·MAD) są tylko
oznaczane i liczone (`outliers_3mad` w `summary_median.csv`). Średnia i średnia obcięta (bez
najmniejszego i największego pomiaru) są zapisywane obok mediany, żeby można było pokazać, że wnioski
nie zależą od estymatora (jedynym wyraźnym wyjątkiem w danych jest `linkup-next`).

Dane z uruchomienia `2026-10-30T14-26-56-144Z`: różnica |średnia − mediana| / mediana wynosi typowo
2 %, w 10 % przypadków ponad 9 %, maksymalnie 47 %; w 48 % kombinacji jest co najmniej jeden pomiar
odstający. Kryterium 3·MAD jest dla n = 10 dość czułe, więc traktuj ten odsetek jako wskaźnik
skośności, a nie liczbę „błędnych” pomiarów.

### 2. Przedziały ufności

* **Pojedyncza mediana** (wąsy na słupkach, pasma na wykresach liniowych): dokładny przedział
  nieparametryczny ze statystyk pozycyjnych `[x₍₂₎, x₍₉₎]`. Dla n = 10 jego rzeczywiste pokrycie
  wynosi 97,9 % (przedział 95 % nie jest osiągalny, wybieramy najbliższy konserwatywny).
* **Wielkości złożone** (wskaźnik odporności, test addytywności): bootstrap percentylowy median.
  Losowane są **całe przebiegi** – te same indeksy dla wszystkich metryk jednego przebiegu, żeby zachować
  korelację LCP/FCP/SI/TTI (poprzednia wersja losowała metryki niezależnie, co zawężało przedziały
  wskaźnika złożonego). Różne profile pochodzą z niezależnych sesji przeglądarki i są losowane osobno.

Symulacja (lognormalne czasy z 10 % wolnych pomiarów, n = 10, 1500 powtórzeń, nominalnie 95 %):
pokrycie dla ilorazu median wynosiło ok. 96 % (bootstrap percentylowy), 94 % (BCa), a dla ilorazu
średnich tylko ok. 91 %. Dlatego dla median użyto prostego bootstrapu percentylowego.

### 3. Wskaźnik odporności

Dla poziomu obciążenia *l* i metryki *m*: `q = min(1, mediana_bazowa / mediana_l)` – zachowana część
szybkości (50 % = metryka spowolniła dwukrotnie; ucięte do 100 %, bo „szybciej niż baseline” pod
obciążeniem to szum). **Odporność** = średnia geometryczna `q` po poziomach jednej osi (CPU: 2×, 3×,
4×, 6×; sieć: 10 Mb/s, 1 Mb/s, 100 kb/s) i po metrykach LCP, FCP, SI, TTI. 100 % = brak degradacji.
TBT, CLS i TTFB nie wchodzą do wskaźnika (TBT w profilu bazowym jest bliskie zera, więc iloraz nie ma
sensu; CLS i TTFB nie są opóźnieniami ładowania).

Uwaga interpretacyjna: wskaźnik jest **względny**. Strona wolna już w profilu bazowym (np. Pokédex
SSR z TTFB ok. 730 ms) ma mniejszy narzut procentowy, więc wygląda na „odporną”. Czytaj go razem
z wartościami bezwzględnymi z wykresów `01` i `02`.

### 4. Porównanie strategii w obrębie aplikacji

Dla każdej pary strategii tej samej aplikacji, profilu i metryki (LCP, FCP, SI, TTI):

* dokładny dwustronny **test permutacyjny na sumie rang** (Mann–Whitney; obsługuje remisy, dla 10 vs 10
  sprawdzane jest wszystkie 184 756 permutacji),
* **delta Cliffa** (siła efektu, −1…1; dodatnia = druga strategia wolniejsza),
* **estymator Hodgesa–Lehmanna** przesunięcia w ms oraz iloraz median,
* **poprawka Holma** w rodzinie „aplikacja × metryka” (wszystkie pary i profile).

Wyniki: `tables/strategy_comparisons.csv` i wykres `04_porownanie_strategii`. Uwaga: różnice między
aplikacjami nie są „czystym” efektem strategii (inne frameworki, hosting), dlatego porównania
dotyczą tylko wariantów tej samej aplikacji.

### 5. Test addytywności pogorszeń CPU i sieci

Dla profilu złożonego (CPU *c* + sieć *n*), z medianami `b` (baseline), `m_c` (tylko CPU), `m_n`
(tylko sieć), `m_cn` (łączny):

* **model addytywny:** `b + (m_c − b) + (m_n − b)`,
* **model multiplikatywny:** `m_c · m_n / b`,
* **model wąskiego gardła:** `max(m_c, m_n)` (opóźnienia się nakładają, liczy się dłuższe).

Zamiast samego ilorazu `I = (m_cn − b) / ((m_c − b) + (m_n − b))`, który jest niestabilny przy
sumie bliskiej zera, testujemy **różnicę w ms** `Δ = m_cn − (m_c + m_n − b)` z 95 % przedziałem
bootstrapowym:

* przedział nie zawiera 0 i `Δ < 0` → **sub-addytywne** (opóźnienia częściowo się nakładają),
* przedział nie zawiera 0 i `Δ > 0` → **super-addytywne** (pogorszenia się wzmacniają),
* w przeciwnym razie → **zgodne z addytywnością**.

Dodatkowo raportowane jest odchylenie względne `m_cn / (suma) − 1`; wynik uznajemy za
**praktycznie addytywny**, gdy mieści się w ±15 % (`ADDITIVE_TOLERANCE`), bo istotność statystyczna
przy małej wariancji bywa większa niż znaczenie praktyczne (np. −1 s przy sumie 93 s). Na wykresie
`03_addytywnosc` pogrubione są tylko różnice istotne **i** większe niż 15 %.

W uruchomieniu `2026-10-30T14-26-56-144Z` z wykluczeniem (27 przypadków na metrykę) liczba przypadków
praktycznie addytywnych (odchylenie ≤ 15 %) wynosi: LCP 25, FCP 26, SI 25, TTI 19. Przypadki
super-addytywne: LCP 1, FCP 1, SI 0, TTI 6.

Błędy modeli trzeba czytać **osobno dla każdego profilu złożonego** (wykres `09`), bo uśrednienie po
profilach zawyża dokładność: przy 4× CPU + 100 kb/s opóźnienie od sieci jest o rzędy wielkości większe
niż od CPU, więc dopasuje się prawie każdy model poza multiplikatywnym. Mediana błędu bezwzględnego:

| LCP | 2× CPU + 10 Mb/s | 3× CPU + 1 Mb/s | 4× CPU + 100 kb/s |
|---|---|---|---|
| model addytywny | 6 % | 9 % | 2 % |
| model wąskiego gardła | 5 % | 14 % | 2 % |
| model multiplikatywny | 12 % | 40 % | 148 % |

Informatywny jest profil 3× CPU + 1 Mb/s, w którym oba czynniki mają porównywalny wpływ: model
addytywny jest tam dokładniejszy niż wąskiego gardła (LCP 9 % vs 14 %, TTI 10 % vs 24 %), czyli
opóźnienia od CPU i sieci raczej się sumują niż nakładają. Przy 10 Mb/s sieć ledwo wpływa na wynik, więc
wszystkie modele są zbliżone.

## Analiza wrażliwości: wykluczanie pomiarów odstających

Domyślnie **żaden pomiar nie jest odrzucany**. Opcjonalnie można uruchomić analizę wrażliwości:

```bash
uv run generate_plots.py --exclude-outliers            # wyniki w plots/<runId>-bez-odstajacych/
uv run generate_plots.py --exclude-outliers --exclude-z 3 --exclude-min-rel 0.2
```

Reguła jest jedna, z góry ustalona i stosowana jednakowo do **każdej** pary strona × profil.
Przebieg jest usuwany, gdy spełnione są **oba** warunki (dla jego LCP):

1. zmodyfikowany z-score `|x − mediana| / (1,4826·MAD)` przekracza 3,5 (Iglewicz i Hoaglin),
2. LCP odbiega od mediany o więcej niż 15 % mediany (`--exclude-min-rel`).

Drugi warunek jest potrzebny, bo w bardzo stabilnych parach MAD jest minimalny i sam z-score usuwał
przebiegi leżące zaledwie kilka procent od mediany (np. 9529 ms przy medianie 9118 ms). Usunięty
przebieg znika dla wszystkich metryk, żeby bootstrap całych przebiegów pozostał spójny. Lista usuniętych
przebiegów (z odchyleniem względnym) trafia do `tables/excluded_runs.csv`.

Dla uruchomienia `2026-10-30T14-26-56-144Z` reguła usuwa 42 z 990 przebiegów (4,2 %) w 33 z 99 par,
a liczba pomiarów w parze wynosi od 7 do 10 (66 par: 10, 26: 9, 5: 8, 2: 7). Wskaźniki odporności
i liczba istotnych porównań strategii nie zmieniają się względem reguły bez progu względnego; zmienia się
tylko to, że 8 przebiegów leżących blisko mediany zostaje w danych.

Diagnostyka doboru estymatora (wykres `11_dobor_estymatora` i sekcja „Estimator check” w logu) jest
zawsze liczona na danych **sprzed** wykluczenia, żeby uzasadnienie użycia mediany nie opierało się na
danych już oczyszczonych z odstających.

Wykresy podają rzeczywistą liczbę pomiarów i pokrycie przedziału mediany (np. „Mediana z 8–10 pomiarów,
pokrycie 96–99 %”), bo przy wykluczeniu n nie jest stałe. Test dryfu (`drift_significant`) używa
wartości krytycznych dla danego n.

Wniosek do pracy: oszacowania są odporne na wykluczenie, natomiast **istotność statystyczna
różnicy Nexus SSG vs CSR w profilu bazowym zależy od dwóch wolnych pomiarów** (bez wykluczenia p po
poprawce Holma wynosi 0,063, z wykluczeniem 0,0009). Należy raportować wynik główny i analizę wrażliwości
obok siebie. Czystym rozwiązaniem jest zwiększenie liczby pomiarów dla tej pary, np. do 30.

## Jak czytać wykres addytywności (`03_addytywnosc`)

Nad każdą parą słupków są dwie liczby: `I` i `Δ`. Styl tekstu mówi o wiarygodności:

* **pogrubione** – `Δ` istotnie różna od zera (95 % przedział ufności bez 0) i większa niż 15 % sumy,
* *kursywa* – odchylenie większe niż 15 % sumy, ale statystycznie niepewne (szeroki przedział, np. TTI
  przy 100 kb/s), więc nie należy go opisywać ani jako potwierdzone, ani jako brak efektu,
* szare – odchylenie w granicach ±15 % sumy (praktycznie addytywne).

## Ograniczenia

* **Małe próby:** n = 10 na parę; przedziały są szerokie tam, gdzie rozrzut jest duży (np. `linkup-next`).
* **Niezależność pomiarów:** pomiary w parze są wykonywane kolejno w jednej sesji Chrome. Skrypt
  sprawdza dryf (korelacja Spearmana numeru przebiegu z wartością; `drift_significant` w CSV) – w tych
  danych istotny dryf występuje w ok. 6 % kombinacji, czyli mniej więcej tyle, ile dałby przypadek.
* **Liczba stron:** po 2–4 strony na strategię (SSR tylko 2), więc agregaty „per strategia” są
  orientacyjne; mocniejsze są porównania wewnątrz aplikacji.
* **Wielokrotne testy:** poprawka Holma jest stosowana w obrębie aplikacji i metryki, nie globalnie.