# vol_surface — daily implied-volatility surfaces from the banked chains

**Status:** built 2026-10-08. Runs daily via launchd (`com.markwang.forward-tests`, 15:30 PT).
6 synthetic-truth tests in `test_surface.py`.

## What it does (per chain, per expiry): `surface.py`

1. **Quote filter:** bid > 0, ask > bid, relative spread < 50%, mid ≥ 0.05, at least 5
   days to expiry. For SPX, the PM-settled `SPXW` series is kept when the AM-settled
   `SPX` shares a third-Friday date: they are different contracts at different prices.
2. **Forward and discount from put–call parity:** a robust regression of C − P = D·F − D·K
   over strikes within ±5% of spot (3-MAD outlier pass). This absorbs dividends, borrow
   and rates with no assumptions. If the implied rate falls outside 0–10% (short-dated
   quote noise), D is fixed at a 4% rate and the forward still comes from parity.
3. **Own implied vols:** Black-76 on the forward, from OTM mids. Yahoo's IV column is
   not used: 8% of SPX contracts carry IV < 1%, and it differs from ours by a median 1.4
   vol points.
4. **No-arbitrage checks:** monotonicity and convexity of call prices in strike, counted
   only when a violation exceeds the bid/ask spread; Gatheral's butterfly-density
   condition on the fitted smile; calendar monotonicity of total variance. The fit checks
   cover only the quoted k-range, never SVI's extrapolation.
5. **SVI per expiry:** raw SVI, w(k) = a + b(ρ(k − m) + √((k − m)² + s²)), fitted in vol
   space with a soft-L1 loss (robust to stale quotes) and positivity as a penalty.
6. **Daily summary:** at 30 and 90 days, with total variance interpolated linearly in T at
   fixed k, **only inside each expiry's quoted k-range** (else NaN):
   - ATM vol
   - **skew** = IV(−sd) − IV(+sd)
   - **curvature** = ½[IV(−sd) + IV(+sd)] − ATM, with **sd = σ_ATM√T** (±1 standard
     deviation of the expected move, ≈ 16-delta put vs call)
   - **term slope** = ATM90 − ATM30
7. **Capture flag:** `regular` when the chain was fetched during that day's session,
   else `after_hours`. After-hours chains have stale or one-sided quotes, so treat them
   as diagnostics only.

## Data problems found and fixed while building it

| problem | symptom | fix |
|---|---|---|
| AM- and PM-settled SPX listed under one expiry | inflated contract counts; D = 0.91 | keep `SPXW` |
| stale deep-strike quotes | parity D = 0.93 on 2026-12-31 (≈30% rate) | ±5% band plus robust pass → D = 0.989 |
| mid-quote noise on 5-point strikes | 3,041 "convexity violations" | count only violations larger than the spread → 161 |
| checks run on SVI extrapolation | 37/42 butterfly failures | check only the quoted range → 0 |
| positivity enforced by rejection | short expiries left unfitted | penalty inside the fit → 42/42 fitted |
| summary read from SVI's extrapolated wings | AT&T "skew" 95 vol points; fixed ±10% often unquoted | quoted-range guard plus vol-scaled moneyness → 3 vol points |
| after-hours snapshots (2026-09-30, 10-06) | SPY ATM 20% vs ~12.6%; no stock surfaces | `capture` flag; signals use regular captures only |

## Outputs (write-only per day: safe on the iCloud-synced Desktop)

- `results/params/{date}.csv`: one row per underlying (SPX, SPY, QQQ, IWM and the stocks:
  the CORE 50, plus every S&P 500 member from 2026-10-19), with the summary parameters,
  fit/arbitrage diagnostics, `capture`, and a `core` flag
- `results/svi/{date}/{underlying}.csv`: per-expiry forward, discount factor, SVI
  parameters, fit error and checks

`python run_daily.py` processes any snapshot day not yet built (`--rebuild` refits
everything; `--resummarize` recomputes summaries from the saved SVI fits without refitting). SVI uses an analytic Jacobian and warm starts from the neighboring expiry: about 3 s per
stock surface (10× faster than the first version, with identical fits to 4 decimals), so
about 20–25 minutes a day for ~500 names.

## First readings

- **SPX and SPY agree** to within about 0.1 vol point on ATM vol, skew and curvature
  every day, from independent contracts (European cash-settled vs American ETF). That is
  the pipeline's best validation.
- **Index skew ≈ 4.5–5 vol points at ±1 sd vs single-stock median ≈ 1.4:** index skew
  prices correlation and crash risk (Bakshi–Kapadia–Madan 2003). Stock smiles are
  flatter. QQQ has the steepest index skew.
- **The term structure slopes upward** (SPX ATM 30d ≈ 13% → 90d ≈ 14%): a calm-market
  shape. IWM is nearly flat.
- **Variance risk premium:** over 13 days, SPY realized 10.1% (5-minute bars plus the
  overnight gap; 38% of variance is overnight) against VIX at 15.4%, so implied ran 1.5×
  realized.


## Geometry and PDEs: local vol and short-time geodesics (2026-12-17, exploratory)

`geometry.py` (known-answer tests in `test_geometry.py`): Dupire local vol from the SVI
surface, σ_loc² = ∂_T w / g(k), where g is the butterfly-density function already checked
above, so no-arbitrage ⇔ positive local variance. Also the risk-neutral density
(Breeden–Litzenberger, verified against finite differences of option prices).

**The geometric test.** Under local vol the metric ds = dx/σ_loc(x) governs short-time
behavior (Varadhan). Berestycki–Busca–Florent: as T → 0, implied vol is the harmonic mean of
local vol along the geodesic from spot to strike, and near the money the implied skew is
½ the local skew. Results on 35 regular-session SPX days (~960 slices to 120 days; 3%
of slices with any negative local variance excluded):

| maturity | ½-rule: implied skew ÷ local skew | geodesic error (±1 sd), local vol at T | same, time-averaged local vol |
|---|---|---|---|
| ≤ 7 d | **0.498** | 1.67 vol pts | 1.53 |
| 7–14 d | 0.522 | 2.01 | 0.88 |
| 14–30 d | 0.552 | 2.30 | **0.34** |
| 30–60 d | 0.599 | 1.77 | **0.44** |
| 60–120 d | 0.611 | 0.59 | 0.67 |

- **The ½ rule holds:** ≈ 0.50 at the shortest maturities, drifting as T grows, which is the
  signature of an exact short-time limit with O(T) corrections.
- **The level formula needs time-averaging.** SPX variance is strongly time-inhomogeneous
  (steep early term structure, event dates), so implied vol at T must be compared with
  local variance averaged over [0, T], not taken at T. With that, the error falls ~6× at
  14–60 days and then grows with T, as an O(T) correction should. The ≤ 7-day bucket is
  limited by numerics: local variance before the first listed expiry is held flat, and the
  shortest SVI slices are unstable.
- This study was exploratory and not pre-registered. The time-averaged version was added
  after seeing the first result, for the reason above, and both are reported.

Natural next steps: the stochastic-vol side of the geometry (SABR's hyperbolic-plane
heat kernel behind Hagan's formula, and Heston), fit to these slices and compared
with SVI.

## SABR and the hyperbolic plane (2026-12-21, exploratory, not pre-registered)

**The geometry.** With β = 0, SABR's generator is (ν²/2)·Δ_H on the Poincaré half-plane in
the coordinates (x, y) = ((νF − ρσ)/√(1−ρ²), σ): a shear removes the correlation, and what
remains is Brownian motion on H² for heat time t = ν²T/2. Prices are then integrals of
the H² heat kernel (`hyperbolic.py`), in geodesic polar coordinates around the starting point.
The kernel has two exact forms, both implemented and agreeing to 1e-6: McKean's closed form,
and the Mehler–Fock spectral integral over conical Legendre functions
P_{−1/2+iλ}(cosh r) = ₂F₁(½+iλ, ½−iλ; 1; −sinh²(r/2)).
Hagan's famous formula (`sabr.py`) is the short-time (Varadhan) limit of this kernel, with
a first-order correction in ν²T.

**Verified (`test_hyperbolic.py`, 8 tests, each against an independent answer):** kernel mass
= 1; McKean = Mehler–Fock; it solves the radial heat equation on H²; the Varadhan short-time
limit; the exact moments of F_T (mass 1, E[F_T] = F₀, E[(F_T−F₀)²] = α²(e^{ν²T}−1)/ν²); at
tiny ν the exact smile matches Hagan's expansion to 5e-6; a Monte Carlo of the SDE agrees
within 4 s.e.; quadrature error ≈ 2e-6 in normal vol (≈ 4e-5 vol points).

### Step 1: SABR vs SVI on the raw SPX quotes (36 regular days, 1,447 smiles, k from −0.6 to +0.4)

| expiry | smiles | SVI (5 par.) | SABR β=0 (3 par.) | β=½ | β=1 |
|---|---|---|---|---|---|
| 7–14 d | 170 | **0.28** | 0.95 | 1.03 | 1.12 |
| 14–30 d | 403 | **0.18** | 0.54 | 0.63 | 0.75 |
| 30–60 d | 254 | **0.12** | 0.32 | 0.40 | 0.51 |
| 60–120 d | 148 | 0.17 | **0.16** | 0.24 | 0.36 |
| 120–400 d | 472 | 0.15 | 0.17 | **0.15** | 0.25 |

Median RMSE, vol points. SABR has 3 parameters to SVI's 5, so it is expected to lose at
short expiries, where SPX smiles have more structure; it matches SVI from about 60 days.
- **β is identified here, contrary to the usual lore.** β = 0 fits better than β = 1 in 82%
  of 1,277 smiles (median advantage 0.18 vol points). The lore concerns narrow strike
  windows; this is the full quoted range. ρ and ν still shift with β (ρ −0.60 → −0.67, ν
  2.19 → 2.46), so parameters are comparable only at fixed β.
- **Parameters are stable day to day:** for 20–45-day expiries, ρ has a cross-day median
  −0.60 and IQR 0.12; ν has median 3.1 and IQR 0.2.

### Step 2: Hagan's expansion against the exact kernel (36 smiles, 6 days, ±2.5 σ_ATM√T window)

Hagan-calibrated β = 0 parameters, repriced with the exact kernel (vol points):

| expiry | ν²T | Hagan fit RMSE | gap RMS (Hagan − exact) | gap max | exact model at Hagan's params, RMSE vs market |
|---|---|---|---|---|---|
| ~7 d | 0.37 | 0.13 | 0.12 | 0.23 | 0.20 |
| ~14 d | 0.49 | 0.12 | 0.20 | 0.40 | 0.23 |
| ~30 d | 0.65 | 0.09 | 0.27 | 0.60 | 0.30 |
| ~60 d | 0.70 | 0.10 | 0.33 | 0.66 | 0.34 |
| ~90 d | 0.71 | 0.12 | 0.35 | 0.72 | 0.40 |
| ~180 d | 0.64 | 0.14 | 0.33 | 0.64 | 0.35 |

- **The expansion error is real and systematic.** The gap grows with ν²T (Spearman 0.82),
  as an expansion in ν²T should. SPX's vol-of-vol is large (ν²T of 0.4 to 0.7), so Hagan's
  O((ν²T)²) remainder is 0.1 to 0.7 vol points, comparable to or bigger than SPX bid/ask.
  The same gap in normal-vol terms is 1 to 2% (so it is the expansion, not the Black conversion).
- **Calibrating with the exact kernel moves the parameters by a stable amount:** Δρ = −0.035
  (IQR −0.038 to −0.028), Δν/ν = +4.1% (IQR +3.4% to +4.9%), Δα ≈ 0.
- **The market cannot tell the two calibrations apart:** the exact-calibrated fit has RMSE
  0.119 vs 0.121 for Hagan in Hagan. But they are different models: Hagan's parameters
  priced exactly give 0.33. Greeks and hedges from Hagan-calibrated parameters belong
  to dynamics other than the ones the parameters name.
- **No butterfly arbitrage in either** (Breeden–Litzenberger density positive everywhere in
  the window, and for Hagan out to −4σ on the low-strike side).

**A correction, kept visible.** A first pass reported "Hagan's density goes negative in 26 of 36
smiles". That was a bug of mine: the second difference assumed a uniform strike grid but the
strikes were log-spaced, which adds an error of about C′·Δk/h (largest in the low-strike
wing, where C′ ≈ −1). The tell was that the *exact* density, positive by construction, showed
the same negatives. Fixed with a uniform grid and a regression test
(`test_density_check_on_uniform_strikes_recovers_lognormal_density`).

**Limits.** β = 0 only (the best-fitting β in step 1, and the only one with this exact
kernel); 36 smiles from every sixth regular day; ±2.5σ window (deeper wings need more
quadrature accuracy than the grid gives); implied vols from 15-minute-delayed Yahoo mids.
Exploratory.

`python sabr_study.py` (step 1), `python sabr_exact_study.py` (step 2), `python sabr_report.py`
(summaries). Natural next steps: the exact kernel for ρ-sheared β = 1 (no closed form known to
me), Heston and its Mellin/Fourier structure against SVI, and a forward test of whether the
exact-vs-Hagan parameter shift predicts anything.

