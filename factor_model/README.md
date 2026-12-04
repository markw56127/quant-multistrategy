# Multi-Factor Equity Model

> **DATA AUDIT (2026-12-02), current numbers:** value+quality net Sharpe −0.03 dev / −0.11 OOS; the 2010–2015 pre-registered extension fails all three bars (Sharpe −0.78). Numbers below predate
> this fix. See [../DATA_AUDIT_2026-12.md](../DATA_AUDIT_2026-12.md).

**Status:** BUILT — value+quality composite, survivorship-corrected.

> **SPLIT-LOOKAHEAD CORRECTION (2026-09-26):** market cap was adjusted price × as-reported
> EDGAR shares, which leaked future splits into B/P, E/P and S/P ([../SPLIT_FINDING.md](../SPLIT_FINDING.md)).
> A second fix (TTM flows were dropping Q4s, which corrupted E/P, S/P and ROE) followed the
> same day. With both, the value+quality book is **dev −0.12 / OOS −0.23 net Sharpe**
> (was 0.62 / 0.25). The buffered variant is dev 0.02 overall. **There is no edge in either
> window.** Every dev number below this banner
> predates the fix and is **not** valid. `results/*.csv` are the corrected runs.


> **TRUE-OOS UPDATE (2026-06):** the dev-period (2016–2024) Sharpe 0.61 below
> **degraded to +0.25 on true out-of-sample data (2025–2026)** — real but marginal,
> within one standard error of its dev value. The two-sleeve book that combined this
> with PEAD fell from dev 0.75 to ~0 OOS. See [../OOS_FINDING.md](../OOS_FINDING.md).
> The Fama-MacBeth confirmation (value premium t≈3, full sample) is in
> [../factor_research/](../factor_research/). Numbers below are the development period.

## Alpha decay by era and partial adjustment (2026-10-29)

**No evidence the premium is shrinking** (`../factor_research/ic_by_era.py`, 126
months). Value rank IC by era: 2016-19 −0.012, 2020-22 +0.022, 2023-26 +0.020 (none
individually significant; trend +0.005/yr, HAC t +1.4). Quality fades: +0.018 →
+0.011 → −0.008 (trend t −1.1). The value+quality composite is flat (+0.006, +0.025,
+0.012; trend t +0.6). Value's pooled edge came late, not early, so "arbitraged away"
is not what the data show; "too noisy to see a trend either way" is.

**Partial adjustment `w_t = (1−g)·w_{t−1} + g·aim_t`** (`../mpc_partial_adjust.py`,
pre-registered, NOT adopted). Unlike the hard buffer, it does **not** dilute the
signal: dev gross Sharpe is unchanged (0.92 → 0.93 at g=0.5). But it also gains
almost nothing, because cost drag is small: dev net 0.71 → 0.73 at g=0.5 (bar was
+0.05) and turnover fell 22% (bar 25%; forced exits from the point-in-time universe
add churn that cannot be smoothed away). g=0.25: turnover −43%, dev net 0.73. The
OOS improvement (0.05 → 0.17 → 0.39) is 18 months of noise and was not used. Upper
bound on any gain was the gross−net gap, ~0.2 Sharpe; the realised gain is ~0.02.
Takeaway: transaction costs are not what limits this sleeve, so cost-aware
construction is not where improvement lives.

## Pre-2016 extension (2026-10-29): pre-registered bar FAILED, direction consistent

Frozen config re-run on 2010-2015 (first signals 2011; XBRL limits how far back
EDGAR fundamentals go) — data the config never saw. Bar, fixed beforehand in
`config_2010_2015.yaml`: net Sharpe > 0, bootstrap P(S<=0) < 0.10, value IC > 0.

| window | months | net Sharpe | 95% CI (stationary bootstrap) | P(S<=0) |
|---|---|---|---|---|
| 2011-2015 (new) | 59 | 0.29 | [-0.48, 1.05] | 0.22 |
| 2016-2026 | 125 | 0.55 | [0.01, 1.07] | 0.02 |
| pooled | 184 | 0.47 | [0.05, 0.90] | 0.02 |

Sharpe > 0 and value IC +0.019 (t +1.7) passed; the P(S<=0) < 0.10 criterion
FAILED (0.22): 59 months cannot distinguish 0.29 from zero. Value alone was
stronger (Sharpe 0.71) while quality was negative (-0.20) in this window.
Residual survivorship is worse here: only 65% of ever-members have price data
(vs ~81% in 2016+), so the 0.29 is, if anything, upward-biased. Config NOT
retuned. Pooled evidence is mildly positive but wide, and the pooled window mixes
data vintages. Script: `factor_model/eval_2010_2015.py`; uncertainty
tooling: `../sharpe_uncertainty.py`; drawdown-layer experiment (failed):
`../reach_avoid_dd.py`.

## Turnover-buffer experiment (2026-07): tested, NOT adopted

A pre-registered buffered-membership rule (enter top/bottom 20%, hold until
leaving 40% — the standard 2x buffer convention; adopt only if turnover falls
≥ 25% and neither dev nor OOS net Sharpe degrades > 0.05) **failed on the dev
leg**: turnover −54% (0.33 → 0.15/mo) but dev net Sharpe 0.72 → 0.51. The
gross comparison (0.86 → 0.80) shows the cause is **signal dilution, not
costs** — the buffer holds ~116 names/side instead of 88, and the extras are
the weaker-ranked ones. At 10 bps costs the drag saved (~0.2%/yr) is smaller
than the dilution. OOS improved (0.29 → 0.94) but 18 months is noise, and
adopting on that basis is the cherry-pick the rule exists to prevent.

Verdict: the canonical book stays unbuffered. The implementation remains
available (`portfolio.buffer_mult` / `--buffer-mult 2.0`,
`construction.buffered_long_short_weights`) because the trade-off reverses at
institutional cost assumptions (≥ ~50 bps, cf. `../factor_research` breakeven).
Comparison artifact: `results/backtest_buffered.csv`.

## Results (v0, survivorship-free, 2016-2024, long-short market-neutral)

| Composite | Total | Sharpe | Max DD | Notes |
|-----------|-------|--------|--------|-------|
| **value + quality** | **+33.1%** | **0.61** | −9.3% | positive 7/9 yrs, +6.6% in 2022 crash |
| value + quality + momentum | +5.2% | 0.14 | −10.3% | momentum drags |
| value only | +46.8% | 0.41 | −25.5% | higher return, much deeper drawdown |

Per-factor long-short Sharpes (survivorship-free):
value +0.41, quality +0.27, size +0.26, low_vol −0.16, momentum −0.27.

**Key finding — survivorship bias is real and large.** The size factor read
+187% (Sharpe 1.44, positive every single year) on the *current*-constituent
universe. After (a) point-in-time membership and (b) keeping delisted names'
prices, it collapsed to a realistic +23% (Sharpe 0.26) — matching the
literature that the size premium is ~dead post-1980s. Value and quality
survived the correction; they are the genuine signal.

**Known limitation:** ~19% of historical members (145/755) have no free price
data (full delistings/bankruptcies — disproportionately the worst outcomes),
so a residual upward bias remains. Proper fix needs CRSP/Compustat.

## Original plan (below) — mostly realised


## Concept

The workhorse of quantitative equity investing (AQR, Dimensional, LSV, BlackRock
Scientific Active Equity). Rank stocks on several well-documented, academically
validated factors, combine into a composite score, build a portfolio from the
spread.

The core insight that fixes our `sector_model` problem: **factors have
different regime strengths and partially cancel each other's weaknesses.**
Value works when momentum crashes (2022); momentum works when value stagnates
(2020-2021). Running them together gives a smoother equity curve than any single
factor — diversification across *factors*, not just stocks.

## The factors (each with academic grounding)

| Factor | Definition | Reference |
|--------|-----------|-----------|
| **Value** | Book/Price, Earnings/Price, sales/EV | Fama & French (1992) |
| **Momentum** | 12-1 month return | Jegadeesh & Titman (1993) |
| **Quality** | ROE, earnings stability, low accruals, gross profitability | Novy-Marx (2013) |
| **Low Volatility** | inverse of trailing volatility | Ang et al. (2006) |
| **Size** | small-cap premium (use carefully) | Banz (1981) |

## Methodology

1. **Universe:** Russell 1000 or full S&P 500 (start with S&P 500 — reuse the
   `sector_model` universe and EDGAR pipeline).
2. **Factor computation:** cross-sectional z-score each factor at each rebalance.
3. **Combination:** equal-weight composite to start (don't optimise weights —
   that's where overfitting creeps in). Equal-weighting factors is remarkably
   robust (DeMiguel et al. 2009, "1/N" result).
4. **Portfolio:** long top quintile, optionally short bottom quintile
   (see `longshort_model`).
5. **Neutralisation:** sector-neutralise so you're not just making a sector bet
   (e.g., value tilts you into financials/energy by construction). Demean each
   factor within sector before combining.

## What to reuse from sector_model

- `data/sec_edgar.py` — fundamentals (EPS, revenue, shares, margins)
- `data/universe.py` — price fetching, missing-data handling
- `data/sp500.py` — universe + GICS sector labels (needed for sector-neutralisation)
- Walk-forward backtest skeleton from `train_sp500.py`

## What's genuinely different from sector_model

- No two-layer rotation. Factors ARE the alpha; no separate macro layer.
- Cross-sectional ranking across the *whole universe* at once, not within sectors.
- Sector-neutralisation instead of sector-selection.
- Fama-MacBeth regression option: regress forward returns on factor exposures
  cross-sectionally each period → get factor returns AND t-stats directly.
  This tells you which factors are actually paying off and is the standard
  academic validation method.

## First milestone

Reproduce the classic result: a value+momentum+quality equal-weight composite,
long-short, sector-neutral, should give a Sharpe of 0.8-1.2 gross of costs over
2015-2024. If we can't reproduce the textbook result, something is wrong with
the pipeline.
