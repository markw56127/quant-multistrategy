# technical_research — a technical-indicator information audit

Do technical indicators carry cross-sectional information about US large-cap
equities, and if so, **how many independent things are they actually
measuring?**

This sleeve exists because the repo had no technical work at all — every other
sleeve is fundamental cross-section (`factor_model`), events
(`earnings_model`), or macro futures (`trend_model`, `carry_model`). It is
built to answer a feature question, not to produce a strategy. The deliverable
is the measurement; a tradeable score is a possible by-product, and a negative
result is a perfectly good outcome that this repo publishes.

> **Status: run complete (2026-08-19).** `config.yaml` was written before the
> first real-data run and not edited in response to any result. Verdict at the
> bottom. Headline: **direction fails, volatility passes decisively** — the
> outcome the pre-registration predicted.

## The question this module is really about

Start from the honest version of the naive idea — "test 30 indicators, see
which predict returns, weight them into a score." It has two separate problems
buried in it, and conflating them is the mistake that makes these projects fail.

**Problem A — statistical multicollinearity.** RSI, stochastics, Williams %R,
CCI and a 20-day z-score are near-monotone transforms of each other. Fitted
weights over them are unstable, "which indicator matters" has no stable answer,
and naive significance testing over 30 correlated indicators massively
overstates confidence. **This is solvable**, and this module solves it:
cluster, orthogonalise, and test at the cluster level.

**Problem B — rank deficiency of information.** If 30 indicators span only 2
dimensions of *predictive* information, no rotation creates a third.
Orthogonalisation hands you residual directions that are statistically
independent but may be informationally empty. **This is not solvable by
technique.** You can decorrelate anything; you cannot manufacture signal.

PCA will happily return 66 orthogonal components. Components 3–66 are noise
with a tidy covariance matrix. The entire design below keeps these two
questions apart so that the answer to A is never mistaken for an answer to B.

## How you actually add dimensions

Since technique cannot create information, the module adds *information*.
Every classic indicator is a deterministic function of one OHLCV series over
overlapping windows, which is why they collapse. Four things genuinely differ:

1. **Sector-relative twins** (`*_rel`). A stock's RSI minus its sector's median
   RSI is a different *measurement*, not a transform: two names can share an
   RSI of 70 while one is the strongest in a weak sector and the other the
   weakest in a strong one.
2. **Path/shape features, not location features.** Most indicators ask "where
   is price in its recent range." The `shape` family asks about the *path* —
   return skew, up/down day asymmetry, drawdown geometry, downside-vs-upside
   vol, and the overnight-vs-intraday variance split (the only feature here
   that reads the Open).
3. **A second data series.** The `volume` family reads share count, not a
   transform of price. `vol_range_ratio` (Parkinson ÷ close-to-close vol) is
   the same trick inside the volatility family: it separates trending from
   choppy, which neither input does alone.
4. **A second-moment target.** Forward *volatility* alongside forward
   direction — see below.

And the one that is not another column at all:

5. **Regime conditioning.** If the panel truly holds two independent signals,
   the remaining upside is knowing *when* they work, not hunting a collinear
   third. Daniel & Moskowitz (2016) is the canonical case: momentum's payoff is
   state-dependent, and averaging over states hides it. Conditioning is held to
   a higher bar because slicing multiplies the test count.

## Two targets, two bars

| target | what it is | bar | why |
|---|---|---|---|
| `fwd_ret_vn_{h}` | forward return ÷ trailing 20d vol | OOS \|IC\| ≥ 0.01 | direction on liquid large-caps is the most-mined dataset in existence; base rate near zero |
| `fwd_vol_{h}` | realised vol over the forward window | OOS \|IC\| ≥ 0.10 | vol clustering is real and robust, so a *low* bar here would be self-flattery |

Vol-normalising the return target also disposes of the arbitrary-threshold
problem in any "gain / loss / neutral" framing: bands become multiples of
sigma, comparable across 2019 and 2022 and across names. The divisor is
*trailing* vol, so it is knowable at decision time.

The volatility target is the one with a real prior, and it is the one that
would actually be useful — it feeds position sizing for the existing sleeves
and `combine_strategies.py`, rather than becoming sleeve #12.

## Method

| stage | module | what it establishes |
|---|---|---|
| 1. panel | `panel.py` | survivorship-free PIT panel, 33 indicators + 33 sector-relative twins |
| 2. redundancy | `redundancy.py` | **Problem A** — effective N, PCA, VIF, cluster stability |
| 3. IC | `ic_study.py` | NW-corrected IC, BH at cluster level, dev vs true OOS |
| 4. orthogonalisation | `orthogonalize.py` | **Problem B** — what each family adds *beyond* its predecessors |
| 5. score | `score.py` | the composite, net of costs, + the NVDA case study |
| 6. conditioning | `run.py` | do the survivors only work in certain regimes? |

Stage 2 runs **before** any IC is computed, so the multiple-testing correction
uses the true effective N. Deciding how many tests you ran after seeing which
ones worked is the oldest way to fool yourself in this business.

### Three corrections that change the answer

- **Newey-West standard errors.** The panel is sampled weekly but targets look
  up to 63 days forward, so consecutive IC observations share most of their
  return window. A naive t-stat treats them as independent. Every t here is
  NW-corrected at lag `ceil(horizon / 5)`; the raw `naive_t` is reported
  alongside so the size of the correction is visible.
- **Multiple testing at the cluster level.** BH over ~6 clusters, not over 66
  near-duplicate indicators — the latter is both wrong (the tests are not
  independent) and needlessly brutal.
- **True out-of-sample.** Dev is < 2025-01-01; 2025+ was never inspected while
  building this module. A family passes only if it clears the dev t-bar *and*
  keeps its sign out of sample — the standard since `OOS_FINDING.md`.

### The planted canary

`rev_williams` is, by construction, exactly `rev_stoch_k - 100`, so their true
cross-sectional correlation is 1.0. If the clustering does not place them
together, the pipeline is broken and **the run is void**. It is a unit test
disguised as an experiment, and it is excluded from the score.

### A flaw found in this module's own method

The first version called a family "incremental" whenever its orthogonalised
IC cleared the t-bar. A synthetic control — a family built as a pure noisy
*copy* of an earlier one — still scored |t| = 5.2 after residualisation and was
wrongly labelled incremental.

The cause is errors-in-variables: the earlier family measures its latent factor
*with noise*, so the projection under-removes it and a sliver of genuine signal
survives into the residual. Across hundreds of dates, any sliver is
"significant." The retention fraction caught it correctly at 12%.

So **orthogonalisation is a conservative test of redundancy and an
anti-conservative test of incrementality.** The fix, added to the
pre-registration before any real-data run: a family must clear the t-bar *and*
retain ≥ 50% of its raw IC magnitude. The `rotation(part)` verdict is that case
made explicit instead of rounded up.

## The NVDA case study — and why it is a case study

Single-name analysis is where this idea usually goes wrong. Picking NVDA in
2026 conditions on a realised ~100x: every indicator that resolves to "stay
long / buy the dip" looks brilliant, and you cannot un-bias it because you
cannot un-know the run. That is `SURVIVORSHIP_FINDING.md` at N = 1 — the same
mechanism that made `smallcap_factor`'s t = 3.35 an artifact.

Sample size compounds it. NVDA has ~2,400 daily bars in its relevant regime;
at a 21-day horizon that is ~115 non-overlapping observations, against which
30 indicators × 3 horizons is a guaranteed false positive.

So the order is inverted. The score is built cross-sectionally on ~500 names
and NVDA is then asked **one** question: does it behave like its sector peers?
The output is loading heterogeneity, not alpha. Config forbids any parameter,
weight, threshold, or indicator choice being informed by this name's results.

## Scoring rule

Fixed in advance, and it fits nothing but a sign:

1. cross-sectional **rank**-normalise to [−0.5, +0.5] (rank, not z-score —
   these are heavy-tailed)
2. equal-weight **within** cluster
3. cluster weight = **sign** of its dev IC, and 0 unless it cleared the bar —
   magnitudes are never used
4. sector-neutralise, re-rank

Step 3 is where this idea normally overfits. `signal_combiner` already ran the
experiment on a *better*-conditioned feature set (5 factors, low collinearity)
and found OLS, ridge and XGBoost all lost to the naive equal-weight composite
over the reliable 71-month window. With VIFs in the hundreds here, fitted
weights would be strictly worse. The score estimates exactly *k* parameters for
*k* clusters, and each is one bit.

## The honest prior

Short-horizon reversal and 12-1 momentum are documented effects and will
probably appear. Most of the rest is expected to be a rotation of those two,
and both are expected to struggle against costs: the score rebalances weekly,
and `factor_research` already put the cost breakeven for a *monthly* factor
book above 50 bps. Turnover is reported prominently for that reason.

This is written down in advance so the bar does not move afterwards.

## Run

```bash
python run.py                      # full study
python run.py --rebuild            # refetch OHLCV, rebuild the panel
python run.py --stage redundancy   # stop after the redundancy analysis
```

Stages: `panel → redundancy → ic → orthogonal → score → conditional`.
Results land in `results/`.

Requires `loguru`, plus the repo's standard `pandas / numpy / scipy /
scikit-learn / yfinance / pyarrow`. Verified against pandas 3.0 and 2.x.

## Files

```
config.yaml        THE PRE-REGISTRATION — indicators, cut, orth order, bars
data_ohlcv.py      survivorship-free OHLCV (shared/ returns Close only)
indicators.py      33 indicators in 5 families, vectorised over the whole cube
panel.py           PIT panel + forward targets (entry t+1, never t)
redundancy.py      clustering, PCA, VIF, effective N, cluster stability
ic_study.py        NW t-stats, BH at cluster level, regime states
orthogonalize.py   sequential residualisation, incremental IC
score.py           composite score, cost accounting, NVDA case study
run.py             driver
```

## Verdict (2026-08-19)

Panel: **231,304 stock-weeks, 515 weekly cross-sections, 594 names,
2016-01 → 2026-03**, survivorship-free, PIT membership. Same 594 names as
`signal_combiner`, so the universe is directly comparable.

### 1. How many independent signals? 66 indicators → **25 clusters**

| measure | result |
|---|---|
| clusters at the pre-registered cut (ρ > 0.755) | **25** of 66 (2.6× compression) |
| PCA: components for 80% / 90% / 95% of variance | **12** / 18 / 24 |
| VIF > 10 | 48 of 66 (median 14.8, max 126.3) |
| cluster stability, consecutive 2y blocks | mean ARI **0.91** → stable |
| planted canary (`rev_williams` ≡ `rev_stoch_k` − 100) | **PASS** |

So the redundancy is real but **not as extreme as "everything is two
factors."** Three structural findings the clustering produced that the
pre-registered families got wrong:

- **`c20` vs `c21`:** the five raw volatility measures (rv20, rv60, ATR,
  Parkinson, Garman-Klass) collapse into one cluster exactly as predicted —
  but their *sector-relative* twins form a **separate** cluster. Relative
  versions are a genuine dimension-adder, not a transform. Confirmed
  empirically, not assumed.
- **`c9` merges MACD with RSI**, straddling the trend/reversal boundary. The
  family assignment in `config.yaml` is a hypothesis, and this part of it is
  wrong.
- **`c1` `vol_range_ratio` stands alone**, never joining the volatility
  cluster — it is a shape statistic wearing a volatility costume, as designed.

For most other indicators the raw and `_rel` twins cluster together (ρ ≈
0.84–0.95), so sector-relativisation adds little *except* for volatility.

### 2. Direction: **FAIL** at every horizon

Exactly **1 of 25** clusters clears the bar at 5d, 21d and 63d — and it is the
same one every time: **`c18` = Amihud illiquidity**, a documented liquidity
premium, not a technical indicator. Every classic oscillator and trend cluster
fails.

| horizon | score dev IC (NW t) | score OOS IC (NW t) | bar | dev net Sharpe | OOS net Sharpe |
|---|---|---|---|---|---|
| 5d  | +0.0353 (+5.11) | +0.0060 (+0.40) | **FAIL** | −0.55 | −1.36 |
| 21d | +0.0484 (+4.47) | −0.0060 (−0.29) | **FAIL** | −0.33 | −1.54 |
| 63d | +0.0766 (+4.45) | −0.0349 (−1.61) | **FAIL** | −0.55 | −1.36 |

Dev t-stats of 4.5–5.1 look convincing and mean nothing: the OOS IC is
~zero or sign-flipped at all three horizons, and the portfolio is **negative
gross, before costs**. The strongest dev cluster (`c21`, sector-relative
volatility, t = −4.49 at 5d) flips outright out of sample.

Orthogonalisation at 21d says the same thing structurally — `trend`,
`reversal` and `shape` have no predictive power to orthogonalise, and `volume`
is a `rotation` (raw t −3.78 → orth t −1.42, 21% retained).

### 3. Volatility: **PASS**, decisively

| horizon | score dev IC (NW t) | score OOS IC (NW t) | clusters passing | bar |
|---|---|---|---|---|
| 5d  | — | — | 7 of 25 | — |
| 21d | +0.354 (+30.6) | **+0.308 (+10.4)** | 8 of 25 | **PASS** |
| 63d | +0.379 (+23.1) | **+0.319 (+7.4)** | 10 of 25 | **PASS** |

Individual clusters are stronger still: `c20` (raw vol) at 63d reads dev IC
+0.738 / **OOS +0.763** — it does not degrade out of sample *at all*. This is
what a real effect looks like next to the direction table above, and the
contrast is the point of running both targets through identical machinery.

### 4. The Newey-West correction is not cosmetic

| target, horizon | naive t | NW t | inflation |
|---|---|---|---|
| direction 63d (`c18`) | −10.44 | −3.72 | 2.8× |
| volatility 63d (`c20`) | +184.50 | +60.83 | 3.0× |

Predicted inflation from overlapping windows is √(63/5) ≈ 3.6. Without this
correction, direction `c18` would have been reported at t = −10 and read as
overwhelming. It is t = −3.7.

### 5. NVDA: typical

Score→return rank correlation **+0.0357** vs an Information Technology peer
median of +0.0049 (n = 78), IQR [−0.070, +0.065] — **62nd percentile,
squarely typical.** No evidence NVDA loads differently from its peers. Since
the score never saw NVDA during construction, this comparison is meaningful;
had the score been fitted on NVDA it would have been circular.

### Three honest caveats about this module's own results

1. **`min_retained` mislabels a huge effect.** At 21d on the vol target,
   `volatility` retains 47% of its raw IC and is labelled `rotation(part)` for
   missing the 50% floor by three points — but 47% of an IC of 0.63 is still
   **0.29**, an order of magnitude larger than anything on the direction side.
   The label is mechanical; the number is what matters. The bar is *not* being
   moved after the fact — it is being reported alongside the magnitude.
2. **The retention ratio is unstable when the raw IC ≈ 0.** `volume` on the vol
   target shows "kept 962%" because its raw IC is −0.0068 and its residual is
   −0.0657 (a suppressor effect). Any ratio with a near-zero denominator is
   noise; read the ICs, not the percentage.
3. **Positive dev IC with negative gross Sharpe** on the direction score is not
   a contradiction: IC is measured against the *vol-normalised* target while
   P&L accrues on *raw* returns. A score that ranks well per unit of risk can
   still lose money in an equal-weighted quintile portfolio. Two different
   objectives, reported separately on purpose.

### Bottom line

**Technical indicators carry almost no cross-sectional information about
direction in US large-caps, and a great deal about forward volatility.**

The direction result is the expected one — this is the most-mined dataset in
existence — and it is worth having as a measured negative rather than an
assumed one. The single survivor is a liquidity premium that happens to be
computable from OHLCV, not a chart pattern.

The volatility result is strong enough to be useful, and useful in the place
this repo actually needs it: **position sizing**. A cross-sectional forward-vol
score with OOS IC ≈ 0.31 is an input to `combine_strategies.py` and to
per-sleeve risk scaling, not sleeve #12. That is the follow-up worth doing, and
it should be held to a sizing-improvement bar (does risk-adjusted return of an
*existing* sleeve improve?), not to an alpha bar.

**Not adopted for direction. Volatility branch recommended for follow-up as
sizing infrastructure.**

---

## Addendum (2026-08-19) — the composite is the wrong construction for vol

Benchmarking the vol score against **plain trailing volatility** — the free
thing every desk already does, and the only honest benchmark — exposed a flaw
in the pre-registered scoring rule:

| predictor | OOS IC vs `fwd_vol_21` | incremental over `rv20` (NW t) |
|---|---|---|
| `vol_rv20` (benchmark) | +0.5604 | — |
| `vol_rv60` | +0.6480 | — |
| `vol_parkinson` | +0.6500 | — |
| **`c20`** (rv20+rv60+ATR+Parkinson+GK) | **+0.6705** | **+0.1834 (t +21.5)** |
| `c21` (sector-relative vol) | +0.4833 | +0.0882 (t +7.1) |
| `score_full` (21-cluster composite) | +0.3078 | +0.0949 (t +5.6) |

**Equal-weighting across clusters is right for direction and wrong for
volatility.** Where every cluster is weak and similar (direction), 1/N is
robust. Where one cluster dominates by an order of magnitude (volatility),
1/N dilutes it with 20 weak ones and the composite *loses to plain trailing
vol* by −0.25 IC.

This is not a reason to start fitting weights — it is a reason to apply the
rule per-target rather than globally. `c20` alone genuinely beats the free
benchmark, and the averaging is doing real work: it beats every one of its five
members individually. Which is the classic measurement-error result — Parkinson
(1980) range estimators are more efficient than close-to-close, and averaging
several imperfect estimators beats any one.

### Sizing test (`vol_sizing.py`)

A risk model must be judged on **risk**, not returns. The book is held fixed
across schemes and drawn at random (seed 7) so no alpha confounds the
comparison; only the weights differ. Benchmark is inverse *trailing* vol.

| metric (OOS) | equal | inverse trailing vol | **inverse predicted vol** |
|---|---|---|---|
| vol-targeting error vs 10% | 1.23% | 0.86% | **0.59%** |
| ann. vol, untargeted | 4.71% | 4.22% | **4.11%** |
| effective risk contributors ↑ | 9.97 | 11.40 | **12.47** |

Monotone in the right order on all three metrics, in **both** dev and OOS, and
the predicted scheme is the only one that *improves* from dev to OOS on risk
equalisation (12.10 → 12.47) while equal-weight degrades (11.07 → 9.97).

**Verdict: real, OOS-confirmed, and modest.** +1.07 effective risk contributors
against a theoretical maximum of 40, and 0.27pp of targeting error. Worth using
for position sizing; not worth overselling.

Two design errors caught while building this test, both recorded because the
first version produced a misleading null:

1. **A 100×100 random market-neutral book realises ~2% vol** — idiosyncratic
   risk nets out almost entirely, so per-name vol differences cannot move the
   portfolio and the test cannot discriminate. Position-level risk models are
   only testable where position-level risk matters; the book is now 20×20.
2. **A 3× leverage cap binds on such a book**, so "vol-targeting error" measured
   the *cap*, not the forecast. The cap is now deliberately loose (20×) — which
   is a measurement device, not a deployment proposal.

See also [COMPARTMENT_FINDING.md](../COMPARTMENT_FINDING.md) for the SIR/ODE
and Markov-transition tests, both of which failed against this same score.

---

## Addendum 2 — benchmarked against HAR-RV, the real standard

The vol claim above was benchmarked against **plain trailing vol**, which is
the right test for "better than doing nothing" but is *not* the benchmark the
volatility-forecasting literature uses. That benchmark is **HAR-RV**
(Corsi 2009) — future realised vol regressed on short/medium/long realised vol,
deliberately simple and notoriously hard to beat. We had never tested it, so
`vol_benchmark.py` does.

| model | OOS IC | NW t |
|---|---|---|
| `vol_rv20` (plain trailing vol) | +0.5604 | +34.90 |
| **HAR-RV** (pooled, dev-fitted) | **+0.6452** | +49.21 |
| **`c20`** (5-estimator ensemble) | **+0.6705** | +52.28 |
| `c20` + HAR (equal-weight rank blend) | +0.6660 | +52.32 |

Incremental content, both directions:

| | IC | NW t |
|---|---|---|
| `c20` beyond HAR | **+0.0790** | +18.14 |
| HAR beyond `c20` | +0.0148 | +3.06 |

**`c20` survives its strongest benchmark** — it adds ~5× more to HAR than HAR
adds to it. Three honest qualifications:

1. **The margin is much smaller than previously quoted.** Against the *proper*
   benchmark the edge is **+0.025 IC**, not the +0.11 measured against plain
   trailing vol. HAR-RV captures most of what `c20` captures. The earlier
   framing overstated the contribution by comparing against a weak benchmark.
2. **This test is biased in our favour.** Corsi's HAR uses *intraday* realised
   variance; with daily closes the 1-day component is a squared daily return
   and far too noisy, so we shifted the horizons to 5/22/66. A true intraday
   HAR-RV would very likely score higher. The honest read is "comparable to,
   and probably slightly better than, the standard model" — not "beats it."
3. **HAR still adds something** (t = +3.06), so the two are not the same
   object. But the blend does **not** help.

**The blend result is the interesting one.** An equal-weight rank blend scores
+0.6660, *below* `c20` alone. That is the third time in this sleeve that 1/N
has hurt when one component dominates — the others being the 21-cluster
composite (+0.31, worse than trailing vol) and the sector-relative twins. The
rule that keeps emerging:

> **Equal weighting is right when components are comparable in strength, and
> wrong when one dominates.** It is a variance-reduction device, not a law.

`vol_sizing.py` therefore continues to size on `c20` alone. No change to the
integration below, but the *claim* is downgraded from "beats the benchmark by a
wide margin" to "matches or slightly beats the literature standard."

## Integration into `factor_model` (2026-08-19)

`construction.vol_scaled_weights` re-sizes the existing long-short book by
inverse predicted vol. **Selection is untouched** — same names, same signs,
each side renormalised to its original gross — so any difference is
attributable to sizing alone. The two books correlate **0.9504**, which
confirms the isolation worked. Enable with `portfolio.vol_sizing: true`
(`factor_model/config_volsizing.yaml`).

### Standalone factor sleeve

| sizing | period | Sharpe | ann vol | total | maxDD |
|---|---|---|---|---|---|
| baseline (equal-weight) | dev | **0.66** | 6.7% | +46.0% | −8.6% |
| vol-sized (c20) | dev | 0.59 | **5.4%** | +31.2% | −8.6% |
| baseline (equal-weight) | **OOS** | 0.05 | 9.2% | +0.2% | −7.5% |
| vol-sized (c20) | **OOS** | **0.55** | **8.4%** | +6.6% | **−3.9%** |

### Two-sleeve book (factor + PEAD, expanding risk parity)

| factor sizing | dev Sharpe | OOS Sharpe | OOS maxDD | full-sample |
|---|---|---|---|---|
| baseline | 0.83 | **−0.23** | −5.6% | 0.66 |
| vol-sized | 0.77 | **+0.29** | **−3.2%** | 0.69 |

### Verdict against the pre-registered bar

The bar was *OOS Sharpe improves by ≥ 0.15 with no drawdown increase*.
**PASS** — OOS Sharpe +0.50 standalone (+0.52 combined) and maxDD roughly
halved. But three things stop this being a strong claim:

1. **Dev Sharpe got slightly worse** (0.66 → 0.59 standalone; 0.83 → 0.77
   combined). A genuinely robust sizing improvement should not cost anything
   in the longer, more reliable window.
2. **Full-sample Sharpe is essentially flat**: +0.03 standalone, +0.03
   combined. Nearly all of the gain sits in one 18-month window.
3. **18 months → SE on the annualised Sharpe ≈ ±0.82** (the repo standard from
   `OOS_FINDING.md`). A +0.50 improvement is **0.61 SE from zero** — it clears
   the pre-registered bar but is not statistically decisive.

**What *is* robust is the risk reduction, not the Sharpe.** Annualised vol
falls in *both* periods (dev 6.7% → 5.4%, OOS 9.2% → 8.4%) and drawdown falls
or holds everywhere. That is a risk model doing exactly what a risk model
should, mechanically rather than by luck. Whether it converts into Sharpe is a
separate question this sample cannot settle.

**Status: marginal — keep and track, do not yet size on the Sharpe claim.**
The same standing `factor_vq` itself has.
