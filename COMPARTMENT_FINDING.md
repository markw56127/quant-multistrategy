# Compartmental / Markov models of stock state — tested and not adopted

**Date:** 2026-08-19
**Companion to:** [technical_research/README.md](technical_research/README.md),
[LOOKAHEAD_FINDING.md](LOOKAHEAD_FINDING.md)

## The proposal

Model a stock's state with SIR-style compartments — heavy buy / buy / hold /
sell / heavy sell — with populations flowing between them under transition
equations, weighted by the indicators `technical_research` found to matter.
Then extend to a PDE, or an SDE/SPDE with an extra dimension, solved with a
plain finite-difference scheme.

The idea has a real literature behind it: Kirman (1993) on ants and
recruitment, Lux & Marchesi (1999, *Nature*) on optimist/pessimist/fundamentalist
switching, Brock & Hommes (1998) on adaptive belief systems. This is not a
fringe analogy.

**Verdict: not adopted.** Two structural objections killed the sentiment
version before any fitting, and two pre-registered empirical tests killed the
salvageable reformulation. Details below, because the *reasons* are reusable.

## Why the sentiment version fails before you fit anything

**1. The compartments are latent, so the model is not identifiable.** In SIR
you can count S, I and R — they are observable and conserved. For a stock you
observe price and volume, which are aggregate *outputs*, not compartment
counts. Even restricting to adjacent transitions (HB↔B↔H↔S↔HS) that is 8 rates
fitted to ~2 observed series; many parameter sets reproduce the same price
path. This is why "computational cost doesn't matter yet" does not rescue it:
a finer finite-difference grid cannot recover parameters the data cannot
distinguish. Non-identifiability is not a numerical problem.

**2. Every trade has a buyer and a seller.** Volume is identically balanced
between the two sides, so a buyers-versus-sellers compartment model carries an
accounting identity that makes the naive version vacuous.

**3. If states are defined by our score, the populations are constant.** The
score is a cross-sectional *rank*. Quintiles hold exactly 20% of names on every
date, forever, so dN/dt ≡ 0. The population dynamics being modelled are
identically zero. Absolute thresholds, not ranks, are required.

## The reformulation that is well posed

Object 3 is fixable, and objections 1–2 dissolve, if the compartments are
**volatility states rather than sentiment states**:

- they are directly observable from OHLCV — no latent variable, hence no
  leakage surface (the failure mode that retired `pinn_rl`);
- the populations genuinely move under fixed thresholds;
- volatility contagion is authentically epidemic-like, so the analogy is
  mechanistic rather than decorative;
- it is the regime where this repo *has* measured real signal
  (`technical_research`: forward-vol score, OOS IC **+0.31**).

Setup: 5 states from log realised vol (rv20), thresholds fixed at DEV-period
quantiles so no OOS information enters the state definition. 594 names,
515 weekly cross-sections, 2016-01 → 2026-03, survivorship-free PIT universe.

### The populations do move

| state | mean | min | max | sd |
|---|---|---|---|---|
| very_low | 19.2% | 0.0% | 67.8% | 16.5% |
| low | 20.0% | 0.0% | 37.7% | 8.6% |
| mid | 20.1% | 0.0% | 35.4% | 6.5% |
| high | 20.1% | 0.0% | 51.6% | 8.9% |
| very_high | 20.6% | 1.7% | **100.0%** | 18.4% |

`very_high` runs from 1.7% of the universe to **100%** (2020-03-13, the COVID
crash). Rank-quintiles would have given a flat 20/20/20/20/20.

### The weekly transition matrix (dev)

| from \ to | very_low | low | mid | high | very_high |
|---|---|---|---|---|---|
| very_low | **0.769** | 0.177 | 0.036 | 0.012 | 0.005 |
| low | 0.184 | **0.574** | 0.192 | 0.039 | 0.011 |
| mid | 0.033 | 0.200 | **0.559** | 0.184 | 0.024 |
| high | 0.011 | 0.038 | 0.186 | **0.624** | 0.140 |
| very_high | 0.005 | 0.011 | 0.026 | 0.139 | **0.819** |

Strong diagonal — volatility clustering, the stylized fact this literature
reproduces best.

### The continuum limit *is* justified

Mean probability of an adjacent-state move is **0.281**; of a 2+-state jump,
**0.050** — a ratio of **5.6×**. A near-tridiagonal generator is precisely the
condition under which a Markov chain converges to a Fokker-Planck PDE (drift +
diffusion). So the instinct that a finite-difference scheme is the right tool
was correct; large jumps would have forced a non-local jump-diffusion instead.

This is the one part of the original proposal the data supports.

## Test 1 — mass action (contagion): REJECTED

The whole value of SIR over a linear system is the nonlinear βSI coupling.
Made falsifiable: does the rate of transition *into* high-vol states rise with
the fraction of the population already there?

`rate_up(t) = a + b · frac_high(t)`

| | b | t (Newey-West, 5 lags) | R² |
|---|---|---|---|
| dev (435 weeks) | +0.123 | +2.85 | **0.023** |
| OOS (57 weeks) | **−0.010** | −0.14 | — |

Rank correlation: dev **+0.118**, OOS **−0.007**.

The dev coefficient does not even clear `technical_research`'s own |t| ≥ 3 bar,
explains 2.3% of variance, and **flips sign out of sample**. There is no
contagion term.

**This single result is decisive.** Without mass action the compartmental model
reduces to `dN/dt = Q·N` with constant Q — a linear constant-coefficient ODE
whose solution is `expm(Qt)·N₀` in closed form. There is nothing to integrate
numerically: no finite-difference scheme, no PDE, no SDE. The elaborate
machinery would be solving analytically what is already solved.

## Test 2 — covariate-driven transitions (TVTP Markov): NO GAIN

The natural follow-up: rather than a constant Q, let the transition rates
depend on the indicators we found to matter — `Q_i(t) = f(features of i at t)`.
This is a legitimate, *identifiable* model class (Filardo 1994; Diebold, Lee &
Weinbach — time-varying transition probabilities; equivalently a multi-state
model with covariates). Everything is observed, so it is plain maximum
likelihood.

Three nested multinomial models for `P(state_{t+1} | ·)`, fit on dev
(200,683 transitions), scored on true OOS (30,021):

| model | OOS log-loss | OOS accuracy |
|---|---|---|
| unconditional base rates | 1.6098 | — |
| **A** `state_t` only (constant-Q chain) | 0.9745 | 65.4% |
| **B** `state_t` + vol score (covariate-driven Q) | **0.9735** | 65.4% |
| **C** B + `state × score` interactions | 0.9736 | 65.4% |

- **B − A = 0.0011 log-loss.** Driving the transition rates with our weighted
  parameters buys a rounding error against the 0.635 that knowing the state
  alone buys.
- **C is worse than B.** The state × feature interaction is the *only* thing
  that would justify the Markov wrapper over a plain regression, and it does
  not survive out of sample.

A caveat that cuts against this test: `next_state` is trailing 20-day vol
measured 5 days later, so its window overlaps the current state's by ~75%,
making model A's 65.4% partly mechanical.

Per-state OOS ICs do vary (very_low +0.031, low +0.091, mid +0.132, high
+0.135, very_high +0.115), but the very_low bin simply has a compressed vol
range with less to predict — and model C shows the variation does not convert
into better OOS prediction.

### Correction: Test 2 was under-specified

**The round-1 result above overstates the case, and the correction matters.**

Two specification errors: `score_full` is the *diluted* composite (OOS IC
+0.31, loses to plain trailing vol), and it overlaps heavily with the state
itself — the state is binned `rv20`, and `score_full` is dominated by `c20`,
which contains `rv20`. The model was handicapped twice, so its null was partly
an artifact of feature choice rather than a property of the data.

Re-run with features chosen to be *orthogonal* to the state — the `trend` and
`volume` families, which orthogonalisation showed carry information about
forward vol beyond vol itself:

| specification | linear | GBM |
|---|---|---|
| **A** state only (constant-Q chain) | 0.9750 | 0.9751 |
| **B** state + vol clusters (collinear with state) | 0.9633 | 0.9630 |
| **D** state + trend + volume (orthogonal) | 0.9638 | **0.9581** |
| **E** state + everything | 0.9558 | **0.9505** |

Properly specified, the features buy **+0.0245** log-loss rather than +0.0011 —
**22× the round-1 figure.** The ceiling was therefore *not* purely
informational; a large part of round 1's null was a specification error.

Two things keep this from overturning the verdict:

1. **Scale.** +0.0245 is ~4% of the 0.635 that knowing the state alone buys
   (base rates 1.6098 → 0.9750). Real, but small.
2. **The comparison is against the wrong baseline.** "Does D beat A" is not the
   decision. The decision is whether a *discretised* transition model beats the
   *continuous* forecast already in hand — and binning still throws away
   information against a forecast running at OOS IC +0.67. It does not.

So the model class is viable and better than round 1 suggested; it is still the
wrong tool for this target. Recorded because the first version of this document
made the null sound more decisive than the evidence supported.

### Flexibility: a sharper rule than "simple models win"

GBM beats linear in exactly the specifications that contain real signal
(D: 0.9581 vs 0.9638; E: 0.9505 vs 0.9558) and is indistinguishable where there
is none (A: 0.9751 vs 0.9750). Set against `signal_combiner`, where XGBoost
*lost* to a regularised linear model on **direction**, the pattern is:

> **Flexibility helps where there is signal and hurts where there isn't.**

That reconciles the two results and is a more useful rule than "the simplest
model wins." It also answers the SVM question without needing to run one:
gradient boosting strictly dominates SVMs on tabular data at n = 200k, this
problem is nowhere near high-dimensional (66 features → 25 clusters → 12 PCs
against 231k rows, n/d ≈ 3,500 — SVMs earn their keep when d > n), and on
direction there is no margin to maximise because the classes overlap almost
completely at IC ≈ 0.02–0.05.

## Why discretising costs you

Binning a continuous target into 5 states throws information away for free. A
covariate-driven transition model is therefore *strictly worse* than regressing
on the continuous target — unless the feature effect is genuinely
state-dependent, which Test 2 rejects. The continuous formulation already in
`technical_research/score.py` dominates.

## What this rules out, and what it doesn't

**Ruled out:** SIR/compartmental sentiment dynamics; the ODE→PDE→SDE
escalation built on them; covariate-driven Markov transitions as an
improvement over the existing continuous score.

**Not ruled out:** the Fokker-Planck description itself. The near-tridiagonal
generator means drift μ(x) and diffusion σ²(x) in log-vol space are estimable
directly (Kramers-Moyal), and would describe how the cross-sectional
*dispersion* of volatility evolves. That is a legitimate descriptive object
with a narrow portfolio-construction use — but it is a description, not an
edge, and it ranks well below using the vol score for position sizing.

## The pattern this repo keeps finding

This is the third time added model complexity has failed here on data that a
simpler model already handles:

1. `pinn_rl` — Fokker-Planck latent density + SAC: retired (lookahead; no edge after fixes).
2. `signal_combiner` — XGBoost vs a regularized linear combiner: linear wins; the naive equal-weight composite is hard to beat.
3. **this** — compartmental/Markov dynamics over a continuous score: no gain.

The consistent lesson is not that these methods are bad. It is that at equity
signal-to-noise, **the binding constraint is information, not functional
form** — and machinery that re-parameterizes a signal cannot create one. The
useful direction is the opposite: take the one thing that measured well
(forward volatility, OOS IC +0.31) and spend it where a modest edge compounds,
which is position sizing.

## Reproduce

```
technical_research/  scaffolding, panel, score (see its README)
# the two tests in this document:
#   mass action        -> rate_up ~ frac_high, Newey-West, dev vs OOS
#   TVTP Markov        -> nested multinomial A/B/C, OOS log-loss
```
