# index_events — the S&P 500 addition / deletion effect

Does index-fund buying pressure around S&P 500 membership changes move prices
in a tradeable way?

**Verdict: no. Null, as pre-registered.** The primary hypothesis missed its
t-stat bar (dev CAR −1.07%, t = −1.64 against a bar of 3.0), and the
calendar-time portfolio agrees (t = −1.18). This confirms Greenwood & Sammon
(2022): the index effect has been arbitraged away.

> **The result worth reading this page for is not the null.** The first run of
> this sleeve produced a −3.21% CAR at t = −4.34 that **passed all four
> pre-registered bars**, and it was entirely an artifact of the
> expected-return model. How that was caught is documented below, because it
> generalises well beyond this sleeve.

## Why this sleeve exists

Every signal in `technical_research` was a statistical pattern with no
identifiable counterparty, and essentially none survived. Index changes are
structurally different: funds tracking the S&P 500 are **obliged** to buy
additions and sell deletions near the effective date, regardless of price. That
is a large, pre-announced, price-insensitive counterparty — the one property
the technical indicators entirely lacked.

If a forced counterparty is *not* enough to produce an edge, that is worth
knowing precisely because the mechanism is so clean.

## The honest prior, recorded before the run

| study | finding |
|---|---|
| Shleifer (1986) | additions +~3%, permanent — demand curves slope down |
| Harris & Gurel (1986) | temporary pressure, fully reverses |
| Beneish & Whaley (1996) | "the S&P game" — the announcement effect |
| Chen, Noronha & Singal (2004) | asymmetry: adds permanent, deletes temporary |
| Patel & Welch (2017) | much weaker post-2000 |
| **Greenwood & Sammon (2022)** | **~7% in the 1990s → ~0 by 2020** |

Our sample is 2015–2026, entirely inside the period Greenwood & Sammon report
the effect is dead. `config.yaml` records this prediction so that a null reads
as a confirmation, and so that any *positive* result faces the scepticism it
deserves. That scepticism turned out to be the whole ballgame.

## Data

Events are extracted by diffing consecutive point-in-time membership snapshots
in `shared/universe_pit.py` — the same survivorship-free source every other
sleeve uses.

- **274 additions, 270 deletions** (2015-01 → 2026-06), 240/34 dev/OOS
- 230 distinct event dates; 8 events dropped for overlapping windows
- **Effective dates verified against known changes** — TSLA 2020-12-21,
  MRNA 2021-07-21, PLTR 2024-09-23, COIN 2025-05-19, UBER 2023-12-18 all match
  to the day

## The false positive, and how it was caught

The first run reported, for additions over `[+1,+20]`:

```
dev CAR -3.21%   t(clustered) -4.34   n=183   OOS CAR -3.83%  (sign match)
    t-stat        PASS
    sample size   PASS
    economic size PASS
    OOS sign      PASS      ->  PASS
```

Four for four, with an out-of-sample sign match. Three things did not fit:

1. The effect was **larger than the literature ever found**, even in the 1990s
   heyday — and pointed the wrong way.
2. Only **79 of 270 deletions** had usable price history.
3. The run-up window was **+0.10%, essentially flat** — but the classic story
   requires run-up *then* reversal. A large reversal with no run-up implies
   `t=0` is sitting *after* the run-up already happened.

Point 3 was the thread. Extending the pre-event window far past the
pre-registered one showed the selection plainly:

| window | additions | deletions |
|---|---|---|
| [-120,-61] | **+7.95%** | −10.81% |
| [-60,-21] | **+8.30%** | −10.54% |
| [-20,-6] | +2.28% | −0.90% |
| [-5,-1] | +0.69% | −1.04% |
| [0] | +0.26% | +0.34% |
| **[+1,+20]** | **−0.43%** | −0.32% |

Market-**adjusted** returns gave −0.43% over `[+1,+20]`. The market **model**
gave −3.21%. Same data, same events — the gap was my own expected-return model.

**The cause.** `_beta` fitted `alpha` and `beta` over `[-250,-30]`, and
abnormal return was `r_i − (α̂ + β̂·r_m)`. But names are added to the index
*because they ran up*, so the estimation window is contaminated by the very
selection that causes the event. Mean fitted α for additions is
**+0.1255%/day = +2.51% over 20 days**. Subtracting it from every post-event
day manufactures a negative abnormal return of exactly that size:

| expected-return model | CAR [+1,+20] | t |
|---|---|---|
| market model **with** fitted α | **−2.93%** | −4.05 |
| beta-adjusted, α forced to 0 | −0.42% | −0.62 |
| market-adjusted (β=1) | −0.15% | −0.22 |

`corr(fitted α, CAR) = −0.348` — mechanically linked, not economically.

**The generalisable rule:** *never include a fitted alpha when the estimation
window overlaps the selection mechanism.* Beta is safe — it is a second-moment
quantity and is not what the selection sorts on. This is a close cousin of the
survivorship and lookahead errors already documented in this repo: the model
was quietly told the answer.

**Disclosure.** Setting `include_alpha: false` is a methodology change made
*after* seeing a result, which normally invalidates a pre-registration. It is
recorded in `config.yaml` rather than quietly applied, and two things separate
it from bar-shopping: it corrects a documented statistical error rather than
adjusting a bar, and **it makes the result weaker, turning a PASS into a null.**
Nobody tunes their way toward a null. The bars themselves are unchanged.

## Corrected results

**Secondary — cross-sectional CAR** (SEs clustered by event date):

| kind | window | n | dev CAR | t(clust) | OOS CAR | sign |
|---|---|---|---|---|---|---|
| addition | run_up | 182 | +1.18% | +2.12 | +6.22% | same |
| addition | event_day | 182 | +0.28% | +1.06 | +0.85% | same |
| addition | **reversal_20** | 183 | **−1.07%** | **−1.64** | −1.78% | same |
| addition | reversal_60 | 183 | −0.95% | −0.86 | +4.16% | FLIP |
| deletion | reversal_20 | 75 | +0.95% | +0.47 | −6.78% | FLIP |

**Primary — calendar-time portfolio** (holds each name 20d post-event, so
concurrent events collapse into one daily observation and clustering cannot
inflate the test):

| kind | period | days | mean AR/day | t |
|---|---|---|---|---|
| addition | dev | 1654 | −0.0537% | **−1.18** |
| addition | OOS | 55 | −0.1032% | −0.37 |
| deletion | dev | 829 | +0.1081% | +0.86 |

Nothing clears |t| ≥ 3.0. The residual −1.07% at `reversal_20` is the right
sign for a reversal story and is economically meaningful if real, but at
t = −1.64 it is indistinguishable from noise on 183 events.

## Caveats

- **Deletion survivorship is severe.** Only 79 of 270 deletions have usable
  post-event prices: names removed for bankruptcy or acquisition stop trading,
  so the sample retains precisely the wrong tail. Deletion results are
  optimistic by construction and are reported as secondary only.
- **No announcement dates.** This dataset carries effective dates only, so the
  classic announce-to-effective trade is untestable here. Testing it properly
  needs an announcement-date source.
- **Small OOS.** ~20 additions/year means 34 OOS events. An OOS *sign* check is
  meaningful; an OOS *t-stat* is not.
- **`cum AR` in the run output** sums mean daily abnormal returns across the
  whole span (during which ~2.2 names are active on average). It is a
  diagnostic, not a tradeable return.

## Run

```bash
python run.py                 # full study
python run.py --stage events  # build and summarise the event set only
```

```
config.yaml       THE PRE-REGISTRATION (incl. the amendment disclosure)
events.py         addition/deletion extraction from PIT membership diffs
event_study.py    abnormal returns, CARs, calendar-time portfolio
run.py            driver
```

## What this sleeve establishes

A **clean, identifiable, forced counterparty is not sufficient for an edge.**
Index funds still must buy additions; the trade is simply too well known, and
arbitrageurs and smarter index execution have competed the premium away —
exactly as Greenwood & Sammon predicted. That is a more useful negative than
another indicator failing, because the mechanism here was never in doubt.

And the methodological lesson is the more valuable half: **a result that passes
every pre-registered bar can still be an artifact of the expected-return
model.** The bars protect against p-hacking and multiple testing. They do not
protect against a mis-specified benchmark, and only a mechanism you can tell a
story about — "why is there a reversal with no run-up?" — will surface that.
