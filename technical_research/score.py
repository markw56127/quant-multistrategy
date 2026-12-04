"""
The composite score — and the NVDA case study.

Construction (fixed in config.yaml before any result was seen)
--------------------------------------------------------------
1. Every indicator is cross-sectionally RANK-normalised to [-0.5, +0.5].
   Rank, not z-score: technical indicators are heavy-tailed and a z-score lets
   one blown-up name set the scale for the whole cross-section.
2. Members of a cluster are averaged 1/N.
3. Each cluster gets a weight of +1, -1, or 0 — the SIGN of its development-
   period IC, and 0 unless it cleared the pre-registered t-bar. Magnitudes are
   never used.
4. The result is sector-neutralised and re-ranked.

Step 3 is where almost every version of this idea overfits, so it is worth
being explicit about why it fits nothing but a sign. `signal_combiner` already
ran this experiment on a BETTER-conditioned feature set (5 factors, low
collinearity) and found that OLS, ridge and XGBoost all lost to the naive
equal-weight composite over the reliable 71-month window — learned weights go
stale because factor premia are non-stationary. With VIFs in the hundreds here,
fitted weights would be strictly worse. The score therefore estimates exactly
k parameters, where k is the number of clusters, and each is a single bit.

Evaluation
----------
IC (dev and OOS) plus a long-short quintile portfolio NET of 10 bps per unit
turnover — the repo standard. Turnover is reported prominently because it is
the most likely cause of death: technical indicators refresh weekly, and
`factor_research` already put the cost breakeven for a monthly factor book at
>50 bps. A weekly signal has to clear a far higher bar than its gross IC
suggests.

The NVDA case study
-------------------
NVDA is never used to choose anything. The score is built cross-sectionally on
~500 names, and NVDA is then asked one question: *does it behave like its
sector peers?* Fitting on NVDA and generalising afterwards would condition on a
realised ~100x — the same selection mechanism that made `smallcap_factor`'s
t = 3.35 an artifact. The output here is loading heterogeneity, not alpha.
"""

from pathlib import Path
from typing import Dict, List, Optional

import _console  # noqa: F401  -- forces UTF-8 stdout; see module docstring

import numpy as np
import pandas as pd
from loguru import logger

HERE = Path(__file__).resolve().parent


def build_score(
    panel: pd.DataFrame,
    clusters: pd.Series,
    cluster_ic: pd.DataFrame,
    cfg: dict,
) -> pd.Series:
    """
    Assemble the composite score. Returns a Series aligned to `panel`.

    `cluster_ic` is the cluster-level IC table from ic_study (indexed 'c1',
    'c2', ...), whose DEV t-stats decide each cluster's sign and inclusion.
    """
    s = cfg["score"]
    min_t = s["min_cluster_ic_t"]
    excluded = set(cfg.get("exclude_from_score", []))

    contributions, used = [], []
    for cid, members in clusters.groupby(clusters):
        key = f"c{cid}"
        if key not in cluster_ic.index:
            continue
        row = cluster_ic.loc[key]
        if not np.isfinite(row["dev_t"]) or abs(row["dev_t"]) < min_t:
            continue

        names = [n for n in members.index
                 if n in panel.columns and n not in excluded]
        if not names:
            continue

        ranked = pd.concat(
            [panel.groupby("date")[n].rank(pct=True) - 0.5 for n in names],
            axis=1,
        ).mean(axis=1)

        sign = float(np.sign(row["dev_t"]))
        contributions.append(ranked * sign)
        used.append({"cluster": key, "n_members": len(names), "sign": sign,
                     "dev_t": row["dev_t"], "dev_ic": row["dev_ic"]})

    if not contributions:
        logger.warning(f"No cluster cleared |dev t| >= {min_t} — score is empty. "
                       "This is a legitimate outcome, not a bug.")
        return pd.Series(np.nan, index=panel.index)

    logger.info(f"Score built from {len(used)} clusters (of {clusters.nunique()}):")
    for u in used:
        logger.info(f"  {u['cluster']}: {u['n_members']} members, "
                    f"sign {u['sign']:+.0f}, dev t {u['dev_t']:+.2f}")

    raw = pd.concat(contributions, axis=1).mean(axis=1)

    if s["sector_neutral"]:
        tmp = pd.DataFrame({"date": panel["date"].values,
                            "sector": panel["sector"].values, "raw": raw.values})
        med = tmp.groupby(["date", "sector"])["raw"].transform("median")
        raw = pd.Series(tmp["raw"].values - med.values, index=panel.index)

    # Final re-rank so the score reads on a common scale in every cross-section
    tmp = pd.DataFrame({"date": panel["date"].values, "v": raw.values})
    return tmp.groupby("date")["v"].rank(pct=True) - 0.5


def evaluate_score(
    panel: pd.DataFrame, score: pd.Series, target_ret: str, cfg: dict,
    quantile: float = 0.2, cost_bps: float = 10.0,
) -> Dict:
    """
    Long-short quantile portfolio on the score, gross and net of costs.

    Rebalances every panel date (weekly). Turnover is the mean absolute weight
    change between consecutive rebalances, charged at `cost_bps` per unit —
    the same convention as factor_model.

    `target_ret` MUST be the return over one REBALANCE INTERVAL, not over the
    signal's forecast horizon. A score built to forecast 63 days is still only
    held for 5 days if you rebalance weekly, so it earns the 5-day return.
    Paying it the 63-day return would (a) overstate the P&L ~12x and (b) make
    consecutive periods overlap by 92%, which inflates the Sharpe by roughly
    sqrt(12) on top. `report()` enforces this; the assert catches direct calls.
    """
    h_ret = int(target_ret.rsplit("_", 1)[1])
    assert h_ret == cfg["panel"]["sample_every"], (
        f"evaluate_score got {target_ret} but rebalances every "
        f"{cfg['panel']['sample_every']} days; periods would overlap")
    df = pd.DataFrame({
        "date": panel["date"].values,
        "ticker": panel["ticker"].values,
        "score": score.values,
        "ret": panel[target_ret].values,
    }).dropna(subset=["score", "ret"])

    prev_w: Optional[pd.Series] = None
    rows = []
    for d, g in df.groupby("date"):
        if len(g) < 50:
            continue
        lo, hi = g["score"].quantile(quantile), g["score"].quantile(1 - quantile)
        w = pd.Series(0.0, index=g["ticker"])
        longs, shorts = g["score"] >= hi, g["score"] <= lo
        if longs.sum() == 0 or shorts.sum() == 0:
            continue
        w[g.loc[longs, "ticker"]] = 0.5 / longs.sum()
        w[g.loc[shorts, "ticker"]] = -0.5 / shorts.sum()

        gross = float((w.reindex(g["ticker"]).values * g["ret"].values).sum())

        if prev_w is None:
            turn = float(w.abs().sum())
        else:
            aligned = w.reindex(w.index.union(prev_w.index)).fillna(0.0)
            prev_a = prev_w.reindex(aligned.index).fillna(0.0)
            turn = float((aligned - prev_a).abs().sum())
        prev_w = w

        rows.append({"date": d, "gross": gross, "turnover": turn,
                     "net": gross - turn * cost_bps / 10_000.0})

    per = pd.DataFrame(rows).set_index("date")
    if per.empty:
        return {"per_period": per}

    oos = cfg["oos_start"]
    # Periods are one rebalance interval long and non-overlapping (enforced
    # by the assert above), so this annualisation is the honest one.
    per_year = 252 / cfg["panel"]["sample_every"]

    def stats(x: pd.DataFrame) -> Dict:
        if len(x) < 5:
            return {"n": len(x)}
        return {
            "n": len(x),
            "gross_sharpe": x["gross"].mean() / x["gross"].std() * np.sqrt(per_year),
            "net_sharpe": x["net"].mean() / x["net"].std() * np.sqrt(per_year),
            "net_total": (1 + x["net"]).prod() - 1,
            "turnover": x["turnover"].mean(),
        }

    return {
        "per_period": per,
        "dev": stats(per[per.index < oos]),
        "oos": stats(per[per.index >= oos]),
        "all": stats(per),
    }


def case_study(
    panel: pd.DataFrame, score: pd.Series, target: str, cfg: dict,
) -> pd.DataFrame:
    """
    The NVDA question: does the cross-sectionally-fitted score behave
    differently on this one name than on its sector peers?

    For each name we compute the TIME-SERIES correlation between its own score
    and its own subsequent return, then place NVDA in the distribution of its
    sector. A name in the tail has genuinely different loading; a name near the
    median does not. Either answer is informative and neither is alpha.
    """
    cs = cfg["case_study"]
    tk, peer = cs["ticker"], cs["peer_group"]

    df = pd.DataFrame({
        "date": panel["date"].values, "ticker": panel["ticker"].values,
        "sector": panel["sector"].values, "score": score.values,
        "y": panel[target].values,
    }).dropna(subset=["score", "y"])

    peers = df[df["sector"] == peer]
    if peers.empty or tk not in set(df["ticker"]):
        logger.warning(f"Case study: {tk} or peer group '{peer}' absent from panel")
        return pd.DataFrame()

    rows = []
    for t, g in peers.groupby("ticker"):
        if len(g) < 100:
            continue
        rows.append({"ticker": t, "n": len(g),
                     "corr": g["score"].corr(g["y"], method="spearman")})
    dist = pd.DataFrame(rows).dropna()
    if dist.empty:
        return dist

    print(f"\n{'=' * 78}")
    print(f"CASE STUDY — {tk} vs {peer} peers   (target={target})")
    print(f"{'=' * 78}")

    if tk in set(dist["ticker"]):
        v = float(dist.loc[dist["ticker"] == tk, "corr"].iloc[0])
        pct = float((dist["corr"] < v).mean())
        print(f"\n  {tk} score->return rank corr : {v:+.4f}")
        print(f"  peer median                : {dist['corr'].median():+.4f}  "
              f"(n={len(dist)} names)")
        print(f"  peer IQR                   : "
              f"[{dist['corr'].quantile(0.25):+.4f}, "
              f"{dist['corr'].quantile(0.75):+.4f}]")
        print(f"  {tk} percentile            : {pct:.0%}")
        verdict = ("TYPICAL — no evidence this name loads differently"
                   if 0.10 <= pct <= 0.90 else
                   "TAIL — this name loads differently from its peers")
        print(f"\n  -> {verdict}")
        print(f"  Note: this is loading heterogeneity, NOT a tradeable claim "
              f"about {tk}.\n  The score never saw this name during construction, "
              f"which is the only\n  reason the comparison means anything.")
    else:
        print(f"\n  {tk} has too little panel history for the comparison.")

    out = HERE / "results"
    out.mkdir(exist_ok=True)
    dist.to_csv(out / f"case_study_{tk}.csv", index=False)
    return dist


def report(
    panel: pd.DataFrame, clusters: pd.Series, ic_results: Dict[str, pd.DataFrame],
    cfg: dict,
) -> Dict:
    """Build and evaluate the score for each target/horizon combination."""
    horizons = cfg["targets"]["horizons"]
    out: Dict = {}

    for kind, base in [("direction", "fwd_ret_vn"), ("volatility", "fwd_vol")]:
        bar = cfg["bars"][f"score_useful_{kind}"]
        for h in horizons:
            key = f"{base}_{h}_clusters"
            if key not in ic_results:
                continue
            target = f"{base}_{h}"

            print(f"\n{'=' * 78}")
            print(f"SCORE — {kind}, {h}d horizon")
            print(f"{'=' * 78}")

            score = build_score(panel, clusters, ic_results[key], cfg)
            if score.isna().all():
                print(f"  No cluster cleared the bar — no score for this target.")
                continue

            from ic_study import ic_series, newey_west_t  # noqa: PLC0415
            sp = pd.DataFrame({"date": panel["date"].values, "score": score.values,
                               target: panel[target].values})
            ics = ic_series(sp, "score", target)
            nw = int(np.ceil(h / cfg["panel"]["sample_every"]))
            oos = cfg["oos_start"]
            dev_ic, oos_ic = ics[ics.index < oos], ics[ics.index >= oos]

            dt = newey_west_t(dev_ic, nw)
            passes = (
                abs(dt) >= bar["dev_ic_t_min"]
                and np.sign(dev_ic.mean()) == np.sign(oos_ic.mean())
                and abs(oos_ic.mean()) >= bar["oos_mean_ic_min"]
            )
            print(f"\n  dev  mean IC {dev_ic.mean():+.4f}  NW t {dt:+.2f}  "
                  f"(n={len(dev_ic)})")
            print(f"  OOS  mean IC {oos_ic.mean():+.4f}  NW t "
                  f"{newey_west_t(oos_ic, nw):+.2f}  (n={len(oos_ic)})")
            print(f"  bar: |dev t|>={bar['dev_ic_t_min']}, sign match, "
                  f"|OOS IC|>={bar['oos_mean_ic_min']}  →  "
                  f"{'PASS' if passes else 'FAIL'}")

            res = {"ic_dev": dev_ic.mean(), "ic_oos": oos_ic.mean(),
                   "dev_t": dt, "passes": passes}

            if kind == "direction":
                # Held for ONE rebalance interval, not for the forecast
                # horizon -- see evaluate_score. Non-overlapping periods.
                rebal_ret = f"fwd_ret_{cfg['panel']['sample_every']}"
                ev = evaluate_score(panel, score, rebal_ret, cfg)
                if ev.get("dev"):
                    print(f"\n  -- L/S quintile portfolio (weekly rebal, "
                          f"10bps/unit turnover) ──")
                    for seg in ["dev", "oos"]:
                        s = ev.get(seg, {})
                        if "net_sharpe" in s:
                            print(f"    {seg:<4} gross Sharpe {s['gross_sharpe']:+.2f}  "
                                  f"net Sharpe {s['net_sharpe']:+.2f}  "
                                  f"net total {s['net_total']:+.1%}  "
                                  f"turnover {s['turnover']:.2f}/period")
                    print(f"\n    Turnover is the number to watch: at "
                          f"{ev['all'].get('turnover', float('nan')):.2f} per weekly")
                    print(f"    rebalance, costs eat "
                          f"{ev['all'].get('turnover', 0) * 10 / 10_000 * 52:.1%}/yr "
                          f"before any alpha.")
                res["portfolio"] = ev

            out[f"{kind}_{h}"] = res

            if h == horizons[1] and kind == "direction":
                case_study(panel, score, target, cfg)

    return out
