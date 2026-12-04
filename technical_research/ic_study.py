"""
Information-coefficient study with honest standard errors.

IC_t = cross-sectional Spearman rank correlation, on date t, between an
indicator's value and the forward target. The mean IC measures predictive
power; the t-stat measures whether it is distinguishable from zero.

Three corrections separate this from the naive version, and each one exists
because the naive version would produce a false positive here.

1. NEWEY-WEST STANDARD ERRORS
   The panel is sampled weekly but targets look 21 or 63 days forward, so
   consecutive IC observations share most of their return window and are
   strongly autocorrelated. A naive t = mean/(sd/sqrt(n)) treats them as
   independent and inflates by roughly sqrt(overlap) — a factor of ~3.5 at the
   63-day horizon. Every t-stat here is NW-corrected with lag
   ceil(horizon / sample_every).

2. MULTIPLE TESTING AT THE CLUSTER LEVEL
   Benjamini-Hochberg, applied over CLUSTERS rather than indicators. Correcting
   over 66 near-duplicate indicators would be both wrong (the tests are not
   independent) and needlessly brutal (BH over 66 demands a far smaller p than
   BH over the ~6 things actually being tested). The effective N comes from
   `redundancy.py`.

3. DEV / OOS SPLIT
   Everything before 2025-01-01 is development. The 2025+ window is never
   inspected while building this module. A family passes only if it clears the
   t-bar in DEV *and* keeps its sign in OOS — the standard this repo has
   applied since OOS_FINDING.md.

The honest prior
----------------
Short-horizon reversal and 12-1 momentum are documented effects and will
probably show up. Almost everything else is expected to be a rotation of those
two. `orthogonalize.py` is what tells the difference.
"""

from pathlib import Path
from typing import Dict, List, Optional

import _console  # noqa: F401  -- forces UTF-8 stdout; see module docstring

import numpy as np
import pandas as pd
from loguru import logger
from scipy.stats import norm, spearmanr

HERE = Path(__file__).resolve().parent


# ── statistics ────────────────────────────────────────────────────────────

def newey_west_t(x: pd.Series, lags: int) -> float:
    """
    t-statistic for the mean of an autocorrelated series (Newey-West 1987,
    Bartlett kernel).

        var_NW = gamma_0 + 2 * sum_{l=1..L} (1 - l/(L+1)) * gamma_l

    With `lags=0` this reduces exactly to the naive t-stat, which is why the
    inflation factor is easy to read off by comparing the two.
    """
    x = pd.Series(x).dropna()
    n = len(x)
    if n < 10:
        return np.nan
    dev = (x - x.mean()).values
    gamma0 = float(dev @ dev) / n
    var = gamma0
    for l in range(1, min(lags, n - 1) + 1):
        gamma_l = float(dev[l:] @ dev[:-l]) / n
        var += 2.0 * (1.0 - l / (lags + 1.0)) * gamma_l
    if var <= 0:
        return np.nan
    return float(x.mean() / np.sqrt(var / n))


def benjamini_hochberg(pvals: pd.Series, alpha: float = 0.05) -> pd.Series:
    """BH step-up: returns a boolean Series of rejections at FDR <= alpha."""
    p = pvals.dropna().sort_values()
    m = len(p)
    if m == 0:
        return pd.Series(dtype=bool)
    thresh = alpha * np.arange(1, m + 1) / m
    passed = p.values <= thresh
    k = np.max(np.where(passed)[0]) + 1 if passed.any() else 0
    reject = pd.Series(False, index=pvals.index)
    if k > 0:
        reject.loc[p.index[:k]] = True
    return reject


# ── IC computation ────────────────────────────────────────────────────────

MIN_XS = 20          # names needed before a cross-section yields a usable IC


def ic_series(panel: pd.DataFrame, col: str, target: str) -> pd.Series:
    """
    Per-date cross-sectional rank IC of a SINGLE column against `target`.

    Kept for one-off use (a score, a family composite). For many columns
    against the same target use `ic_matrix`, which is ~50x faster.
    """
    def _ic(g: pd.DataFrame) -> float:
        s = g[[col, target]].dropna()
        if len(s) < MIN_XS or s[col].nunique() < 5:
            return np.nan
        return spearmanr(s[col], s[target]).correlation

    return panel.groupby("date").apply(_ic).dropna()


def ic_matrix(
    panel: pd.DataFrame, cols: List[str], target: str
) -> pd.DataFrame:
    """
    Cross-sectional rank IC for MANY columns at once: (dates x cols).

    One `DataFrame.corr(method="spearman")` per date replaces one
    groupby-apply per column. On the real panel that is ~530 calls instead of
    ~35,000 per target, which is the difference between the IC stage taking
    seconds and taking an hour.

    pandas' Spearman uses pairwise-complete observations, so a column with
    partial coverage is still compared against the target on exactly the rows
    where both are present — the same treatment `ic_series` gives it.
    """
    keep = [c for c in cols if c in panel.columns]
    rows, idx = [], []
    for d, g in panel.groupby("date"):
        sub = g[keep + [target]]
        if sub[target].notna().sum() < MIN_XS:
            continue
        # Columns that are constant or near-empty in this cross-section give a
        # meaningless correlation; drop them for this date only.
        usable = [c for c in keep
                  if sub[c].notna().sum() >= MIN_XS and sub[c].nunique() >= 5]
        if not usable:
            continue
        c = sub[usable + [target]].corr(method="spearman")[target]
        rows.append(c.reindex(keep))
        idx.append(d)

    if not rows:
        return pd.DataFrame(columns=keep)
    return pd.DataFrame(rows, index=pd.DatetimeIndex(idx, name="date"))


def ic_table(
    panel: pd.DataFrame,
    cols: List[str],
    target: str,
    nw_lags: int,
    oos_start: Optional[str] = None,
) -> pd.DataFrame:
    """
    Mean IC, NW t-stat, hit rate, split dev vs OOS, for every column.

    The `naive_t` column is retained deliberately: the gap between it and
    `dev_t` is the size of the mistake this correction prevents, and it
    belongs in the write-up.
    """
    mat = ic_matrix(panel, cols, target)
    rows = []
    for col in mat.columns:
        ics = mat[col].dropna()
        if ics.empty:
            continue
        if oos_start:
            dev, oos = ics[ics.index < oos_start], ics[ics.index >= oos_start]
        else:
            dev, oos = ics, pd.Series(dtype=float)

        t_dev = newey_west_t(dev, nw_lags)
        naive = (dev.mean() / (dev.std() / np.sqrt(len(dev)))
                 if len(dev) > 2 and dev.std() > 0 else np.nan)

        rows.append({
            "indicator": col,
            "n_dev": len(dev),
            "dev_ic": dev.mean(),
            "dev_t": t_dev,
            "naive_t": naive,
            "dev_hit": (dev > 0).mean() if len(dev) else np.nan,
            "n_oos": len(oos),
            "oos_ic": oos.mean() if len(oos) else np.nan,
            "oos_t": newey_west_t(oos, nw_lags) if len(oos) > 10 else np.nan,
            "sign_match": (bool(np.sign(dev.mean()) == np.sign(oos.mean()))
                           if len(oos) else False),
        })

    if not rows:
        return pd.DataFrame(
            columns=["n_dev", "dev_ic", "dev_t", "naive_t", "dev_hit", "n_oos",
                     "oos_ic", "oos_t", "sign_match", "p_dev"],
            index=pd.Index([], name="indicator"))

    df = pd.DataFrame(rows).set_index("indicator")
    df["p_dev"] = 2 * (1 - norm.cdf(df["dev_t"].abs()))
    return df


def cluster_composites(
    panel: pd.DataFrame, clusters: pd.Series, signs: Optional[pd.Series] = None
) -> pd.DataFrame:
    """
    Collapse each cluster to a single sign-aligned, equal-weight composite.

    Members are cross-sectionally rank-normalised to [-0.5, +0.5] first — rank,
    not z-score, because technical indicators are heavy-tailed and a z-score
    lets one blown-up name dominate the average. Members are then sign-aligned
    (a cluster can contain an anti-correlated pair only via the distance
    metric's treatment of rho < 0, but alignment is applied defensively) and
    averaged 1/N.

    Equal weight inside the cluster is the point: with VIFs in the hundreds,
    any fitted within-cluster weighting is noise. signal_combiner already
    demonstrated this on a far better-conditioned feature set.
    """
    out = pd.DataFrame(index=panel.index)
    out["date"] = panel["date"].values

    for cid, members in clusters.groupby(clusters):
        names = [n for n in members.index if n in panel.columns]
        if not names:
            continue
        ranked = []
        for n in names:
            r = panel.groupby("date")[n].rank(pct=True) - 0.5
            if signs is not None and n in signs.index:
                r = r * float(signs[n])
            ranked.append(r)
        out[f"c{cid}"] = pd.concat(ranked, axis=1).mean(axis=1)
    return out


# ── regime conditioning ───────────────────────────────────────────────────

def add_market_states(panel: pd.DataFrame, ctx: pd.DataFrame) -> pd.DataFrame:
    """
    Tag each date with its market state. States are used to SLICE the IC, not
    as features.

    This is the dimension-adder that is not another column: if the panel truly
    holds only two independent signals, more predictive power comes from
    knowing WHEN those two work, not from hunting a collinear third.
    Daniel & Moskowitz (2016) is the canonical case — momentum's payoff is
    strongly state-dependent, and unconditionally averaging over states hides
    it.

    Every state is computed from data available AT t (trailing quantiles, a
    trailing moving average), never from the full sample.
    """
    p = panel.copy()
    ctx = ctx.reindex(pd.DatetimeIndex(sorted(p["date"].unique()))).ffill()

    # Expanding-quantile VIX terciles: the bucket boundaries at date t use only
    # VIX history through t. Full-sample terciles would leak (rule 4).
    vix = ctx["vix"]
    lo = vix.expanding(min_periods=100).quantile(0.33)
    hi = vix.expanding(min_periods=100).quantile(0.67)
    state_vol = pd.Series("mid", index=vix.index)
    state_vol[vix <= lo] = "low"
    state_vol[vix >= hi] = "high"

    spy = ctx["spy"]
    state_trend = np.where(spy > spy.rolling(200).mean(), "bull", "bear")

    p["state_vol"] = p["date"].map(state_vol)
    p["state_trend"] = p["date"].map(pd.Series(state_trend, index=spy.index))
    return p


def conditional_ic(
    panel: pd.DataFrame, col: str, target: str, state_col: str, nw_lags: int,
) -> pd.DataFrame:
    """Mean IC and NW t-stat of `col`, split by market state."""
    ics = ic_series(panel, col, target)
    states = panel.groupby("date")[state_col].first().reindex(ics.index)

    rows = []
    for st, idx in states.groupby(states):
        sub = ics.loc[idx.index]
        if len(sub) < 20:
            continue
        rows.append({"state": st, "n": len(sub), "mean_ic": sub.mean(),
                     "nw_t": newey_west_t(sub, nw_lags)})
    return pd.DataFrame(rows)


# ── reporting ─────────────────────────────────────────────────────────────

def report(
    panel: pd.DataFrame, cols: List[str], clusters: pd.Series, cfg: dict,
) -> Dict[str, pd.DataFrame]:
    """Full IC study across horizons and both targets."""
    horizons = cfg["targets"]["horizons"]
    sample_every = cfg["panel"]["sample_every"]
    oos = cfg["oos_start"]
    alpha = cfg["bars"]["alpha"]
    results: Dict[str, pd.DataFrame] = {}

    for target_kind in ["direction", "volatility"]:
        base = ("fwd_ret_vn" if target_kind == "direction" else "fwd_vol")
        bar = cfg["bars"][f"score_useful_{target_kind}"]

        for h in horizons:
            target = f"{base}_{h}"
            if target not in panel.columns:
                continue
            nw_lags = int(np.ceil(h / sample_every))

            print(f"\n{'=' * 78}")
            print(f"IC — target={target}  ({target_kind}, {h}d)   "
                  f"NW lag={nw_lags}   dev/OOS split {oos}")
            print(f"{'=' * 78}")

            tbl = ic_table(panel, cols, target, nw_lags, oos)
            tbl["cluster"] = clusters.reindex(tbl.index)

            # Cluster-level testing: one composite per cluster, BH over those.
            comps = cluster_composites(panel, clusters)
            comp_cols = [c for c in comps.columns if c.startswith("c")]
            # Attach the target POSITIONALLY (.values), never by concat on a
            # possibly-different index. `comps` inherits panel's index; a
            # label-aligned concat against a reset-index frame silently
            # produced a misaligned target and wrong cluster ICs.
            cpanel = comps.copy()
            cpanel[target] = panel[target].to_numpy()
            assert len(cpanel) == len(panel), "cluster panel lost rows"
            ctbl = ic_table(cpanel, comp_cols, target, nw_lags, oos)
            ctbl["reject_bh"] = benjamini_hochberg(ctbl["p_dev"], alpha)
            ctbl["passes_bar"] = (
                (ctbl["dev_t"].abs() >= bar["dev_ic_t_min"])
                & ctbl["reject_bh"]
                & ctbl["sign_match"]
                & (ctbl["oos_ic"].abs() >= bar["oos_mean_ic_min"])
            )

            print(f"\n  -- Cluster-level (BH over {len(ctbl)} clusters, "
                  f"alpha={alpha}; bar: |dev t|>={bar['dev_ic_t_min']}, "
                  f"sign match, |OOS IC|>={bar['oos_mean_ic_min']}) ──")
            print(f"  {'cluster':<9}{'dev IC':>9}{'dev t':>8}{'(naive)':>9}"
                  f"{'OOS IC':>9}{'OOS t':>8}{'BH':>5}{'BAR':>6}")
            for cid, r in ctbl.sort_values("dev_t", key=abs, ascending=False).iterrows():
                print(f"  {cid:<9}{r['dev_ic']:>+9.4f}{r['dev_t']:>+8.2f}"
                      f"{r['naive_t']:>+9.2f}{r['oos_ic']:>+9.4f}"
                      f"{r['oos_t']:>+8.2f}{'Y' if r['reject_bh'] else '.':>5}"
                      f"{'PASS' if r['passes_bar'] else '.':>6}")

            n_pass = int(ctbl["passes_bar"].sum())
            print(f"\n  -> {n_pass} of {len(ctbl)} clusters clear the "
                  f"pre-registered bar.")
            if len(ctbl):
                infl = (ctbl["naive_t"].abs() / ctbl["dev_t"].abs()).median()
                print(f"  -> naive t-stats are inflated {infl:.1f}x by the "
                      f"overlapping-window autocorrelation.")

            results[f"{target}_indicators"] = tbl
            results[f"{target}_clusters"] = ctbl

    out = HERE / "results"
    out.mkdir(exist_ok=True)
    for k, v in results.items():
        v.to_csv(out / f"ic_{k}.csv")
    return results
