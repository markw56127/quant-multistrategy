"""
Redundancy analysis — how many independent signals are actually in here?

This module answers PROBLEM A (statistical multicollinearity). It does not,
and cannot, answer PROBLEM B (whether the independent directions carry any
predictive information) — that is `ic_study.py` and `orthogonalize.py`.

Keeping the two apart is the whole point. PCA will happily hand you 66
orthogonal components; components 3-66 are noise with a tidy covariance
matrix. Decorrelation is not information.

Method
------
CORRELATION is measured CROSS-SECTIONALLY and then averaged over dates, never
pooled. Pooling stacks all (date, ticker) rows together, which lets common
time-series drift (every vol indicator rising together in March 2020) masquerade
as cross-sectional agreement. The question here is strictly: *do two indicators
rank the same stocks in the same order on the same day?*

DISTANCE d(i,j) = sqrt(2(1 - rho_ij)) — Mantegna (1999). This is a true metric
on the correlation matrix: rho = 1 maps to d = 0, rho = 0 to d = 1.41, rho = -1
to d = 2. Note it treats rho = -1 as maximally DISTANT, which is right here:
`score.py` assigns each cluster a sign from development data, so a perfectly
anti-correlated pair must not be averaged into mush inside one cluster.

LINKAGE is average with a threshold FIXED IN THE CONFIG at 0.7 (rho ~ 0.755).
Not tuned to yield a pleasing cluster count.

Outputs
-------
  effective N        the honest denominator for multiple-testing correction.
                     33 indicators spanning k clusters is k independent tests,
                     not 32 — this makes the correction both more correct and
                     less brutal than Bonferroni over 32.
  PCA variance       diagnostic only. PCs are NOT traded: they rotate and flip
                     sign across refits and have no economic reading.
  VIF                per-indicator variance inflation, reported so the
                     instability of any fitted weighting is visible rather
                     than implied.
  cluster stability  clusters recomputed per 2-year block, compared by adjusted
                     Rand index. If the structure reshuffles every block, the
                     redundancy is NON-STATIONARY and no fixed weighting can be
                     right — that is itself the finding.
"""

from pathlib import Path
from typing import Dict, List, Tuple

import _console  # noqa: F401  -- forces UTF-8 stdout; see module docstring

import numpy as np
import pandas as pd
from loguru import logger
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score

HERE = Path(__file__).resolve().parent


def xs_correlation(
    panel: pd.DataFrame, cols: List[str], method: str = "spearman"
) -> pd.DataFrame:
    """
    Mean cross-sectional correlation matrix across dates.

    Computed per date, then averaged — see the module docstring for why
    pooling would be wrong.
    """
    mats, n_used = [], 0
    for _, g in panel.groupby("date"):
        sub = g[cols]
        if sub.notna().sum().min() < 20:
            # A date where some indicator is almost entirely NaN would
            # contribute a near-random row; skip rather than dilute.
            sub = sub.loc[:, sub.notna().sum() >= 20]
            if sub.shape[1] < 2:
                continue
        c = sub.corr(method=method)
        mats.append(c.reindex(index=cols, columns=cols))
        n_used += 1

    if not mats:
        raise RuntimeError("No usable cross-sections for correlation")
    logger.info(f"  correlation averaged over {n_used} cross-sections")
    avg = pd.concat(mats).groupby(level=0).mean().reindex(index=cols, columns=cols)
    # Numerical hygiene: force exact symmetry and unit diagonal before it is
    # handed to a distance metric. Operate on an explicit numpy copy —
    # pandas 3.0's copy-on-write makes `.values` read-only, so an in-place
    # fill_diagonal on it raises.
    vals = ((avg + avg.T) / 2.0).to_numpy(dtype=float, copy=True)
    np.fill_diagonal(vals, 1.0)
    return pd.DataFrame(vals, index=cols, columns=cols)


def cluster_indicators(
    corr: pd.DataFrame, threshold: float, linkage_method: str = "average"
) -> Tuple[pd.Series, np.ndarray]:
    """
    Hierarchical clustering on d = sqrt(2(1-rho)).

    Returns (ticker->cluster_id Series, linkage matrix).
    """
    corr_f = corr.fillna(0.0).clip(-1.0, 1.0)
    dist = np.sqrt(np.maximum(2.0 * (1.0 - corr_f.values), 0.0))
    np.fill_diagonal(dist, 0.0)
    dist = (dist + dist.T) / 2.0

    Z = linkage(squareform(dist, checks=False), method=linkage_method)
    labels = fcluster(Z, t=threshold, criterion="distance")
    return pd.Series(labels, index=corr.index, name="cluster"), Z


def check_canaries(clusters: pd.Series, canary_pairs: List[List[str]]) -> bool:
    """
    Assert that indicators known a priori to be identical land together.

    `rev_williams` is Stoch %K - 100 by construction, so their true
    cross-sectional correlation is exactly 1.0. If the clustering separates
    them, the pipeline is broken and no downstream number means anything.
    This is a unit test disguised as an experiment.
    """
    ok = True
    for a, b in canary_pairs:
        if a not in clusters.index or b not in clusters.index:
            logger.warning(f"CANARY {a}/{b}: not both present, cannot check")
            continue
        same = clusters[a] == clusters[b]
        status = "PASS" if same else "*** FAIL ***"
        logger.info(f"  canary {a} vs {b}: cluster {clusters[a]} / "
                    f"{clusters[b]} → {status}")
        ok &= bool(same)
    if not ok:
        logger.error("CANARY FAILED — clustering is not recovering a known "
                     "identity. Treat this run as VOID.")
    return ok


def pca_diagnostic(corr: pd.DataFrame, levels: List[float]) -> Dict[float, int]:
    """
    How many principal components explain each variance level?

    DIAGNOSTIC ONLY. If 90% of the variance of 66 indicators sits in 4 PCs,
    the 'sensitivity analysis over 66 indicators' framing was measuring 4
    things 66 times. That is the number worth reporting — not the PCs.
    """
    eig = np.linalg.eigvalsh(corr.fillna(0.0).values)[::-1]
    eig = np.clip(eig, 0.0, None)
    cum = np.cumsum(eig) / eig.sum()
    return {lvl: int(np.searchsorted(cum, lvl) + 1) for lvl in levels}


def vif(panel: pd.DataFrame, cols: List[str], sample_dates: int = 60) -> pd.Series:
    """
    Variance inflation factor per indicator, from the mean cross-sectional
    correlation matrix: VIF_i = (R^-1)_ii.

    VIF > 10 is the textbook red flag. Expect most of these to be far past it
    — that is not a problem to fix, it is the result being measured, and the
    reason `score.py` fits no weights.
    """
    corr = xs_correlation(panel, cols)
    try:
        inv = np.linalg.pinv(corr.fillna(0.0).values)
        return pd.Series(np.diag(inv), index=cols, name="vif").sort_values(
            ascending=False)
    except np.linalg.LinAlgError:
        logger.warning("VIF: correlation matrix is singular — perfect collinearity")
        return pd.Series(np.inf, index=cols, name="vif")


def cluster_stability(
    panel: pd.DataFrame, cols: List[str], threshold: float,
    window_years: int = 2, method: str = "spearman",
) -> pd.DataFrame:
    """
    Re-cluster inside each N-year block and compare consecutive blocks by
    adjusted Rand index (1.0 = identical partition, 0.0 = chance).

    A low ARI means the redundancy structure is non-stationary — indicators
    that were interchangeable in 2016-17 are not in 2020-21. That would make
    any single fixed cluster map (including the one this study builds) a
    period-specific artifact, and it is a result worth having either way.
    """
    panel = panel.copy()
    panel["block"] = (panel["date"].dt.year // window_years) * window_years

    labels: Dict[int, pd.Series] = {}
    for blk, g in panel.groupby("block"):
        if g["date"].nunique() < 20:
            continue
        try:
            corr = xs_correlation(g, cols, method=method)
            labels[blk], _ = cluster_indicators(corr, threshold)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"  block {blk}: clustering failed ({e})")

    blocks = sorted(labels)
    rows = []
    for prev, cur in zip(blocks, blocks[1:]):
        rows.append({
            "block_from": prev, "block_to": cur,
            "n_clusters_from": labels[prev].nunique(),
            "n_clusters_to": labels[cur].nunique(),
            "adjusted_rand": adjusted_rand_score(labels[prev].values,
                                                 labels[cur].values),
        })
    return pd.DataFrame(rows)


def report(panel: pd.DataFrame, cols: List[str], cfg: dict) -> Dict:
    """Run the full redundancy analysis and print the reviewer-facing table."""
    r = cfg["redundancy"]
    print(f"\n{'=' * 78}\nREDUNDANCY ANALYSIS — how many independent signals?\n{'=' * 78}")

    logger.info("Computing mean cross-sectional correlation matrix...")
    corr = xs_correlation(panel, cols, method=r["corr_method"])
    clusters, Z = cluster_indicators(corr, r["cut_threshold"], r["linkage"])

    canary_ok = check_canaries(clusters, cfg.get("canary_pairs", []))

    k = clusters.nunique()
    print(f"\n  indicators in                     : {len(cols)}")
    print(f"  clusters out (d < {r['cut_threshold']}, rho > "
          f"{1 - r['cut_threshold'] ** 2 / 2:.3f})  : {k}")
    print(f"  compression                       : {len(cols) / k:.1f}x")
    print(f"  canary check                      : {'PASS' if canary_ok else 'FAIL — RUN VOID'}")

    pcs = pca_diagnostic(corr, r["pca_variance_report"])
    print(f"\n  -- PCA (diagnostic only; PCs are not traded) --")
    for lvl, n in pcs.items():
        print(f"    {lvl:.0%} of cross-sectional variance in {n} of {len(cols)} components")

    print(f"\n  -- Cluster membership --")
    for cid, members in clusters.groupby(clusters):
        names = list(members.index)
        # Mean within-cluster correlation: how tight is this group really?
        sub = corr.loc[names, names].values
        off = sub[~np.eye(len(names), dtype=bool)]
        tight = off.mean() if len(off) else 1.0
        print(f"    c{cid:<3} (n={len(names):>2}, mean rho={tight:+.2f})  "
              f"{', '.join(names[:6])}{' ...' if len(names) > 6 else ''}")

    if r["vif_report"]:
        v = vif(panel, cols)
        n_bad = (v > 10).sum()
        print(f"\n  -- VIF --")
        print(f"    {n_bad} of {len(cols)} indicators have VIF > 10 "
              f"(median {v.median():.1f}, max {v.max():.1f})")
        print(f"    -> any FITTED weighting over these inputs has unstable "
              f"coefficients by construction.")

    stab = pd.DataFrame()
    if r["stability"]["enabled"]:
        logger.info("Computing cluster stability across time blocks...")
        stab = cluster_stability(panel, cols, r["cut_threshold"],
                                 r["stability"]["window_years"], r["corr_method"])
        if not stab.empty:
            print(f"\n  -- Cluster stability (adjusted Rand, consecutive "
                  f"{r['stability']['window_years']}y blocks) ──")
            for _, row in stab.iterrows():
                print(f"    {int(row['block_from'])} -> {int(row['block_to'])}: "
                      f"ARI {row['adjusted_rand']:.2f}  "
                      f"({int(row['n_clusters_from'])} → {int(row['n_clusters_to'])} clusters)")
            m = stab["adjusted_rand"].mean()
            verdict = ("stable — a fixed cluster map is defensible" if m > 0.6
                       else "UNSTABLE — redundancy structure is non-stationary; "
                            "a fixed cluster map is a period artifact")
            print(f"    mean ARI {m:.2f} -> {verdict}")

    out = HERE / "results"
    out.mkdir(exist_ok=True)
    corr.to_csv(out / "indicator_correlation.csv")
    clusters.to_csv(out / "indicator_clusters.csv")
    if not stab.empty:
        stab.to_csv(out / "cluster_stability.csv", index=False)

    return {"corr": corr, "clusters": clusters, "linkage": Z,
            "pca": pcs, "stability": stab, "canary_ok": canary_ok}
