"""
Is the factor premium shrinking? Monthly cross-sectional rank IC by calendar year,
by era, and a linear time trend (HAC t-stat). Descriptive; uses the cached panel
that ic_analysis.py uses. Composite = value+quality (the traded book), not all 5.

Run: python ic_by_era.py   (needs pyarrow -> trading-model env)
"""

import numpy as np
import pandas as pd

import ic_analysis as ia

ERAS = [("2016-2019", "2016-01-01", "2019-12-31"),
        ("2020-2022", "2020-01-01", "2022-12-31"),
        ("2023-2026", "2023-01-01", "2026-12-31")]


def trend(ic: pd.Series) -> tuple[float, float]:
    """OLS slope of IC on time (per year) with Newey-West(3) t-stat."""
    t = (ic.index - ic.index[0]).days.to_numpy() / 365.25
    X = np.column_stack([np.ones(len(t)), t])
    y = ic.to_numpy()
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    XtXi = np.linalg.inv(X.T @ X)
    S = (X * e[:, None]).T @ (X * e[:, None])
    for k in range(1, 4):
        w = 1 - k / 4
        G = (X[k:] * e[k:, None]).T @ (X[:-k] * e[:-k, None])
        S += w * (G + G.T)
    se = np.sqrt(np.diag(XtXi @ S @ XtXi))
    return b[1], b[1] / se[1]


def main():
    panel = pd.read_parquet(ia.PANEL).copy()
    panel["composite_vq"] = panel[["value", "quality"]].mean(axis=1)
    for f in ["value", "quality", "composite_vq"]:
        ic = ia._xs_ic(panel, f, "fwd_ret").dropna()
        slope, t = trend(ic)
        print(f"\n{f}: mean IC {ic.mean():+.4f} (n={len(ic)});  trend {slope:+.4f}/yr (HAC t = {t:+.2f})")
        yr = ic.groupby(ic.index.year).agg(["mean", "count"])
        print("  by year: " + "  ".join(f"{y}:{m:+.3f}" for y, m in yr["mean"].items()))
        for name, a, b in ERAS:
            s = ic[(ic.index >= a) & (ic.index <= b)]
            if len(s):
                print(f"  {name}: mean IC {s.mean():+.4f}  t = {s.mean() / (s.std(ddof=1) / np.sqrt(len(s))):+.2f}  (n={len(s)})")


if __name__ == "__main__":
    main()
