"""
Step 1: SABR vs SVI on the banked SPX smiles.

For every regular-session SPX day and every expiry of 7 to 400 days with at least 10 usable
OTM quotes, fit SABR with β ∈ {0, ½, 1} (3 parameters each) to the raw implied vols and compare
the RMSE (vol points) with the SVI fit (5 parameters) evaluated on the same points. Also records
the fitted parameters, for the stability and β-identification analysis.

    python sabr_study.py      # writes results/sabr_vs_svi.csv
"""

import numpy as np
import pandas as pd
from loguru import logger

from geometry import regular_days, SVI
from sabr import fit_sabr
from surface import build_surface, svi_w, SNAP

OUT = SVI.parent / "sabr_vs_svi.csv"
BETAS = (0.0, 0.5, 1.0)


def day_rows(day: str):
    s = build_surface(SNAP / day / "_SPX.parquet", "SPX", day, 0.04, max_days=400, fit=False)
    e = s.expiries.set_index("expiry")
    svi = pd.read_csv(SVI / day / "SPX.csv").set_index("expiry")
    rows = []
    for exp, g in s.points.groupby("expiry"):
        T, F = float(e.loc[exp, "T"]), float(e.loc[exp, "F"])
        sel = g[(g.k > -0.6) & (g.k < 0.4)]
        if T * 365.25 < 7 or len(sel) < 10 or exp not in svi.index or np.isnan(svi.loc[exp, "a"]):
            continue
        p = svi.loc[exp, ["a", "b", "rho", "m", "s"]].values.astype(float)
        svi_rmse = float(np.sqrt(np.mean((np.sqrt(np.maximum(svi_w(sel.k.values, *p), 0) / T) - sel.iv.values) ** 2)) * 100)
        for beta in BETAS:
            f = fit_sabr(sel.k.values, sel.iv.values, F, T, beta)
            rows.append({"date": day, "expiry": exp, "days": T * 365.25, "n": len(sel), "F": F, "beta": beta,
                         **{k: f[k] for k in ("alpha", "rho", "nu", "rmse_volpts")}, "svi_rmse_volpts": svi_rmse,
                         "atm_iv": float(np.interp(0.0, sel.sort_values("k").k, sel.sort_values("k").iv))})
    return rows


if __name__ == "__main__":
    out = []
    for i, day in enumerate(regular_days("SPX")):
        try:
            out += day_rows(day)
            logger.info(f"{day}: done ({i + 1})")
        except Exception as ex:
            logger.warning(f"{day}: {ex}")
    pd.DataFrame(out).to_csv(OUT, index=False)
    logger.info(f"wrote {len(out)} fits → {OUT}")
