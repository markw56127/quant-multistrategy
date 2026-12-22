"""
Step 2: how wrong is Hagan's SABR expansion on real SPX smiles, measured against the EXACT
hyperbolic-plane (β = 0) model?

Per smile (SPX, regular sessions, six maturities, several days), in the ±2.5 σ_ATM√T window:
  1. calibrate β = 0 SABR with Hagan's Black formula (what a desk would do);
  2. reprice those same (α, ρ, ν) with the exact heat kernel (hyperbolic.py) and measure the gap
     in Black-vol points, and in normal-vol relative terms (isolates the asymptotic expansion
     from the Black-conversion approximation);
  3. test Hagan's smile for butterfly arbitrage (negative Breeden–Litzenberger density); the
     exact density is positive by construction;
  4. recalibrate with the exact kernel: parameter shifts and fit quality.

    python sabr_exact_study.py     # writes results/sabr_exact_vs_hagan.csv
"""

import numpy as np
import pandas as pd
from loguru import logger
from scipy.optimize import least_squares
from scipy.stats import norm

from geometry import regular_days
from hyperbolic import exact_smiles, call_prices
from sabr import fit_sabr, hagan_black, hagan_normal_b0
from surface import build_surface, SNAP

OUT = SNAP.parent.parent / "vol_surface" / "results" / "sabr_exact_vs_hagan.csv"
TARGET_DAYS = (7, 14, 30, 60, 90, 180)
Z_WINDOW = 2.5
FAST = dict(n_r=240, n_theta=1536)                      # calibration grid (error ~1e-5 rel in vol)


def black_call(F, K, T, vol):
    sv = vol * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sv ** 2) / sv
    return F * norm.cdf(d1) - K * norm.cdf(d1 - sv)


def second_difference(C, K):
    """d²C/dK² on a UNIFORM strike grid (O(h²)). Never use log-spaced strikes with this formula:
    the grid asymmetry adds an error of about C'·Δk/h, which in the low-strike wing (C' ≈ −1) is
    large enough to fake a negative density (an artifact that briefly produced a false
    "Hagan has butterfly arbitrage in 26/36 smiles" finding here)."""
    return (C[2:] - 2 * C[1:-1] + C[:-2]) / (K[1] - K[0]) ** 2


def density_min_rel(C, K, F):
    """Min of the Breeden–Litzenberger density relative to its value at the money."""
    d = second_difference(C, K)
    return float(d.min() / d[np.argmin(np.abs(K[1:-1] - F))])


def exact_black(F, alpha, rho, nu, T, k, **kw):
    return exact_smiles(F, alpha, rho, nu, T, k, **kw)[1]


def exact_fit(k, iv, F, T, start, atm):
    a0 = atm * F

    def resid(p):
        vb = exact_black(F, p[0] * a0, p[1], p[2], T, k, **FAST)
        return np.where(np.isfinite(vb), vb, 0.5) - iv

    x0 = [start["alpha"] / a0, start["rho"], start["nu"]]
    r = least_squares(resid, x0, bounds=([0.2, -0.995, 1e-3], [5.0, 0.995, 30.0]), loss="soft_l1", f_scale=0.01,
                      x_scale="jac", diff_step=2e-3, max_nfev=40)
    return r.x[0] * a0, r.x[1], r.x[2]


def smiles_for_day(day):
    s = build_surface(SNAP / day / "_SPX.parquet", "SPX", day, 0.04, max_days=400, fit=False)
    e = s.expiries.set_index("expiry")
    out = []
    for target in TARGET_DAYS:
        cand = e[e["T"] * 365.25 > 5]
        exp = (cand["T"] * 365.25 - target).abs().idxmin()
        T, F = float(e.loc[exp, "T"]), float(e.loc[exp, "F"])
        g = s.points[s.points.expiry == exp].sort_values("k")
        atm = float(np.interp(0.0, g.k, g.iv))
        w = Z_WINDOW * atm * np.sqrt(T)
        sel = g[(g.k >= -w) & (g.k <= w)]
        if len(sel) >= 10 and abs(T * 365.25 - target) < 0.35 * target:
            out.append((exp, T, F, atm, sel.k.values, sel.iv.values))
    return out


def study_smile(day, exp, T, F, atm, k, iv):
    fh = fit_sabr(k, iv, F, T, beta=0.0)
    vn_e, vb_e = exact_smiles(F, fh["alpha"], fh["rho"], fh["nu"], T, k)               # default (fine) grid
    K = F * np.exp(k)
    vb_h = hagan_black(F, K, T, fh["alpha"], 0.0, fh["rho"], fh["nu"])
    vn_h = hagan_normal_b0(F, K, T, fh["alpha"], fh["rho"], fh["nu"])
    ok = np.isfinite(vb_e) & np.isfinite(vn_e)
    d_black = (vb_h - vb_e)[ok] * 100                                                    # vol points
    rel_norm = (vn_h / vn_e - 1)[ok]
    rmse_exact_at_H = float(np.sqrt(np.mean((vb_e[ok] - iv[ok]) ** 2)) * 100)
    sd = atm * np.sqrt(T)
    Kg = np.linspace(F * np.exp(-Z_WINDOW * sd), F * np.exp(Z_WINDOW * sd), 601)          # uniform strikes
    dmin = density_min_rel(black_call(F, Kg, T, hagan_black(F, Kg, T, fh["alpha"], 0.0, fh["rho"], fh["nu"])), Kg, F)
    emin = density_min_rel(call_prices(F, fh["alpha"], fh["rho"], fh["nu"], T, Kg), Kg, F)
    ae, re, ne = exact_fit(k, iv, F, T, fh, atm)
    vb_x = exact_black(F, ae, re, ne, T, k)
    okx = np.isfinite(vb_x)
    return {"date": day, "expiry": exp, "days": T * 365.25, "n": len(k), "F": F, "atm_iv": atm, "nu2T": fh["nu"] ** 2 * T,
            "alpha_H": fh["alpha"], "rho_H": fh["rho"], "nu_H": fh["nu"], "rmse_H_volpts": fh["rmse_volpts"],
            "gap_rms_volpts": float(np.sqrt(np.mean(d_black ** 2))), "gap_max_volpts": float(np.abs(d_black).max()),
            "gap_signed_mean_volpts": float(d_black.mean()), "gap_normal_rel_rms": float(np.sqrt(np.mean(rel_norm ** 2))),
            "rmse_exact_at_H_volpts": rmse_exact_at_H, "hagan_min_density_rel": dmin, "exact_min_density_rel": emin,
            "alpha_E": ae, "rho_E": re, "nu_E": ne,
            "rmse_E_volpts": float(np.sqrt(np.mean((vb_x[okx] - iv[okx]) ** 2)) * 100)}


if __name__ == "__main__":
    days = regular_days("SPX")
    pick = days[::6] if len(days) > 7 else days
    rows = []
    for day in pick:
        for exp, T, F, atm, k, iv in smiles_for_day(day):
            try:
                rows.append(study_smile(day, exp, T, F, atm, k, iv))
                logger.info(f"{day} {T * 365.25:5.0f}d: gap rms {rows[-1]['gap_rms_volpts']:.3f} pts, "
                            f"ν²T {rows[-1]['nu2T']:.2f}, rho {rows[-1]['rho_H']:.2f}→{rows[-1]['rho_E']:.2f}")
            except Exception as ex:
                logger.warning(f"{day} {exp}: {ex}")
        pd.DataFrame(rows).to_csv(OUT, index=False)
    logger.info(f"wrote {len(rows)} smiles → {OUT}")
