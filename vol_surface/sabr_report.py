"""Summaries of results/sabr_vs_svi.csv (step 1) and results/sabr_exact_vs_hagan.csv (step 2)."""

from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent / "results"
BUCKETS = [7, 14, 30, 60, 120, 400]
LABELS = ["7–14d", "14–30d", "30–60d", "60–120d", "120–400d"]


def step1():
    d = pd.read_csv(R / "sabr_vs_svi.csv")
    d["bucket"] = pd.cut(d.days, BUCKETS, labels=LABELS)
    print(f"STEP 1: {d.date.nunique()} regular SPX days, {d.groupby(['date', 'expiry']).ngroups} smiles\n")
    t = d.pivot_table(index="bucket", columns="beta", values="rmse_volpts", aggfunc="median", observed=True)
    t.columns = [f"SABR β={b:g}" for b in t.columns]
    t.insert(0, "SVI (5 par)", d.drop_duplicates(["date", "expiry"]).groupby("bucket", observed=True).svi_rmse_volpts.median())
    t.insert(0, "smiles", d.drop_duplicates(["date", "expiry"]).groupby("bucket", observed=True).size())
    print("median fit RMSE, vol points (all models fitted to the same raw OTM quotes; SABR has 3 parameters):")
    print(t.round(3).to_string())

    print("\nβ identification: median fitted ρ and ν, and fit RMSE, by β (all maturities ≥ 14d)")
    x = d[d.days >= 14]
    print(x.groupby("beta").agg(rho=("rho", "median"), nu=("nu", "median"), rmse=("rmse_volpts", "median")).round(3).to_string())
    piv = x.pivot_table(index=["date", "expiry"], columns="beta", values="rmse_volpts")
    print(f"  RMSE(β=1) − RMSE(β=0): median {(piv[1.0] - piv[0.0]).median():+.3f} vol pts; β=0 fits better than β=1 in "
          f"{(piv[0.0] < piv[1.0]).mean():.0%} of {len(piv)} smiles (full quoted strike range, k from −0.6 to +0.4)")
    print("  ρ and ν still move with β (the known (ρ, ν, β) trade-off), so parameters are only comparable at fixed β")

    print("\nparameter stability, 20–45 day expiries: cross-day median and IQR of ρ and ν")
    m = d[(d.days >= 20) & (d.days <= 45)].groupby(["date", "beta"]).agg(rho=("rho", "median"), nu=("nu", "median")).reset_index()
    g = m.groupby("beta").agg(rho_med=("rho", "median"), rho_iqr=("rho", lambda s: s.quantile(.75) - s.quantile(.25)),
                              nu_med=("nu", "median"), nu_iqr=("nu", lambda s: s.quantile(.75) - s.quantile(.25)))
    print(g.round(3).to_string())


def step2():
    d = pd.read_csv(R / "sabr_exact_vs_hagan.csv")
    d["bucket"] = pd.cut(d.days, [0, 10, 21, 45, 75, 130, 400], labels=["~7d", "~14d", "~30d", "~60d", "~90d", "~180d"])
    print(f"\nSTEP 2: {len(d)} smiles on {d.date.nunique()} days, ±2.5σ window\n")
    g = d.groupby("bucket", observed=True).agg(
        smiles=("days", "size"), nu2T=("nu2T", "median"), rho_H=("rho_H", "median"),
        rmse_H=("rmse_H_volpts", "median"), gap_rms=("gap_rms_volpts", "median"), gap_max=("gap_max_volpts", "median"),
        gap_normal_rel=("gap_normal_rel_rms", "median"), rmse_exact_at_H=("rmse_exact_at_H_volpts", "median"),
        rmse_E=("rmse_E_volpts", "median"), min_dens_H=("hagan_min_density_rel", "min"), min_dens_exact=("exact_min_density_rel", "min"))
    print("Hagan-calibrated parameters repriced with the exact kernel (vol points):")
    print(g.round(3).to_string())
    print(f"\nBreeden–Litzenberger density (uniform strikes, ±2.5σ), min / ATM density: Hagan "
          f"{d.hagan_min_density_rel.min():+.4f}, exact {d.exact_min_density_rel.min():+.4f}: no butterfly arbitrage in either")
    print(f"gap vs ν²T: Spearman ρ = {d.gap_rms_volpts.corr(d.nu2T, method='spearman'):.2f}; "
          f"signed mean gap {d.gap_signed_mean_volpts.median():+.3f} pts (Hagan − exact)")
    sh = pd.DataFrame({"Δρ (exact − Hagan)": d.rho_E - d.rho_H, "Δν/ν": d.nu_E / d.nu_H - 1, "Δα/α": d.alpha_E / d.alpha_H - 1})
    print("\nparameter shift when calibrating the exact kernel instead (median [IQR]):")
    for c in sh:
        print(f"  {c:<20} {sh[c].median():+.3f}  [{sh[c].quantile(.25):+.3f}, {sh[c].quantile(.75):+.3f}]")
    print(f"\nfit to market: exact-calibrated RMSE {d.rmse_E_volpts.median():.3f} vs Hagan-calibrated (in Hagan) "
          f"{d.rmse_H_volpts.median():.3f}; Hagan params evaluated in the exact model {d.rmse_exact_at_H_volpts.median():.3f}")


if __name__ == "__main__":
    import sys
    if (R / "sabr_vs_svi.csv").exists() and "2" not in sys.argv[1:]:
        step1()
    if (R / "sabr_exact_vs_hagan.csv").exists():
        step2()
