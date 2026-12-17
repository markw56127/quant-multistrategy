"""
Local volatility (PDE) and its short-time Riemannian geometry, tested on the banked SPX surfaces.

PDE. Dupire's forward equation, inverted in total implied variance w(k, T) = σ_imp²·T with
k = ln(K/F) (Gatheral, "The Volatility Surface", eq. 1.10):

    σ_loc²(k, T) = ∂_T w / g(k),
    g(k) = (1 − k w'/(2w))² − (w'²/4)(1/w + 1/4) + w''/2.

g(k) is the SVI butterfly-density function that surface.py already checks, so the static
no-arbitrage conditions (g > 0, ∂_T w ≥ 0) are exactly the conditions for local variance to
be positive. The risk-neutral density of k is q(k) = g(k)/√(2πw) · exp(−d₋²/2),
d₋ = −k/√w − √w/2 (Breeden–Litzenberger in these coordinates).

GEOMETRY. Under local vol, dX = σ_loc(X) dW, and the Riemannian metric ds = dx/σ_loc(x)
governs short-time transition densities (Varadhan). Berestycki–Busca–Florent (2002): as T → 0,

    σ_imp(k) → k / ∫₀ᵏ dy/σ_loc(y)           (harmonic mean of local vol along the geodesic)

Corollary, the "½ rule": ∂_k σ_imp(0) → ½ ∂_k σ_loc(0).

TEST. Local vol is computed from the real surface (Dupire), then the implied vol predicted
by the geodesic formula is compared with the actual implied vol, slice by slice. If the
asymptotics are right, the BBF error and |skew ratio − ½| should shrink as T → 0, at about O(T).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from surface import svi_w

ROOT = Path(__file__).resolve().parent
SVI = ROOT / "results" / "svi"
PARAMS = ROOT / "results" / "params"


# ─────────────────────────────────────────────────────────── SVI derivatives

def svi_derivs(k, a, b, rho, m, s):
    x = k - m
    r = np.sqrt(x * x + s * s)
    w = a + b * (rho * x + r)
    w1 = b * (rho + x / r)
    w2 = b * s * s / r ** 3
    return w, w1, w2


def g_func(k, w, w1, w2):
    return (1 - k * w1 / (2 * w)) ** 2 - (w1 ** 2 / 4) * (1 / w + 0.25) + w2 / 2


def density(k, p):
    """Risk-neutral density of log-moneyness k for one SVI slice p = (a, b, rho, m, s)."""
    w, w1, w2 = svi_derivs(k, *p)
    dm = -k / np.sqrt(w) - np.sqrt(w) / 2
    return g_func(k, w, w1, w2) / np.sqrt(2 * np.pi * w) * np.exp(-dm ** 2 / 2)


# ─────────────────────────────────────────────────────────── Dupire local vol on a slice

def local_variance(k, e: pd.DataFrame, i: int):
    """σ_loc² at the maturity of slice i, with ∂_T w from a central difference across slices
    i−1 and i+1 (one-sided at the ends) at fixed k."""
    P = lambda j: e.loc[j, ["a", "b", "rho", "m", "s"]].values.astype(float)  # noqa: E731
    w, w1, w2 = svi_derivs(k, *P(i))
    lo, hi = max(i - 1, 0), min(i + 1, len(e) - 1)
    dTw = (svi_w(k, *P(hi)) - svi_w(k, *P(lo))) / (e.loc[hi, "T"] - e.loc[lo, "T"])
    return dTw / g_func(k, w, w1, w2), w


def bbf_check(e: pd.DataFrame, i: int, half_width=0.10, n=81):
    """For slice i, on the k-range quoted by slices i−1, i, i+1 (capped at ±half_width):
    RMS(σ_imp − σ_BBF) in vol points, the ½-rule skew ratio at the money, and the share of
    points with negative local variance (an arbitrage flag)."""
    lo, hi = max(i - 1, 0), min(i + 1, len(e) - 1)
    kl = max(e.loc[lo:hi, "kmin"].max(), -half_width)
    kh = min(e.loc[lo:hi, "kmax"].min(), half_width)
    if not (kl < -0.01 and kh > 0.01):
        return None
    T = e.loc[i, "T"]
    k = np.linspace(kl, kh, n)
    vloc, w = local_variance(k, e, i)
    neg = float((vloc <= 0).mean())
    sig_imp = np.sqrt(w / T)
    sig_loc = np.sqrt(np.where(vloc > 0, vloc, np.nan))
    if np.isnan(sig_loc).any():
        return {"T": T, "neg_share": neg, "bbf_rmse_volpts": np.nan, "skew_ratio": np.nan}
    # harmonic mean of σ_loc from 0 to k (cumulative trapezoid on each side of 0)
    j0 = int(np.argmin(np.abs(k)))
    inv = 1 / sig_loc
    cum = np.zeros_like(k)
    for j in range(j0 + 1, n):
        cum[j] = cum[j - 1] + 0.5 * (inv[j] + inv[j - 1]) * (k[j] - k[j - 1])
    for j in range(j0 - 1, -1, -1):
        cum[j] = cum[j + 1] - 0.5 * (inv[j] + inv[j + 1]) * (k[j + 1] - k[j])
    kk = k - k[j0]
    mask = np.abs(kk) > 0.005
    sig_bbf = np.where(mask, kk / np.where(mask, cum, 1), sig_loc[j0])
    err = sig_imp - sig_bbf
    d = k[1] - k[0]
    skew_imp = (sig_imp[j0 + 1] - sig_imp[j0 - 1]) / (2 * d)
    skew_loc = (sig_loc[j0 + 1] - sig_loc[j0 - 1]) / (2 * d)
    return {"T": T, "neg_share": neg, "bbf_rmse_volpts": float(np.sqrt(np.nanmean(err ** 2)) * 100),
            "skew_ratio": float(skew_imp / skew_loc) if abs(skew_loc) > 1e-9 else np.nan,
            "atm_imp": float(sig_imp[j0]), "atm_loc": float(sig_loc[j0])}


def bbf_time_averaged(e: pd.DataFrame, i: int, z=1.0, n=61):
    """BBF with time-dependent local vol: compare σ_imp(k, T_i) with the harmonic mean over k
    of the TIME-AVERAGED local vol, v̄(k) = (1/T)∫₀ᵀ σ_loc²(k, t) dt (trapezoid over slices
    0..i, local variance held flat from t = 0 to the first slice). At k = 0 the two agree to
    leading order, w(0, T) ≈ ∫₀ᵀ σ_loc²(0, t) dt; terms in the smile slope (g(0) ≠ 1) make it
    inexact, so atm_gap is ~0.5 vol pt, not 0. Window ±z standard deviations of the move."""
    T = e.loc[i, "T"]
    w0 = svi_w(0.0, *e.loc[i, ["a", "b", "rho", "m", "s"]].values.astype(float))
    hw = z * np.sqrt(w0)
    kl = max(e.loc[: min(i + 1, len(e) - 1), "kmin"].max(), -hw)
    kh = min(e.loc[: min(i + 1, len(e) - 1), "kmax"].min(), hw)
    if not (kl < -0.2 * hw and kh > 0.2 * hw):
        return None
    k = np.linspace(kl, kh, n)
    Ts = e.loc[:i, "T"].values
    V = np.array([local_variance(k, e, j)[0] for j in range(i + 1)])
    if (V <= 0).any():
        return {"T": T, "ok": False}
    integ = V[0] * Ts[0] + (np.trapz(V, Ts, axis=0) if i > 0 else 0.0)
    sig_bar = np.sqrt(integ / T)
    sig_imp = np.sqrt(svi_w(k, *e.loc[i, ["a", "b", "rho", "m", "s"]].values.astype(float)) / T)
    j0 = int(np.argmin(np.abs(k)))
    inv, cum = 1 / sig_bar, np.zeros_like(k)
    for j in range(j0 + 1, n):
        cum[j] = cum[j - 1] + 0.5 * (inv[j] + inv[j - 1]) * (k[j] - k[j - 1])
    for j in range(j0 - 1, -1, -1):
        cum[j] = cum[j + 1] - 0.5 * (inv[j] + inv[j + 1]) * (k[j + 1] - k[j])
    kk = k - k[j0]
    mask = np.abs(kk) > 1e-4
    sig_bbf = np.where(mask, kk / np.where(mask, cum, 1), sig_bar[j0])
    return {"T": T, "ok": True, "err_volpts": float(np.sqrt(np.mean((sig_imp - sig_bbf) ** 2)) * 100),
            "atm_gap_volpts": float((sig_imp[j0] - sig_bar[j0]) * 100)}


def slices(day: str, und="SPX") -> pd.DataFrame:
    e = pd.read_csv(SVI / day / f"{und}.csv").dropna(subset=["a"]).sort_values("T").reset_index(drop=True)
    return e[(e["T"] > 3 / 365.25)].reset_index(drop=True)


def regular_days(und="SPX"):
    out = []
    for f in sorted(PARAMS.glob("*.csv")):
        p = pd.read_csv(f)
        r = p[(p.underlying == und)]
        if "capture" not in p.columns:              # older files predate the flag: session unknown, skip
            continue
        if len(r) and (r.capture == "regular").all() and (SVI / f.stem / f"{und}.csv").exists():
            out.append(f.stem)
    return out


def run(und="SPX", max_days_T=120):
    rows = []
    for day in regular_days(und):
        e = slices(day, und)
        for i in range(len(e)):
            if e.loc[i, "T"] * 365.25 > max_days_T:
                break
            r = bbf_check(e, i)
            if r:
                rows.append({"date": day, "days": e.loc[i, "T"] * 365.25, **r})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = run()
    df["bucket"] = pd.cut(df.days, [0, 7, 14, 30, 60, 120], labels=["≤7d", "7–14d", "14–30d", "30–60d", "60–120d"])
    ok = df[df.neg_share == 0]
    print(f"SPX: {df.date.nunique()} regular-session days, {len(df)} slices; "
          f"{(df.neg_share > 0).mean():.0%} of slices have some negative local variance (excluded below)\n")
    t = ok.groupby("bucket", observed=True).agg(slices=("T", "size"), bbf_rmse_volpts=("bbf_rmse_volpts", "median"),
                                                skew_ratio_median=("skew_ratio", "median"),
                                                skew_ratio_iqr=("skew_ratio", lambda x: x.quantile(.75) - x.quantile(.25)))
    print("Geodesic (BBF) short-time test — median over slices:")
    print(t.round(3).to_string())
    (ROOT / "results").mkdir(exist_ok=True)
    df.to_csv(ROOT / "results" / "geometry_spx.csv", index=False)
