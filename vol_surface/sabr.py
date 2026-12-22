"""
SABR: Hagan's implied-vol expansion and per-expiry calibration.

    dF = σ F^β dW₁,   dσ = ν σ dW₂,   d⟨W₁, W₂⟩ = ρ dt,   σ(0) = α.

Hagan, Kumar, Lesniewski & Woodward (2002), "Managing smile risk": for T → 0 the implied
volatility is a geodesic-distance formula on the hyperbolic plane. Its core is z/x(z), where
x(z) = ln[(√(1 − 2ρz + z²) + z − ρ)/(1 − ρ)] is the (ρ-sheared) hyperbolic arc length.
The O(T) bracket is a first-order heat-kernel correction. `hyperbolic.py` computes the exact
heat kernel for β = 0, which is what lets us measure how wrong this expansion is.

Parameters are fitted in vol space to the OTM implied vols of one expiry with a soft-L1 loss
(the same robustness as the SVI fit); α is parametrized relative to the ATM vol so the three
parameters have comparable scale.
"""

import numpy as np
from scipy.optimize import least_squares


def z_over_x(z, rho):
    """z / x(z); the limit at z = 0 is 1 (series 1 − ρz/2 below 1e-7)."""
    z = np.atleast_1d(np.asarray(z, float)).copy()
    out = np.empty_like(z)
    small = np.abs(z) < 1e-7
    out[small] = 1 - rho * z[small] / 2
    zz = z[~small]
    out[~small] = zz / np.log((np.sqrt(1 - 2 * rho * zz + zz ** 2) + zz - rho) / (1 - rho))
    return out


def hagan_black(F, K, T, alpha, beta, rho, nu):
    """Hagan's Black implied vol (eq. 2.17a), any β in [0, 1]."""
    F, K = np.broadcast_arrays(np.asarray(F, float), np.asarray(K, float))
    ob = 1 - beta
    logfk = np.log(F / K)
    fk = (F * K) ** (ob / 2)
    z = nu / alpha * fk * logfk
    denom = fk * (1 + ob ** 2 / 24 * logfk ** 2 + ob ** 4 / 1920 * logfk ** 4)
    corr = 1 + (ob ** 2 / 24 * alpha ** 2 / fk ** 2 + 0.25 * rho * beta * nu * alpha / fk
                + (2 - 3 * rho ** 2) / 24 * nu ** 2) * T
    return alpha / denom * z_over_x(z, rho).reshape(z.shape) * corr


def hagan_normal_b0(F, K, T, alpha, rho, nu):
    """Hagan's normal (Bachelier) implied vol for β = 0:  α · z/x(z) · [1 + (2 − 3ρ²)ν²T/24],
    z = ν(F − K)/α. The pure asymptotic expansion, with no Black-conversion approximation."""
    F, K = np.broadcast_arrays(np.asarray(F, float), np.asarray(K, float))
    z = nu * (F - K) / alpha
    return alpha * z_over_x(z, rho).reshape(z.shape) * (1 + (2 - 3 * rho ** 2) / 24 * nu ** 2 * T)


def fit_sabr(k, iv, F, T, beta, model=hagan_black):
    """Fit (α, ρ, ν) with β fixed to the OTM smile (k = ln K/F, iv). Returns
    dict(alpha, rho, nu, rmse_volpts) or None. `model(F, K, T, alpha, beta, rho, nu)`."""
    k, iv = np.asarray(k, float), np.asarray(iv, float)
    o = np.argsort(k)
    k, iv = k[o], iv[o]
    K = F * np.exp(k)
    atm = float(np.interp(0.0, k, iv))
    a0 = atm * F ** (1 - beta)

    def resid(p):
        return model(F, K, T, p[0] * a0, beta, p[1], p[2]) - iv

    best = None
    for rho0, nu0 in [(-0.5, 0.5), (-0.8, 1.5), (-0.3, 3.0), (-0.9, 4.0)]:
        r = least_squares(resid, [1.0, rho0, nu0], bounds=([0.2, -0.999, 1e-3], [5.0, 0.999, 30.0]),
                          loss="soft_l1", f_scale=0.01, x_scale="jac", max_nfev=400)
        if best is None or r.cost < best.cost:
            best = r
    a, rho, nu = best.x
    fit_iv = model(F, K, T, a * a0, beta, rho, nu)
    return {"alpha": float(a * a0), "rho": float(rho), "nu": float(nu),
            "rmse_volpts": float(np.sqrt(np.mean((fit_iv - iv) ** 2)) * 100), "n": len(k)}
