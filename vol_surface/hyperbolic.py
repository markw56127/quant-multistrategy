"""
Exact SABR (β = 0) on the hyperbolic plane.

With β = 0, dF = σ dW₁, dσ = νσ dW₂, d⟨W₁, W₂⟩ = ρ dt, the generator is

    L = ½σ²[∂_F² + 2ρν ∂_F∂_σ + ν² ∂_σ²]  =  (ν²/2) Δ_H

in the coordinates (x, y) = ((νF − ρσ)/√(1 − ρ²), σ), where Δ_H = y²(∂_x² + ∂_y²) is the
Laplacian of the Poincaré upper half-plane (curvature −1). [Shear u = F − ρσ/ν removes the
cross term: ∂_F² + 2ρν∂_F∂_σ + ν²∂_σ² = (1 − ρ²)∂_u² + ν²∂_σ².] So (F_T, σ_T) is Brownian motion on
H² run for heat time t = ν²T/2, started at p₀ = ((νF₀ − ρα)/√(1−ρ²), α), and its transition
density w.r.t. hyperbolic area is the radial heat kernel K_t(d(p₀, p)).

Heat kernel of ∂_t u = Δ_H u on H², two exact representations:

  McKean (1970):      K_t(r) = √2 e^{−t/4} (4πt)^{−3/2} ∫_r^∞ s e^{−s²/4t} / √(cosh s − cosh r) ds
  Mehler–Fock:        K_t(r) = (1/2π) ∫₀^∞ e^{−t(λ² + 1/4)} P_{−1/2+iλ}(cosh r) λ tanh(πλ) dλ,
                      P_{−1/2+iλ}(cosh r) = ₂F₁(½ + iλ, ½ − iλ; 1; −sinh²(r/2))   (conical function)

Prices are integrals over geodesic polar coordinates (r, θ) about p₀, in which the area element
is sinh r dr dθ and the kernel depends on r only:
    E[g(F_T)] = ∫₀^∞ K_t(r) sinh r  ∫₀^{2π} g(F(r, θ)) dθ dr,
    y = α/(cosh r − sinh r cos θ),  x = x₀ + α sinh r sin θ/(cosh r − sinh r cos θ).
"""

import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq

from surface import implied_vol


# ─────────────────────────────────────────────────────────── heat kernel

def _sinhc(x):
    return np.where(np.abs(x) < 1e-6, 1 + x * x / 6, np.sinh(x) / np.where(x == 0, 1, x))


def heat_kernel(r, t, nq=200):
    """McKean's formula by Gauss–Legendre in u, with s = r + u² (removes the inverse-square-root
    edge singularity): cosh s − cosh r = 2 sinh(r + δ/2) sinh(δ/2), δ = u², so
        ∫ = ∫₀^{u_max} 2 s e^{−(s² − r²)/4t} / √( sinh(r + δ/2) · sinhc(δ/2) ) du.
    r is clamped at 1e-4 (K is smooth and even in r)."""
    r = np.maximum(np.atleast_1d(np.asarray(r, float)), 1e-4)
    x, w = np.polynomial.legendre.leggauss(nq)
    x, w = 0.5 * (x + 1), 0.5 * w
    dmax = np.sqrt(r ** 2 + 240.0 * t) - r                 # e^{−(s²−r²)/4t} ≈ e^{−60} beyond
    u = np.sqrt(dmax)[:, None] * x[None, :]
    d = u ** 2
    s = r[:, None] + d
    f = 2 * s * np.exp(-(s ** 2 - r[:, None] ** 2) / (4 * t)) / np.sqrt(np.sinh(r[:, None] + d / 2) * _sinhc(d / 2))
    integral = (f * w[None, :]).sum(axis=1) * np.sqrt(dmax)
    return np.sqrt(2) * np.exp(-t / 4) / (4 * np.pi * t) ** 1.5 * np.exp(-r ** 2 / (4 * t)) * integral


def heat_kernel_mehler_fock(r, t, dps=20):
    """Spectral representation via mpmath (slow; used to cross-check heat_kernel)."""
    import mpmath as mp
    mp.mp.dps = dps
    z = -mp.sinh(mp.mpf(r) / 2) ** 2

    def integrand(lam):
        return mp.e ** (-t * (lam ** 2 + mp.mpf(1) / 4)) * mp.re(mp.hyp2f1(0.5 + 1j * lam, 0.5 - 1j * lam, 1, z)) \
            * lam * mp.tanh(mp.pi * lam)

    lam_max = mp.sqrt(60 / t)
    return float(mp.quad(integrand, mp.linspace(0, lam_max, 12)) / (2 * mp.pi))


# ─────────────────────────────────────────────────────────── exact SABR(β = 0) prices

def terminal_distribution(F0, alpha, rho, nu, T, n_r=360, n_theta=3072):
    """Quadrature nodes of the exact law of F_T: returns (F values, weights summing to 1)."""
    t = nu ** 2 * T / 2
    r_max = 2 * t + 2 * np.sqrt(t * t + 32 * t)             # K_t(r) sinh r < 1e-14 beyond
    xg, wg = np.polynomial.legendre.leggauss(n_r)
    r = 0.5 * r_max * (xg + 1)
    wr = 0.5 * r_max * wg
    Kr = heat_kernel(r, t)
    th = 2 * np.pi * (np.arange(n_theta) + 0.5) / n_theta
    c, s = np.cosh(r)[:, None], np.sinh(r)[:, None]
    D = c - s * np.cos(th)[None, :]
    sq = np.sqrt(1 - rho ** 2)
    x0 = (nu * F0 - rho * alpha) / sq
    x = x0 + alpha * s * np.sin(th)[None, :] / D
    y = alpha / D
    F = (x * sq + rho * y) / nu
    W = (wr * Kr * np.sinh(r))[:, None] * (2 * np.pi / n_theta) * np.ones((1, n_theta))
    return F.ravel(), W.ravel()


def call_prices(F0, alpha, rho, nu, T, strikes, **kw):
    """Undiscounted E[(F_T − K)⁺] for all strikes at once (sort + cumulative sums)."""
    F, W = terminal_distribution(F0, alpha, rho, nu, T, **kw)
    o = np.argsort(F)
    F, W = F[o], W[o]
    s0 = np.append(np.cumsum(W[::-1])[::-1], 0.0)            # mass at or above each index
    s1 = np.append(np.cumsum((W * F)[::-1])[::-1], 0.0)
    idx = np.searchsorted(F, np.asarray(strikes, float))
    K = np.asarray(strikes, float)
    return s1[idx] - K * s0[idx]


# ─────────────────────────────────────────────────────────── implied vols

def bachelier_call(F, K, T, sig):
    d = (F - K) / (sig * np.sqrt(T))
    return (F - K) * norm.cdf(d) + sig * np.sqrt(T) * norm.pdf(d)


def normal_implied_vol(price, F, K, T):
    intrinsic = max(F - K, 0.0)
    if price <= intrinsic * (1 + 1e-13) + 1e-14 * F:
        return np.nan
    try:
        return brentq(lambda s: bachelier_call(F, K, T, s) - price, 1e-9 * F, 10 * F, xtol=1e-12 * F)
    except ValueError:
        return np.nan


def exact_smiles(F0, alpha, rho, nu, T, k, **kw):
    """Exact SABR(β = 0) smile at log-moneyness k: (normal vols, Black vols), from OTM prices."""
    K = F0 * np.exp(np.asarray(k, float))
    C = call_prices(F0, alpha, rho, nu, T, K, **kw)
    otm = np.where(K >= F0, C, C - (F0 - K))                 # OTM puts by parity
    vn = np.array([normal_implied_vol(p, F0, kk, T) if kk >= F0 else normal_implied_vol(p + (F0 - kk), F0, kk, T)
                   for p, kk in zip(otm, K)])
    vb = np.array([implied_vol(p, F0, kk, T, 1.0, kk >= F0) for p, kk in zip(otm, K)])
    return vn, vb
