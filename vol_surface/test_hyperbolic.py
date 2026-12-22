"""Verification of the exact SABR(β = 0) machinery: each test has an independent right answer."""

import numpy as np

from hyperbolic import heat_kernel, heat_kernel_mehler_fock, terminal_distribution, call_prices, exact_smiles, \
    bachelier_call, normal_implied_vol


def test_heat_kernel_is_normalized():
    for t in (0.02, 0.1, 0.5, 2.0):
        r = np.linspace(1e-4, 2 * t + 2 * np.sqrt(t * t + 40 * t), 6000)
        mass = np.trapz(heat_kernel(r, t) * 2 * np.pi * np.sinh(r), r)
        assert abs(mass - 1) < 2e-5, (t, mass)


def test_mckean_matches_mehler_fock_spectral_integral():
    """Two independent exact formulas: closed form vs conical-function (₂F₁) spectral integral."""
    for t, r in [(0.05, 0.05), (0.05, 0.4), (0.3, 1.2), (0.3, 3.0), (1.0, 2.0)]:
        a, b = float(heat_kernel([r], t)[0]), heat_kernel_mehler_fock(r, t)
        assert abs(a / b - 1) < 1e-6, (t, r, a, b)


def test_kernel_solves_the_heat_equation_on_h2():
    """∂_t K = K_rr + coth(r) K_r (the radial Laplacian on H²), by central differences."""
    r0, t0, h, ht = 0.8, 0.2, 1e-3, 1e-4
    K = lambda r, t: heat_kernel([r], t)[0]                                      # noqa: E731
    dt = (K(r0, t0 + ht) - K(r0, t0 - ht)) / (2 * ht)
    kr = (K(r0 + h, t0) - K(r0 - h, t0)) / (2 * h)
    krr = (K(r0 + h, t0) - 2 * K(r0, t0) + K(r0 - h, t0)) / h ** 2
    assert abs(dt / (krr + kr / np.tanh(r0)) - 1) < 1e-4


def test_short_time_asymptotics_varadhan():
    """K_t(r) ≈ (4πt)^{-1} (r / sinh r)^{1/2} e^{−r²/4t}  as t → 0 (leading term; Varadhan / Hagan)."""
    r = 0.7
    for t, tol in [(0.01, 0.02), (0.002, 0.004)]:
        lead = (4 * np.pi * t) ** -1 * np.sqrt(r / np.sinh(r)) * np.exp(-r * r / (4 * t))
        assert abs(heat_kernel([r], t)[0] / lead - 1) < tol, t


def test_exact_moments_of_terminal_law():
    """Mass 1; E[F_T] = F₀ (martingale); E[(F_T − F₀)²] = α²(e^{ν²T} − 1)/ν², exactly."""
    F0, alpha, rho, nu, T = 100.0, 20.0, -0.6, 1.2, 0.5
    F, W = terminal_distribution(F0, alpha, rho, nu, T)
    assert abs(W.sum() - 1) < 1e-5
    assert abs((W * F).sum() / F0 - 1) < 1e-6
    var = (W * (F - F0) ** 2).sum()
    assert abs(var / (alpha ** 2 * (np.exp(nu ** 2 * T) - 1) / nu ** 2) - 1) < 1e-4, var


def test_tiny_volvol_matches_hagan_expansion():
    """As ν → 0, Hagan's expansion is exact: the exact normal vols must match it to O(ν²).
    (Not flat Bachelier: the O(ν) skew is real, 0.17% in vol at k = −0.15 for ν = 0.01.)"""
    from sabr import hagan_normal_b0
    F0, alpha, rho, nu, T = 100.0, 20.0, -0.5, 0.01, 0.25
    k = np.array([-0.15, -0.05, 0.0, 0.05])
    vn, _ = exact_smiles(F0, alpha, rho, nu, T, k)
    assert np.allclose(vn, hagan_normal_b0(F0, F0 * np.exp(k), T, alpha, rho, nu), rtol=5e-6)
    assert abs(vn[0] / alpha - 1) > 1e-3                      # the skew is really there


def test_agrees_with_monte_carlo_of_the_sde():
    """Independent of all geometry: simulate σ exactly (lognormal), then F | σ-path is normal."""
    F0, alpha, rho, nu, T = 100.0, 20.0, -0.6, 1.2, 0.5
    K = np.array([80.0, 100.0, 125.0])
    rng = np.random.default_rng(7)
    n_steps, dt = 200, T / 200
    tot = np.zeros(3)
    tot2 = np.zeros(3)
    N = 0
    for _ in range(8):
        n = 500_000
        dW = rng.standard_normal((n, n_steps)) * np.sqrt(dt)
        logs = np.cumsum(nu * dW - 0.5 * nu ** 2 * dt, axis=1)
        sig = alpha * np.exp(np.concatenate([np.zeros((n, 1)), logs], axis=1))
        iv = (0.5 * (sig[:, :-1] ** 2 + sig[:, 1:] ** 2) * dt).sum(axis=1)         # ∫σ² dt (trapezoid)
        FT = F0 + rho / nu * (sig[:, -1] - alpha) + np.sqrt(1 - rho ** 2) * np.sqrt(iv) * rng.standard_normal(n)
        pay = np.maximum(FT[:, None] - K[None, :], 0.0)
        tot += pay.sum(axis=0)
        tot2 += (pay ** 2).sum(axis=0)
        N += n
    mc = tot / N
    se = np.sqrt(tot2 / N - mc ** 2) / np.sqrt(N)
    exact = call_prices(F0, alpha, rho, nu, T, K)
    assert np.all(np.abs(exact - mc) < 4 * se + 0.005), (exact, mc, se)


def test_quadrature_converged():
    """Default grid vs a much finer one, on SPX-like parameters: < 1e-5 relative in normal vol."""
    F0, alpha, rho, nu, T = 7800.0, 1100.0, -0.8, 2.0, 0.1
    k = np.array([-0.12, -0.05, 0.0, 0.04])
    a, _ = exact_smiles(F0, alpha, rho, nu, T, k)
    b, _ = exact_smiles(F0, alpha, rho, nu, T, k, n_r=480, n_theta=12288)
    assert np.max(np.abs(a / b - 1)) < 1e-5, np.abs(a / b - 1)
