"""Known-answer tests for sabr.py."""

import numpy as np

from sabr import hagan_black, hagan_normal_b0, fit_sabr, z_over_x


def test_z_over_x_limits():
    assert np.allclose(z_over_x([0.0], 0.3), 1.0)
    z = np.array([1e-6, -1e-6])
    assert np.allclose(z_over_x(z, -0.6), 1 + 0.3 * z, atol=1e-9)          # 1 − ρz/2
    assert abs(z_over_x([1e-7 * 1.01], -0.6)[0] - z_over_x([0.99e-7], -0.6)[0]) < 1e-7   # continuous at the switch


def test_zero_volvol_is_cev():
    """ν → 0: SABR is a CEV diffusion; for β = 1 it is Black–Scholes, so the smile is flat at α."""
    K = np.linspace(80, 120, 9)
    assert np.allclose(hagan_black(100.0, K, 0.5, 0.2, 1.0, -0.4, 1e-9), 0.2, atol=1e-7)


def test_atm_limit_matches_hagan_closed_form():
    F, T, a, b, r, n = 100.0, 0.5, 0.25, 0.5, -0.3, 0.6
    atm = a / F ** (1 - b) * (1 + ((1 - b) ** 2 / 24 * a ** 2 / F ** (2 - 2 * b)
                                   + 0.25 * r * b * n * a / F ** (1 - b) + (2 - 3 * r ** 2) / 24 * n ** 2) * T)
    assert abs(float(hagan_black(F, F, T, a, b, r, n)) - atm) < 1e-12


def test_normal_formula_flat_when_volvol_zero():
    K = np.linspace(7000, 8500, 7)
    assert np.allclose(hagan_normal_b0(7800.0, K, 0.1, 1200.0, -0.7, 1e-9), 1200.0, atol=1e-5)


def test_fit_recovers_parameters_from_own_smile():
    F, T = 7800.0, 0.2
    true = (1100.0, 0.0, -0.7, 1.4)                       # α, β = 0, ρ, ν
    k = np.linspace(-0.15, 0.08, 40)
    iv = hagan_black(F, F * np.exp(k), T, true[0], 0.0, true[2], true[3])
    f = fit_sabr(k, iv, F, T, beta=0.0)
    assert f["rmse_volpts"] < 1e-6
    assert abs(f["alpha"] / true[0] - 1) < 1e-4 and abs(f["rho"] - true[2]) < 1e-4 and abs(f["nu"] - true[3]) < 1e-3


def test_fit_is_robust_to_one_stale_quote():
    F, T = 7800.0, 0.2
    k = np.linspace(-0.15, 0.08, 40)
    iv = hagan_black(F, F * np.exp(k), T, 1100.0, 0.0, -0.7, 1.4)
    bad = iv.copy()
    bad[20] += 0.05                                       # one 5-vol-point outlier
    f = fit_sabr(k, bad, F, T, beta=0.0)
    assert abs(f["rho"] + 0.7) < 0.05 and abs(f["nu"] - 1.4) < 0.25


def test_density_check_on_uniform_strikes_recovers_lognormal_density():
    """The Black call curve has d²C/dK² = φ(d₂)/(Kσ√T). A uniform-strike second difference must
    reproduce it and stay positive; a log-spaced grid with the same formula does not (the bug)."""
    from scipy.stats import norm
    from sabr_exact_study import second_difference, black_call
    F, T, vol = 7800.0, 0.25, 0.2
    K = np.linspace(0.7 * F, 1.3 * F, 601)
    d = second_difference(black_call(F, K, T, vol), K)
    d2 = (np.log(F / K[1:-1]) - 0.5 * vol ** 2 * T) / (vol * np.sqrt(T))
    assert np.allclose(d, norm.pdf(d2) / (K[1:-1] * vol * np.sqrt(T)), rtol=2e-3, atol=1e-9) and d.min() > 0
    Kl = F * np.exp(np.linspace(np.log(0.7), np.log(1.3), 601))                       # log-spaced: wrong formula
    bad = (lambda C, K_: (C[2:] - 2 * C[1:-1] + C[:-2]) / ((K_[2:] - K_[:-2]) / 2) ** 2)(black_call(F, Kl, T, vol), Kl)
    assert bad.min() < 0                                                               # reproduces the false negative density
