"""Known-answer tests for geometry.py."""

import numpy as np
import pandas as pd
from scipy.stats import norm

from geometry import svi_derivs, density, local_variance, bbf_check
from surface import svi_w

P = (0.004, 0.08, -0.6, 0.02, 0.15)


def _slices(params_by_T, kmin=-0.3, kmax=0.3):
    return pd.DataFrame([{"T": T, "a": a, "b": b, "rho": r, "m": m, "s": s, "kmin": kmin, "kmax": kmax}
                         for T, (a, b, r, m, s) in params_by_T])


def test_svi_derivatives_match_finite_differences():
    k, h = np.linspace(-0.4, 0.3, 15), 1e-5
    w, w1, w2 = svi_derivs(k, *P)
    assert np.allclose(w1, (svi_w(k + h, *P) - svi_w(k - h, *P)) / (2 * h), atol=1e-7)
    assert np.allclose(w2, (svi_w(k + h, *P) - 2 * svi_w(k, *P) + svi_w(k - h, *P)) / h ** 2, atol=1e-4)


def test_density_is_breeden_litzenberger():
    """q(k) must equal F · ∂²C/∂K² · K (density of k = ln K/F) from undiscounted Black prices."""
    F, T = 1.0, 0.25
    def call(K):
        w = svi_w(np.log(K / F), *P)
        d1 = (np.log(F / K) + w / 2) / np.sqrt(w)
        return F * norm.cdf(d1) - K * norm.cdf(d1 - np.sqrt(w))
    k = np.linspace(-0.3, 0.2, 11)
    K, h = F * np.exp(k), 1e-4
    bl = (call(K + h) - 2 * call(K) + call(K - h)) / h ** 2 * K
    assert np.allclose(density(k, P), bl, rtol=2e-3, atol=1e-4)
    kk = np.linspace(-2.5, 2.5, 20001)
    assert abs(np.trapz(density(kk, P), kk) - 1) < 1e-3                # integrates to 1


def test_flat_surface_local_vol_equals_implied():
    sig = 0.2
    e = _slices([(T, (sig ** 2 * T, 0.0, 0.0, 0.0, 0.1)) for T in (0.05, 0.10, 0.15)])
    v, _ = local_variance(np.linspace(-0.2, 0.2, 9), e, 1)
    assert np.allclose(np.sqrt(v), sig, atol=1e-10)
    r = bbf_check(e, 1)
    assert r["bbf_rmse_volpts"] < 1e-8                                      # geodesic formula exact


def test_term_structure_only_gives_forward_variance():
    theta = lambda T: 0.02 * T + 0.3 * T ** 2                               # noqa: E731
    Ts = (0.10, 0.12, 0.14)
    e = _slices([(T, (theta(T), 0.0, 0.0, 0.0, 0.1)) for T in Ts])
    v, _ = local_variance(np.array([0.0]), e, 1)
    assert abs(v[0] - (0.02 + 0.6 * 0.12)) < 1e-10                          # σ_loc² = θ'(T) (exact for a quadratic)
