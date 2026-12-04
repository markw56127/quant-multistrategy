"""
How much do we actually know about the sleeve Sharpes?

Descriptive, no tuning. Uses the same monthly net streams as
combine_strategies.py. For each sleeve and the risk-parity book:
  - Lo (2002) analytic 95% CI (iid; autocorrelation-adjusted at 3 lags)
  - stationary block bootstrap (mean block 6 months, 10,000 draws) 95% CI
  - P(Sharpe <= 0) from the bootstrap
Paired test: does risk-parity(factor_vq, pead) beat factor_vq alone?
(same bootstrap indices for both, so the difference is paired).
Also: months needed for the point Sharpe to be distinguishable from 0 at 95%.

Run: python sharpe_uncertainty.py
"""

import numpy as np
import pandas as pd

from combine_strategies import ANNUALISE, STRATS, net_monthly_returns

rng = np.random.default_rng(0)
N_BOOT, MEAN_BLOCK, MIN_OBS = 10_000, 6, 12


def sharpe(r: np.ndarray) -> float:
    s = r.std(ddof=1)
    return r.mean() / s * np.sqrt(ANNUALISE) if s > 0 else 0.0


def lo_ci(r: np.ndarray, q: int = 3) -> tuple[float, float]:
    """Lo (2002) Sharpe CI with Newey-West-style autocorrelation correction."""
    n = len(r)
    sr = r.mean() / r.std(ddof=1)               # monthly
    z = (r - r.mean()) / r.std(ddof=1)
    eta = 1 + 2 * sum((1 - k / (q + 1)) * np.mean(z[k:] * z[:-k]) for k in range(1, q + 1))
    se = np.sqrt(max(eta, 1e-6) * (1 + 0.5 * sr**2) / n) * np.sqrt(ANNUALISE)
    s = sr * np.sqrt(ANNUALISE)
    return s - 1.96 * se, s + 1.96 * se


def stationary_idx(n: int) -> np.ndarray:
    """Politis-Romano stationary bootstrap index path of length n."""
    p = 1.0 / MEAN_BLOCK
    idx = np.empty(n, dtype=int)
    idx[0] = rng.integers(n)
    for t in range(1, n):
        idx[t] = rng.integers(n) if rng.random() < p else (idx[t - 1] + 1) % n
    return idx


def rp_stream(panel: pd.DataFrame) -> pd.Series:
    vol = panel.expanding(min_periods=MIN_OBS).std().shift(1)
    inv = 1.0 / vol
    w = inv.div(inv.sum(axis=1), axis=0).fillna(1.0 / panel.shape[1])
    return (panel * w).sum(axis=1)


def main():
    panel = pd.DataFrame({k: net_monthly_returns(p) for k, p in STRATS.items()}).dropna()
    streams = {**{k: panel[k] for k in panel.columns}, "risk-parity": rp_stream(panel)}
    n = len(panel)
    print(f"Months: {n}  ({panel.index[0].date()} -> {panel.index[-1].date()})\n")

    idxs = [stationary_idx(n) for _ in range(N_BOOT)]

    print(f"{'stream':<12}{'Sharpe':>8}   {'Lo 95% CI':<16}{'boot 95% CI':<18}{'P(S<=0)':>8}{'months for 95%':>16}")
    boot = {}
    for name, s in streams.items():
        r = s.to_numpy()
        b = np.array([sharpe(r[i]) for i in idxs])
        boot[name] = b
        lo, hi = lo_ci(r)
        s0 = sharpe(r)
        # months so that s0 * sqrt(T/12) / sqrt(1 + s0^2/24)... use z=1.96 on the iid SE
        need = (1.96 ** 2) * (1 + 0.5 * (s0 / np.sqrt(ANNUALISE)) ** 2) * ANNUALISE / s0**2 if s0 > 0 else np.inf
        print(f"{name:<12}{s0:>8.2f}   [{lo:>5.2f}, {hi:>5.2f}]   "
              f"[{np.percentile(b, 2.5):>5.2f}, {np.percentile(b, 97.5):>5.2f}]   "
              f"{np.mean(b <= 0):>8.3f}{need:>16.0f}")

    # Paired: risk-parity vs factor_vq alone
    rp, fv = streams["risk-parity"].to_numpy(), streams["factor_vq"].to_numpy()
    d = np.array([sharpe(rp[i]) - sharpe(fv[i]) for i in idxs])
    print(f"\nPaired: Sharpe(risk-parity) - Sharpe(factor_vq): point {sharpe(rp) - sharpe(fv):+.2f}, "
          f"95% CI [{np.percentile(d, 2.5):+.2f}, {np.percentile(d, 97.5):+.2f}], "
          f"P(diff <= 0) = {np.mean(d <= 0):.3f}")

    # Does pead on its own add anything? alpha of pead on factor_vq (OLS)
    x, y = panel["factor_vq"].to_numpy(), panel["pead"].to_numpy()
    X = np.column_stack([np.ones(n), x])
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    al = np.array([np.linalg.lstsq(X[i], y[i], rcond=None)[0][0] for i in idxs[:2000]])
    print(f"pead alpha vs factor_vq: {coef[0] * ANNUALISE:+.2%}/yr, beta {coef[1]:+.2f}, "
          f"boot 95% CI [{np.percentile(al, 2.5) * ANNUALISE:+.2%}, {np.percentile(al, 97.5) * ANNUALISE:+.2%}]")


if __name__ == "__main__":
    main()
