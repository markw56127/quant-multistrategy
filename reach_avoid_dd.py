"""
Drawdown-safety layer on the combined book (reach-avoid framing).

PRE-REGISTERED 2026-10-29, before any run. Not tuned afterwards.

Idea: treat max-drawdown as an "avoid set" and size leverage so the book can
never leave the safe set under a worst-case (adversarial) monthly return.

State  x_t = W_t / peak_t  (1 = at high; drawdown = 1 - x).
Control u_t = leverage on the unlevered risk-parity stream, 0 <= u <= u_vt.
Disturbance: monthly loss on the unlevered stream bounded by L_t, taken as the
worst monthly loss seen so far (expanding, past-only, min 12 obs) -- this is
the "adversary", a bounded disturbance, not a learned agent.

Safe set (1-D, so the HJ safety value function has a closed form):
    x * (1 - u*L) >= 1 - Dmax   <=>   u <= (1 - (1-Dmax)/x) / L
which is CPPI with a drawdown floor. In one dimension with a bounded
disturbance, reachability reduces to this; no PDE solver is needed.

Applied on top of rp+voltarget (the levered book, maxDD -15.1%). On the
unlevered book (maxDD -7.8%) a 10% cap never binds.

Pre-registered bar (primary Dmax = 10%), ALL must hold:
  1. realised maxDD <= 10%
  2. Sharpe >= baseline Sharpe - 0.10
  3. Calmar (CAGR/|maxDD|) >= baseline Calmar
  4. total return >= static-scaled control at equal maxDD (the control scales
     the baseline by a constant c so its maxDD matches the layer's). If the
     dynamic layer cannot beat a constant haircut, it adds nothing.
Secondary Dmax = 7.5% is reported, not used for the verdict.

Caveat stated in advance: 125 months, essentially one drawdown episode. A pass
is weak evidence; a fail is informative.

Run: python reach_avoid_dd.py
"""

import numpy as np
import pandas as pd

from combine_strategies import ANNUALISE, STRATS, net_monthly_returns

MIN_OBS = 12
TARGET_VOL = 0.08
MAX_LEV = 2.0


def build_base() -> tuple[pd.Series, pd.Series]:
    """Unlevered risk-parity stream and vol-target leverage (as combine_strategies)."""
    panel = pd.DataFrame({k: net_monthly_returns(p) for k, p in STRATS.items()}).dropna()
    vol_hist = panel.expanding(min_periods=MIN_OBS).std().shift(1)
    inv = 1.0 / vol_hist
    w = inv.div(inv.sum(axis=1), axis=0).fillna(1.0 / panel.shape[1])
    rp = (panel * w).sum(axis=1)
    realised = rp.expanding(min_periods=MIN_OBS).std().shift(1) * np.sqrt(ANNUALISE)
    lev = (TARGET_VOL / realised).clip(upper=MAX_LEV).fillna(1.0)
    return rp, lev


def apply_layer(rp: pd.Series, lev: pd.Series, dmax: float) -> tuple[pd.Series, pd.Series]:
    """Return (layered returns, leverage actually used)."""
    # L_t: worst loss on the unlevered stream observed BEFORE month t.
    L = (-rp.cummin()).clip(lower=0).shift(1)
    out, used = [], []
    wealth, peak = 1.0, 1.0
    for t in rp.index:
        u = lev[t]
        if not np.isnan(L[t]) and L[t] > 0 and (rp.index.get_loc(t) >= MIN_OBS):
            x = wealth / peak
            u_safe = max(0.0, (1.0 - (1.0 - dmax) / x) / L[t])
            u = min(u, u_safe)
        r = u * rp[t]
        wealth *= 1 + r
        peak = max(peak, wealth)
        out.append(r)
        used.append(u)
    return pd.Series(out, index=rp.index), pd.Series(used, index=rp.index)


def metrics(r: pd.Series) -> dict:
    eq = (1 + r).cumprod()
    dd = (eq / eq.cummax() - 1).min()
    years = len(r) / ANNUALISE
    cagr = eq.iloc[-1] ** (1 / years) - 1
    sharpe = r.mean() / r.std() * np.sqrt(ANNUALISE)
    return {"total": eq.iloc[-1] - 1, "cagr": cagr, "sharpe": sharpe,
            "maxdd": dd, "calmar": cagr / abs(dd) if dd < 0 else np.inf}


def static_control(base: pd.Series, target_dd: float) -> tuple[pd.Series, float]:
    """Scale the baseline by a constant c in (0,1] so its maxDD equals target_dd."""
    lo, hi = 0.0, 1.0
    for _ in range(60):
        c = (lo + hi) / 2
        if abs(metrics(base * c)["maxdd"]) > abs(target_dd):
            hi = c
        else:
            lo = c
    return base * lo, lo


def fmt(name: str, m: dict) -> str:
    return (f"  {name:<22} total={m['total']:>+7.1%}  CAGR={m['cagr']:>+6.2%}  "
            f"Sharpe={m['sharpe']:.2f}  maxDD={m['maxdd']:+.1%}  Calmar={m['calmar']:.2f}")


def main():
    rp, lev = build_base()
    base = rp * lev
    mb = metrics(base)
    print(f"Months: {len(rp)}  ({rp.index[0].date()} -> {rp.index[-1].date()})\n")
    print(fmt("baseline rp+voltarget", mb))
    print(fmt("unlevered risk-parity", metrics(rp)))

    verdict = {}
    for dmax in (0.10, 0.075):
        r, used = apply_layer(rp, lev, dmax)
        m = metrics(r)
        ctrl, c = static_control(base, m["maxdd"])
        mc = metrics(ctrl)
        cut = int((used < lev - 1e-9).sum())
        print(f"\n-- Dmax = {dmax:.1%} --")
        print(fmt("reach-avoid layer", m))
        print(fmt(f"static control c={c:.2f}", mc))
        print(f"  months leverage was cut: {cut}/{len(rp)}   "
              f"mean lev {used.mean():.2f} vs baseline {lev.mean():.2f}   "
              f"breach (maxDD beyond Dmax): {abs(m['maxdd']) > dmax}")
        verdict[dmax] = [
            ("maxDD <= Dmax", abs(m["maxdd"]) <= dmax),
            ("Sharpe >= base-0.10", m["sharpe"] >= mb["sharpe"] - 0.10),
            ("Calmar >= base", m["calmar"] >= mb["calmar"]),
            ("total >= static control", m["total"] >= mc["total"]),
        ]

    print("\n== Verdict (primary Dmax = 10%) ==")
    for name, ok in verdict[0.10]:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    print(f"  OVERALL: {'PASS' if all(ok for _, ok in verdict[0.10]) else 'FAIL'}")


if __name__ == "__main__":
    main()
