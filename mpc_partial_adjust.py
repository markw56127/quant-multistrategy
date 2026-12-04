"""
Cost-aware portfolio construction for the value+quality book: partial adjustment.

PRE-REGISTERED 2026-10-29, before any run. Not tuned afterwards.

Why: the buffered-membership rule (factor_model README, 2026-07) cut turnover 54%
but lost Sharpe to signal dilution (0.72 -> 0.51 dev). Value IC *rises* with
horizon (decays slowly), so the control-theoretic answer is to move only part of
the way to the aim portfolio each month (Garleanu-Pedersen: with a slow signal
the optimal policy is a partial trade toward the aim, not a hard band):

    w_t = (1 - g) * w_{t-1} + g * aim_t          aim_t = the usual quintile L/S weights

g = 1 reproduces the baseline. Names that left the point-in-time universe are
sold fully; each side is then rescaled to +1 / -1 so the book stays dollar-neutral
with gross 2. Costs identical to the baseline: 10 bps per unit one-way turnover,
1% annual borrow on the short book. Built from the cached signal_combiner panel
(monthly z-scores + forward returns), composite = mean(value, quality).

Upper bound on any gain: dev gross Sharpe 0.86 vs net 0.72 -> at most ~0.14.

Primary variant: g = 0.5.  (g = 0.25 reported as a secondary, not used for the verdict.)
Adopt iff ALL hold (mirrors the buffer rule):
  1. dev (<= 2024-12) net Sharpe >= baseline + 0.05
  2. OOS (2025+) net Sharpe >= baseline - 0.05
  3. dev one-way turnover falls >= 25%
Caveat in advance: OOS is ~18 months and is noise; the dev criterion carries the verdict.

Run: python mpc_partial_adjust.py   (needs pyarrow -> trading-model env)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "factor_model"))
from construction import long_short_weights  # noqa: E402

PANEL = ROOT / "signal_combiner" / "cache" / "panel.parquet"
TCOST, BORROW, QUANT, ANN = 0.001, 0.01, 0.20, 12
DEV_END = pd.Timestamp("2024-12-31")


def _rescale(w: pd.Series) -> pd.Series:
    w = w.copy()
    lo, sh = w[w > 0].sum(), -w[w < 0].sum()
    if lo > 0:
        w[w > 0] /= lo
    if sh > 0:
        w[w < 0] /= sh
    return w


def run(panel: pd.DataFrame, g: float) -> pd.DataFrame:
    prev = pd.Series(dtype=float)
    rows = []
    for d, grp in panel.groupby("date"):
        grp = grp.set_index("ticker")
        score = grp[["value", "quality"]].mean(axis=1)
        aim = long_short_weights(score, quantile=QUANT)
        if aim.empty:
            continue
        p = prev.reindex(aim.index).fillna(0.0)          # exits: names no longer in universe
        w = _rescale((1 - g) * p + g * aim) if len(prev) else aim
        idx = prev.index.union(w.index)
        to = (w.reindex(idx).fillna(0) - prev.reindex(idx).fillna(0)).abs().sum()
        gross_ret = float((w * grp["fwd_ret"].reindex(w.index).fillna(0)).sum())
        net = gross_ret - to * TCOST - BORROW / 12 * float(-w[w < 0].sum())
        rows.append((d, gross_ret, net, to))
        prev = w[w != 0]
    return pd.DataFrame(rows, columns=["date", "gross", "net", "turnover"]).set_index("date")


def sharpe(r: pd.Series) -> float:
    return r.mean() / r.std(ddof=1) * np.sqrt(ANN)


def summarise(res: pd.DataFrame, label: str) -> dict:
    dev, oos = res[res.index <= DEV_END], res[res.index > DEV_END]
    out = {"label": label, "dev_net": sharpe(dev["net"]), "dev_gross": sharpe(dev["gross"]),
           "oos_net": sharpe(oos["net"]), "to_dev": dev["turnover"].mean(), "n_oos": len(oos),
           "full_net": sharpe(res["net"])}
    print(f"  {label:<12} dev net {out['dev_net']:.2f} (gross {out['dev_gross']:.2f})  "
          f"OOS net {out['oos_net']:.2f} (n={out['n_oos']})  full net {out['full_net']:.2f}  "
          f"one-way turnover/mo (dev) {out['to_dev']:.3f}")
    return out


def main():
    panel = pd.read_parquet(PANEL)
    print(f"Panel: {panel['date'].nunique()} months, {panel['date'].min().date()} -> {panel['date'].max().date()}\n")
    base = summarise(run(panel, 1.0), "g=1 (base)")
    prim = summarise(run(panel, 0.5), "g=0.5")
    summarise(run(panel, 0.25), "g=0.25 (sec.)")

    checks = [
        ("dev net Sharpe >= base + 0.05", prim["dev_net"] >= base["dev_net"] + 0.05),
        ("OOS net Sharpe >= base - 0.05", prim["oos_net"] >= base["oos_net"] - 0.05),
        ("dev turnover down >= 25%", prim["to_dev"] <= 0.75 * base["to_dev"]),
    ]
    print("\n== Verdict (g = 0.5) ==")
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    print(f"  OVERALL: {'ADOPT' if all(ok for _, ok in checks) else 'NOT ADOPTED'}")


if __name__ == "__main__":
    main()
