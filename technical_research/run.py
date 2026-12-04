"""
technical_research driver.

    python run.py                 # full study
    python run.py --rebuild       # refetch OHLCV and rebuild the panel
    python run.py --stage redundancy   # stop after the redundancy analysis

Stages, in order:
    1. panel        build the survivorship-free indicator panel
    2. redundancy   how many INDEPENDENT signals are in here? (Problem A)
    3. ic           IC per cluster, NW-corrected, BH at cluster level, dev/OOS
    4. orthogonal   what does each family add BEYOND the ones ahead of it?
    5. score        the composite, net of costs, + the NVDA case study
    6. conditional  do the surviving signals work only in certain regimes?

The stage order is not arbitrary. Redundancy runs BEFORE any IC is computed so
that the multiple-testing correction uses the true effective N rather than the
nominal indicator count — deciding how many tests you ran after seeing which
ones worked is the oldest way to fool yourself in this business.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import _console  # noqa: F401  -- forces UTF-8 stdout; see module docstring

import ic_study  # noqa: E402
import orthogonalize  # noqa: E402
import redundancy  # noqa: E402
import score as score_mod  # noqa: E402
from data_ohlcv import fetch_market_context  # noqa: E402
from panel import build_panel, indicator_columns, load_config  # noqa: E402

STAGES = ["panel", "redundancy", "ic", "orthogonal", "score", "conditional"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true",
                    help="refetch OHLCV and rebuild the panel")
    ap.add_argument("--stage", choices=STAGES, default="conditional",
                    help="run through this stage and stop")
    args = ap.parse_args()

    cfg = load_config()
    stop = STAGES.index(args.stage)

    print(f"\n{'#' * 78}")
    print(f"# technical_research — indicator information audit")
    print(f"# universe: survivorship-free S&P 500, PIT membership")
    print(f"# dev: {cfg['data']['start_date']} -> {cfg['oos_start']}   "
          f"TRUE OOS: {cfg['oos_start']} → {cfg['data']['end_date']}")
    print(f"# bars pre-registered in config.yaml, unedited since first run")
    print(f"{'#' * 78}")

    # ── 1. panel ──────────────────────────────────────────────────────────
    panel = build_panel(rebuild=args.rebuild)
    panel["date"] = pd.to_datetime(panel["date"])
    cols = indicator_columns(panel, cfg, relative=cfg["relative"]["enabled"])
    logger.info(f"Panel ready: {len(panel):,} rows, {len(cols)} indicator columns")
    if stop == 0:
        return

    # ── 2. redundancy (Problem A) ─────────────────────────────────────────
    red = redundancy.report(panel, cols, cfg)
    if not red["canary_ok"]:
        logger.error("Canary failed — aborting. Downstream numbers would be "
                     "meaningless.")
        sys.exit(1)
    clusters = red["clusters"]
    if stop == 1:
        return

    # ── 3. IC study ───────────────────────────────────────────────────────
    ic_results = ic_study.report(panel, cols, clusters, cfg)
    if stop == 2:
        return

    # ── 4. orthogonalisation (Problem B) ──────────────────────────────────
    h = cfg["targets"]["horizons"][1]          # the middle horizon, ~1 month
    nw = int(np.ceil(h / cfg["panel"]["sample_every"]))
    for target in [f"fwd_ret_vn_{h}", f"fwd_vol_{h}"]:
        if target in panel.columns:
            orthogonalize.report(panel, cfg, target, nw)
    if stop == 3:
        return

    # ── 5. score + case study ─────────────────────────────────────────────
    score_mod.report(panel, clusters, ic_results, cfg)
    if stop == 4:
        return

    # ── 6. regime conditioning ────────────────────────────────────────────
    if cfg["conditioning"]["enabled"]:
        print(f"\n{'=' * 78}")
        print("REGIME CONDITIONING — do the signals work only in some states?")
        print(f"{'=' * 78}")
        print("\n  If the panel holds only a couple of independent signals, the")
        print("  remaining upside is knowing WHEN they work — not hunting a")
        print("  collinear third. Bar is higher here "
              f"(|t| >= {cfg['bars']['conditional']['dev_ic_t_min']}): slicing")
        print("  by state multiplies the test count.")

        ctx = fetch_market_context(cfg["data"]["start_date"],
                                   cfg["data"]["end_date"],
                                   cache_dir=str(HERE / cfg["data"]["cache_dir"]))
        cond_panel = ic_study.add_market_states(panel, ctx)

        target = f"fwd_ret_vn_{h}"
        comps = ic_study.cluster_composites(panel, clusters)
        for c in [x for x in comps.columns if x.startswith("c")]:
            cond_panel[c] = comps[c].values

        bar = cfg["bars"]["conditional"]["dev_ic_t_min"]
        dev = cond_panel[cond_panel["date"] < cfg["oos_start"]]
        for state_col in ["state_vol", "state_trend"]:
            print(f"\n  -- by {state_col} --")
            for c in [x for x in comps.columns if x.startswith("c")]:
                tbl = ic_study.conditional_ic(dev, c, target, state_col, nw)
                if tbl.empty:
                    continue
                spread = tbl["mean_ic"].max() - tbl["mean_ic"].min()
                flag = "*" if (tbl["nw_t"].abs() >= bar).any() else " "
                cells = "  ".join(
                    f"{r['state']}: {r['mean_ic']:+.4f} (t{r['nw_t']:+.1f})"
                    for _, r in tbl.iterrows())
                print(f"   {flag}{c:<5} {cells}   spread {spread:.4f}")
            print(f"   (* = at least one state clears |t| >= {bar})")

    print(f"\n{'#' * 78}")
    print("# Results written to technical_research/results/")
    print("# Update README.md with the verdict — including if the verdict is")
    print("# that nothing cleared its bar. That is a result, and this repo")
    print("# publishes those.")
    print(f"{'#' * 78}\n")


if __name__ == "__main__":
    main()
