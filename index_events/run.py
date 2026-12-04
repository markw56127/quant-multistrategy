"""
index_events driver — the S&P 500 addition/deletion effect.

    python run.py                # full study
    python run.py --stage events # just build and summarise the event set

Why this sleeve exists
----------------------
Every other signal this repo has tested was a statistical pattern with no
identifiable counterparty. Index changes are different: trackers are obliged to
buy additions and sell deletions near the effective date, regardless of price.
That is a large, price-insensitive, pre-announced counterparty — the property
`technical_research` showed the technical indicators entirely lacked.

The honest prior is nonetheless a NULL. Greenwood & Sammon (2022) document the
effect decaying from ~7% in the 1990s to ~0 by 2020, and our sample starts in
2015 — entirely inside the dead zone. See config.yaml, which records that
prediction before the run so a null reads as a confirmation rather than a
disappointment.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from loguru import logger

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "shared"))

import console  # noqa: F401,E402
import event_study as es  # noqa: E402
from events import build_events, summarise  # noqa: E402


def load_config() -> dict:
    with open(HERE / "config.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["events", "full"], default="full")
    args = ap.parse_args()

    cfg = load_config()
    oos = cfg["oos_start"]
    bars = cfg["bars"]

    print(f"\n{'#' * 74}")
    print("# index_events — S&P 500 addition / deletion effect")
    print(f"# dev < {oos}   |   TRUE OOS >= {oos}")
    print("# PRE-REGISTERED PRIOR: null. Greenwood & Sammon (2022) report the")
    print("# index effect is ~0 by 2020; our sample is entirely post-2015.")
    print(f"{'#' * 74}")

    ev = build_events(cfg)
    summarise(ev, oos)
    (HERE / "results").mkdir(exist_ok=True)
    ev.to_csv(HERE / "results" / "events.csv", index=False)
    if args.stage == "events":
        return

    logger.info("Fetching prices for event names + benchmark...")
    px, bench = es.load_prices(ev, cfg)
    ar = es.abnormal_returns(ev, px, bench, cfg)
    if ar.empty:
        logger.error("No abnormal returns computed — aborting.")
        return
    ar.to_csv(HERE / "results" / "abnormal_returns.csv", index=False)

    n_ev = ar.groupby("kind")["ticker"].nunique()
    print(f"\n  events with usable price history: "
          f"{dict(n_ev)}  (of {dict(ev.groupby('kind').size())})")

    # ── Secondary: cross-sectional CAR ────────────────────────────────────
    cars = es.car_by_window(ar, cfg)
    tbl = es.cross_section_test(cars, cfg)
    cars.to_csv(HERE / "results" / "cars.csv", index=False)
    tbl.to_csv(HERE / "results" / "car_tests.csv", index=False)

    print(f"\n{'=' * 74}")
    print("SECONDARY — cross-sectional CAR (clustered by event date)")
    print(f"{'=' * 74}")
    print(f"  {'kind':<10}{'window':<13}{'n':>5}{'dev CAR':>10}{'t(clust)':>10}"
          f"{'t(naive)':>10}{'OOS CAR':>10}{'sign':>7}")
    for _, r in tbl.sort_values(["kind", "window"]).iterrows():
        print(f"  {r['kind']:<10}{r['window']:<13}{int(r['n_dev']):>5}"
              f"{r['dev_car']:>+10.2%}{r['dev_t_clustered']:>+10.2f}"
              f"{r['dev_t_naive']:>+10.2f}{r['oos_car']:>+10.2%}"
              f"{('same' if r['sign_match'] else 'FLIP'):>7}")
    if len(tbl):
        infl = (tbl["dev_t_naive"].abs() / tbl["dev_t_clustered"].abs()).median()
        print(f"\n  naive t-stats run {infl:.2f}x the clustered ones — the cost of")
        print(f"  assuming events on the same rebalance date are independent.")

    # ── Primary: calendar-time portfolio ──────────────────────────────────
    print(f"\n{'=' * 74}")
    print("PRIMARY — calendar-time portfolio "
          f"(hold {cfg['tests']['calendar_time']['holding_days']}d post-event)")
    print(f"{'=' * 74}")
    print(f"  {'kind':<12}{'period':<6}{'days':>6}{'mean AR/d':>12}"
          f"{'t':>8}{'cum AR':>10}{'annualised':>12}")
    ct_results = {}
    for kind in ["addition", "deletion"]:
        res = es.calendar_time_portfolio(ar, cfg, kind)
        if not res:
            continue
        ct_results[kind] = res
        for seg in ["dev", "oos", "all"]:
            if seg not in res:
                continue
            s = res[seg]
            print(f"  {kind:<12}{seg:<6}{s['n']:>6}{s['mean_daily_ar']:>+12.4%}"
                  f"{s['t']:>+8.2f}{s['cum']:>+10.2%}{s['ann']:>+12.2%}")
        print(f"  {'':12}(avg {res['avg_names']:.1f} names active, "
              f"max {res['max_names']})")

    # ── Verdict against the pre-registered bars ───────────────────────────
    print(f"\n{'=' * 74}")
    print("VERDICT vs PRE-REGISTERED BARS")
    print(f"{'=' * 74}")
    pw, ps = cfg["primary_window"], cfg["primary_side"]
    row = tbl[(tbl["kind"] == ps) & (tbl["window"] == pw)]
    print(f"  primary hypothesis: {ps}s, window '{pw}'")
    print(f"  bars: |t(clustered)| >= {bars['dev_t_min']}, "
          f"n >= {bars['min_events']}, |CAR| >= {bars['economic_min_bps']}bps, "
          f"OOS sign match")
    if row.empty:
        print("  -> primary window not computable")
    else:
        r = row.iloc[0]
        checks = {
            "t-stat": abs(r["dev_t_clustered"]) >= bars["dev_t_min"],
            "sample size": r["n_dev"] >= bars["min_events"],
            "economic size": abs(r["dev_car"]) * 10000 >= bars["economic_min_bps"],
            "OOS sign": bool(r["sign_match"]),
        }
        for k, v in checks.items():
            print(f"    {k:<15}{'PASS' if v else 'FAIL'}")
        verdict = "PASS" if all(checks.values()) else "FAIL"
        print(f"\n  dev CAR {r['dev_car']:+.2%} (t={r['dev_t_clustered']:+.2f}, "
              f"n={int(r['n_dev'])}), OOS CAR {r['oos_car']:+.2%}")
        print(f"  -> {verdict}")
        if verdict == "FAIL":
            print("\n  A null here CONFIRMS the pre-registered prior (Greenwood &")
            print("  Sammon 2022): the index effect has been arbitraged away. That")
            print("  is the expected result, recorded in advance, not a failure.")

    print(f"\n{'#' * 74}")
    print("# Results in index_events/results/ — update README.md with the verdict")
    print(f"{'#' * 74}\n")


if __name__ == "__main__":
    main()
