"""
Extract S&P 500 addition / deletion events from point-in-time membership.

The event set is derived by diffing consecutive membership snapshots in
`shared/universe_pit.py` — the same survivorship-free source every other sleeve
uses, so the universe here is directly comparable to `factor_model` and
`technical_research`.

    ticker in snapshot[t+1] but not snapshot[t]  ->  ADDITION,  effective t+1
    ticker in snapshot[t] but not snapshot[t+1]  ->  DELETION,  effective t+1

What the dates are, and are not
-------------------------------
These are EFFECTIVE dates. S&P announces changes roughly 5 business days in
advance, and this dataset carries no announcement date, so the classic
announce-to-effective trade cannot be tested here. What is cleanly identified
is the post-effective-date reversal — whether index-fund buying pressure at the
effective date pushes price away from fair value and then reverts
(Harris & Gurel 1986) or does not (Shleifer 1986). That is the primary
hypothesis in config.yaml.

Filters, all pre-registered
---------------------------
- a name must have `require_pre_days` of history before the event (for the beta
  estimation window) and `require_post_days` after it (else the event's own
  outcome is unobservable and including it would bias toward survivors)
- price >= min_price on the event date, since sub-$5 names have bid-ask noise
  comparable to the effect being measured
- names with a second index event within 90 days are dropped entirely:
  overlapping windows contaminate both events, and keeping them would let one
  turbulent name dominate the sample
"""

import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd
from loguru import logger

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "shared"))

import console  # noqa: F401,E402  -- UTF-8 stdout
from universe_pit import load_membership, _clean  # noqa: E402


def build_events(cfg: dict, cache_dir: str = None) -> pd.DataFrame:
    """
    Return DataFrame [event_date, ticker, kind] with kind in {addition, deletion}.

    Raw event list — price-dependent filters are applied later in
    `event_study.py`, once prices are known.
    """
    cache = cache_dir or str(HERE / cfg["data"]["cache_dir"])
    df = load_membership(cache_dir=cache).sort_values("date")

    start, end = cfg["data"]["start_date"], cfg["data"]["end_date"]
    # Keep one snapshot BEFORE start so the first in-range change is a real diff
    # rather than an artefact of where the window happens to begin.
    prior = df[df["date"] < start]
    df = pd.concat([prior.tail(1), df[(df["date"] >= start) & (df["date"] <= end)]])

    rows: List[Dict] = []
    prev = None
    for _, r in df.iterrows():
        cur = {c for c in (_clean(t) for t in str(r["tickers"]).split(",")) if c}
        if prev is not None:
            for t in sorted(cur - prev):
                rows.append({"event_date": r["date"], "ticker": t, "kind": "addition"})
            for t in sorted(prev - cur):
                rows.append({"event_date": r["date"], "ticker": t, "kind": "deletion"})
        prev = cur

    ev = pd.DataFrame(rows)
    ev = ev[ev["event_date"] >= start]
    logger.info(f"Raw events: {len(ev)} "
                f"({(ev['kind'] == 'addition').sum()} additions, "
                f"{(ev['kind'] == 'deletion').sum()} deletions)")

    if cfg["events"]["drop_multi_event"]:
        ev = _drop_overlapping(ev)

    ev = ev.sort_values(["event_date", "ticker"]).reset_index(drop=True)
    return ev


def _drop_overlapping(ev: pd.DataFrame, days: int = 90) -> pd.DataFrame:
    """
    Drop every event for any ticker that has two events within `days`.

    Both events are dropped, not just the second: if a name is added and then
    deleted 40 days later, neither window is clean, and choosing which to keep
    would be a judgement call made after seeing the data.
    """
    ev = ev.sort_values(["ticker", "event_date"])
    gap = ev.groupby("ticker")["event_date"].diff().dt.days
    bad_tickers = set(ev.loc[gap.notna() & (gap <= days), "ticker"])
    if bad_tickers:
        before = len(ev)
        ev = ev[~ev["ticker"].isin(bad_tickers)]
        logger.info(f"Dropped {before - len(ev)} events from {len(bad_tickers)} "
                    f"tickers with overlapping windows (<={days}d apart)")
    return ev


def summarise(ev: pd.DataFrame, oos_start: str) -> None:
    print(f"\n{'=' * 74}")
    print("INDEX EVENTS — S&P 500 membership changes")
    print(f"{'=' * 74}")
    print(f"  {'kind':<12}{'total':>8}{'dev':>8}{'OOS':>8}{'dates':>8}")
    for kind, g in ev.groupby("kind"):
        d = (g["event_date"] < oos_start).sum()
        print(f"  {kind:<12}{len(g):>8}{d:>8}{len(g) - d:>8}"
              f"{g['event_date'].nunique():>8}")

    per_date = ev.groupby("event_date").size()
    print(f"\n  event-date clustering: {len(per_date)} distinct dates, "
          f"max {per_date.max()} events on one date")
    print(f"  {(per_date == 1).sum()} dates carry a single event, "
          f"{(per_date > 1).sum()} carry several")
    print("  -> clustering is why the PRIMARY test is a calendar-time portfolio,")
    print("     not a cross-sectional t-test that would assume independence.")

    yr = ev.groupby([ev["event_date"].dt.year, "kind"]).size().unstack(fill_value=0)
    print(f"\n  per year:")
    print("   " + yr.to_string().replace("\n", "\n   "))


if __name__ == "__main__":
    import yaml
    with open(HERE / "config.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    ev = build_events(cfg)
    summarise(ev, cfg["oos_start"])
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    ev.to_csv(out / "events.csv", index=False)
    logger.info(f"Saved {len(ev)} events -> {out / 'events.csv'}")
