"""
Earnings-surprise events from SEC EDGAR.

Builds, per ticker, a table of (announcement_date, SUE) where SUE is
Standardised Unexpected Earnings using the seasonal-random-walk model:

    expected_EPS(q)   = EPS(q-4)                    # same quarter, prior year
    unexpected_EPS(q) = EPS(q) - expected_EPS(q)
    SUE(q)            = unexpected_EPS(q) / std(unexpected_EPS, trailing 8q)

This is the Foster-Olsen-Shevlin (1984) / Bernard-Thomas (1989) formulation.
It predates analyst consensus data and is the standard PEAD signal when
I/B/E/S estimates are unavailable. High positive SUE → earnings beat the
naive seasonal expectation → stock tends to drift up for 20-60 days.

Announcement date = SEC filing date (exact, no look-ahead). We use the 10-Q/
10-K filing date as the event timestamp; the price reaction and drift are
measured from the following trading day.

Facts come from shared/edgar_pit.
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
from edgar_pit import EPS_TAGS, fetch as fetch_facts, fetch_cik_map  # noqa: E402
from market_cap import _cum_at, fetch_raw_close_splits  # noqa: E402
from shares_pit import split_log_cum  # noqa: E402

_MIN_HISTORY = 6   # need ≥6 quarters before SUE is meaningful


def _surprises(facts: pd.DataFrame) -> pd.DataFrame:
    """[filed, end, eps, unexpected] with one row per fiscal quarter, at its FIRST filing.

    Q1-Q3: the 10-Q's ~90-day EPS minus the prior-year quarter printed in the SAME filing, so a
    split or restatement cannot fake a surprise.
    Q4:    (FY - prior FY, both from the 10-K) - (9M - prior 9M, both from the Q3 10-Q), because
    10-Ks rarely report a standalone Q4. Skipped if a split separates the two filings (the
    prior-FY figures disagree).

    Replaces _quarterly_series (2026-12-02), which ignored period length and kept the LAST
    filing for each quarter: annual EPS stood in for Q4, YTD for quarterly, and events were
    often dated a year late, when the quarter reappeared as a comparative.
    """
    for tag in EPS_TAGS:
        d = facts[(facts.tag == tag) & facts.form.isin(["10-Q", "10-K"])].copy()
        if d.empty:
            continue
        d["dur"] = (d["end"] - d["start"]).dt.days
        rows, ytd9, fy_seen = [], {}, {}
        for filed, g in d.sort_values("filed").groupby("filed"):
            g = g.drop_duplicates(["start", "end"], keep="last")
            end = g.end.max()
            cur = g[g.end == end]

            def pair(lo, hi):
                """(current, prior-year) values of one duration from this filing, or None."""
                c = cur[cur.dur.between(lo, hi)]
                if c.empty:
                    return None
                q = g[g.dur.between(lo, hi) & ((g.end - (end - pd.Timedelta(days=365))).dt.days.abs() <= 10)]
                return (float(c.val.iloc[0]), float(q.val.iloc[0])) if len(q) else None

            nine, year, quarter = pair(250, 300), pair(340, 380), pair(60, 120)
            if nine:
                ytd9[end] = nine
            if quarter:
                rows.append((filed, end, quarter[0], quarter[0] - quarter[1]))
            elif year:
                k = [e for e in ytd9 if 75 <= (end - e).days <= 110]
                same_basis = not fy_seen or min(abs(v - year[1]) for v in fy_seen.values()) <= 0.02 + 0.1 * abs(year[1])
                if k and same_basis:
                    n = ytd9[k[-1]]
                    rows.append((filed, end, year[0] - n[0], (year[0] - year[1]) - (n[0] - n[1])))
            if year:
                fy_seen = {end: year[0]}
        if len(rows) >= _MIN_HISTORY:
            out = pd.DataFrame(rows, columns=["filed", "end", "eps", "unexpected"]).sort_values("filed")
            out = out.drop_duplicates("end", keep="first")
            return out[out.end >= out.end.cummax()]
    return pd.DataFrame(columns=["filed", "end", "eps", "unexpected"])


def _ticker_events(facts: pd.DataFrame, share_splits: Optional[pd.Series] = None) -> pd.DataFrame:
    """[ann_date, eps, sue]. ann_date is the raw SEC filing date; run.py trades strictly after it.
    `share_splits` (cumulative log ratio) puts past surprises on one per-share basis."""
    df = _surprises(facts)
    if df.empty:
        return pd.DataFrame()
    u = df["unexpected"] * np.exp(_cum_at(share_splits, pd.DatetimeIndex(df["filed"])))
    sd = u.rolling(8, min_periods=4).std()
    df["sue"] = (u / sd.replace(0, np.nan)).clip(-8, 8)
    return df.dropna(subset=["sue"]).rename(columns={"filed": "ann_date"})[["ann_date", "eps", "sue"]]


def build_events(
    tickers: List[str],
    cache_dir: Optional[str] = None,
    cik_map: Optional[Dict[str, str]] = None,        # unused; kept for callers
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """
    Build the full earnings-events table across all tickers.
    Returns DataFrame with columns [ticker, ann_date, eps, sue].

    `end_date` (the backtest's requested coverage) triggers a STALENESS CHECK
    (2026-06), the PEAD counterpart to the factor-fundamentals guard: EDGAR
    returns all available history, but this table is cached unconditionally,
    so a cache built against an older end_date would silently omit newer
    earnings and leave the OOS period (2025+) with no events to trade. If the
    newest cached announcement is well behind the requested end_date, rebuild.
    """
    cache_path = Path(cache_dir) / "pead_events_v2.parquet" if cache_dir else None
    if cache_path and cache_path.exists():
        cached = pd.read_parquet(cache_path)
        stale = False
        if end_date is not None and len(cached):
            last = pd.to_datetime(cached["ann_date"]).max()
            # 90-day slack: the newest real filing always lags end_date a bit
            # (and end_date may sit slightly in the future).
            if last < pd.Timestamp(end_date) - pd.Timedelta(days=90):
                logger.info(
                    f"PEAD events cache stale (newest {last.date()} ≪ "
                    f"{end_date}) — rebuilding from EDGAR")
                stale = True
        if not stale:
            logger.info(f"Loading cached PEAD events from {cache_path}")
            return cached

    facts = fetch_facts(tickers, cache_dir)
    splits = fetch_raw_close_splits(tickers, "2015-01-01", cache_dir)["splits"]
    rows = []
    for ticker in tickers:
        sp = split_log_cum(splits[ticker], ticker) if ticker in splits.columns else None
        ev = _ticker_events(facts[ticker], sp)
        if not ev.empty:
            rows.append(ev.assign(ticker=ticker))

    if not rows:
        return pd.DataFrame()
    events = pd.concat(rows, ignore_index=True)
    events["ann_date"] = pd.to_datetime(events["ann_date"])
    events = events.sort_values("ann_date").reset_index(drop=True)

    if cache_path:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        events.to_parquet(cache_path)
        logger.info(f"Cached {len(events)} events from {events.ticker.nunique()} tickers → {cache_path}")
    return events
