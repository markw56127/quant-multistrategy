"""
Daily options-chain snapshot collector.

Historical options data is not free (OptionMetrics/ORATS/CBOE DataShop), so
this script banks our own: run it once per trading day and in six months a
real surface dataset exists — today's collection is next year's data. It has
no consumers yet by design; it exists so future projects (surface fitting,
vol-risk-premium research) have point-in-time data nobody can question.

What it stores, per ticker, per day:
  snapshots/{YYYY-MM-DD}/{ticker}.parquet — every listed expiry's full chain
  (calls+puts: strike, bid/ask/last, volume, open interest, implied vol) with
  the underlying spot and a UTC fetch timestamp on every row.
  snapshots/vix_term_structure.csv — one row per day of ^VIX9D/^VIX/^VIX3M
  closes (appended, deduped), since the indices are the cheap always-useful
  companion series.

Idempotent: a ticker already snapshotted today is skipped (--force overrides).
Yahoo's chains are 15-minute-delayed retail data — fine for building surface
history, not for market-making. Run in the last hour of the session if you
can (--force refreshes an earlier partial run); any consistent daily time
works, the timestamp column records the truth.

Schedule it (macOS, 15:30 ET example — adjust to your local time):
  crontab -e
  30 15 * * 1-5 cd /Users/markwang/Desktop/trading_model/options_data && /usr/bin/env python collect_snapshots.py >> collect.log 2>&1

Run manually:
    python collect_snapshots.py
    python collect_snapshots.py --tickers SPY QQQ --force
"""

import argparse
import datetime as dt
from pathlib import Path

import pandas as pd
import yfinance as yf

from safeio import atomic, time_limit
from loguru import logger

import sys
# UTF-8 console: reports print box-drawing/arrow glyphs that a Windows
# cp1252 console cannot encode, which would crash the run at report time.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
import console  # noqa: F401,E402  -- imported for its side effect

DEFAULT_TICKERS = ["SPY", "QQQ", "IWM", "^SPX", "^VIX"]
VIX_INDICES = ["^VIX9D", "^VIX", "^VIX3M"]
ROOT = Path(__file__).resolve().parent / "snapshots"


def snapshot_ticker(ticker: str, day_dir: Path, force: bool, max_days: int = None,
                    strike_band: float = None) -> None:
    """max_days: keep only expiries within this many calendar days (None = all listed).
    strike_band: keep only strikes within ±band of spot (None = all strikes)."""
    out = day_dir / f"{ticker.replace('^', '_')}.parquet"
    if out.exists() and not force:
        logger.info(f"{ticker}: already snapshotted today — skipped (--force to refresh)")
        return
    t = yf.Ticker(ticker)
    expiries = t.options
    if max_days is not None:
        cutoff = dt.date.today() + dt.timedelta(days=max_days)
        expiries = [e for e in expiries if dt.date.fromisoformat(e) <= cutoff]
    if not expiries:
        logger.warning(f"{ticker}: no listed expiries returned — skipped")
        return
    spot = None
    for key in ("last_price", "lastPrice"):
        try:
            spot = float(t.fast_info[key])
            break
        except Exception:
            continue
    if spot is None:                       # index tickers often lack fast_info
        h = t.history(period="1d")
        spot = float(h["Close"].iloc[-1]) if not h.empty else None
    ts = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")

    frames = []
    for exp in expiries:
        ch = None
        for attempt in range(3):                       # transient Yahoo timeouts are common
            try:
                ch = t.option_chain(exp)
                break
            except Exception as e:
                if attempt == 2:
                    logger.warning(f"{ticker} {exp}: fetch failed after 3 tries ({e}) — expiry skipped")
                else:
                    import time; time.sleep(2 * (attempt + 1))
        if ch is None:
            continue
        for side, df in (("call", ch.calls), ("put", ch.puts)):
            if df is None or df.empty:
                continue
            df = df.copy()
            df["type"], df["expiry"] = side, exp
            frames.append(df)
    if not frames:
        logger.warning(f"{ticker}: no chain data — nothing written")
        return
    full = pd.concat(frames, ignore_index=True)
    if strike_band is not None and spot:
        full = full[(full.strike / spot - 1).abs() <= strike_band]
    full["underlying"], full["spot"], full["fetched_utc"] = ticker, spot, ts
    atomic(out, full.to_parquet)
    logger.info(f"{ticker}: {len(full):,} contracts across {len(expiries)} expiries "
                f"(spot={spot}) → {out.relative_to(ROOT.parent) if out.is_relative_to(ROOT.parent) else out}")


def append_vix_term_structure() -> None:
    """Write-only: today's file holds the last 5 daily closes; readers combine and dedupe
    (load_vix_term_structure). Never reads earlier files: Desktop is iCloud-synced, and an
    offloaded file can't be read from a background job (EDEADLK)."""
    d = ROOT / "vix_term_structure"
    d.mkdir(parents=True, exist_ok=True)
    raw = yf.download(VIX_INDICES, period="5d", auto_adjust=True, progress=False)
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    close = close.dropna(how="all")
    if close.empty:
        logger.warning("VIX indices: no data")
        return
    out = d / f"{dt.date.today().isoformat()}.csv"
    atomic(out, close.to_csv)
    logger.info(f"VIX term structure: {len(close)} days → {out.relative_to(ROOT.parent)}")


def load_vix_term_structure() -> pd.DataFrame:
    """All VIX term-structure data: the legacy single CSV plus the per-day files, deduped
    (the latest capture of each date wins)."""
    parts = [pd.read_csv(p, index_col=0, parse_dates=True)
             for p in [ROOT / "vix_term_structure.csv", *sorted((ROOT / "vix_term_structure").glob("*.csv"))]
             if p.exists()]
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts)
    return df[~df.index.duplicated(keep="last")].sort_index()


def collected_days() -> list:
    """Dates that have at least one chain parquet on disk."""
    if not ROOT.exists():
        return []
    out = []
    for d in sorted(ROOT.iterdir()):
        if d.is_dir() and len(d.name) == 10 and any(d.glob("*.parquet")):
            try:
                out.append(dt.date.fromisoformat(d.name))
            except ValueError:
                continue
    return out


def coverage_report(verbose: bool = False) -> int:
    """
    Compare collected days against actual NYSE trading days and report gaps.

    This exists because the only way this collector fails is SILENTLY. Options
    history cannot be backfilled for free — a day not collected is gone
    permanently — so a missing snapshot must be noisy, not invisible. The
    collector ran for weeks with zero output on disk and nothing said a word.

    Trading days come from SPY's actual price history rather than a weekday
    count, so market holidays are not miscounted as misses.

    Returns the number of missing trading days.
    """
    days = collected_days()
    if not days:
        logger.warning("COVERAGE: no chain snapshots on disk at all. "
                       "If this collector is meant to be scheduled, it is not running.")
        return -1

    try:
        hist = yf.download("SPY", start=min(days).isoformat(), progress=False,
                           auto_adjust=True)
        trading = {d.date() for d in hist.index}
    except Exception as e:  # noqa: BLE001
        logger.warning(f"COVERAGE: could not fetch trading calendar ({e})")
        return 0

    have = set(days)
    # only count days at or before the newest collected day; future days aren't misses
    expected = {d for d in trading if min(days) <= d <= max(max(days), dt.date.today())}
    missing = sorted(expected - have)

    span = f"{min(days)} -> {max(days)}"
    pct = 100.0 * len(have & expected) / max(1, len(expected))
    logger.info(f"COVERAGE: {len(have & expected)}/{len(expected)} trading days "
                f"({pct:.0f}%) over {span}")
    if missing:
        logger.warning(f"COVERAGE: {len(missing)} MISSING trading day(s) — "
                       f"permanently unrecoverable")
        show = missing if verbose else missing[-10:]
        for d in show:
            logger.warning(f"  missing: {d}")
        if not verbose and len(missing) > 10:
            logger.warning(f"  ... and {len(missing) - 10} earlier "
                           f"(--check lists all)")
    return len(missing)


def main() -> int:
    time_limit(20 * 60)                     # a stuck run must not block later slots
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", nargs="*", default=DEFAULT_TICKERS)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--check", action="store_true",
                    help="audit coverage and exit without collecting")
    args = ap.parse_args()

    if args.check:
        coverage_report(verbose=True)
        return 0

    from netwait import before_open, wait_for_network
    if before_open():
        logger.info("market has not opened today: no chains captured")
        return 0
    if not wait_for_network():
        return 1

    day_dir = ROOT / dt.date.today().isoformat()
    day_dir.mkdir(parents=True, exist_ok=True)

    failures = []
    for tk in args.tickers:
        try:
            snapshot_ticker(tk, day_dir, args.force)
        except Exception as e:  # noqa: BLE001
            logger.error(f"{tk}: {e}")
            failures.append(tk)
    append_vix_term_structure()
    coverage_report()

    if failures:
        # Non-zero exit so a scheduler (Task Scheduler / cron) surfaces the
        # failure instead of recording a green run that collected nothing.
        logger.error(f"{len(failures)} ticker(s) failed: {failures}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
