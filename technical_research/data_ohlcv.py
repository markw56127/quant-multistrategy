"""
Survivorship-free OHLCV fetch.

`shared/universe_pit.fetch_prices_survivorship_free` returns adjusted Close
only, which is all the fundamental sleeves need. Technical indicators need
more: High/Low for range volatility (Parkinson, Garman-Klass), stochastics and
ATR; Volume for the volume family. This module fetches the full OHLCV cube on
the SAME point-in-time universe with the SAME keep-delisted-names policy, so
the technical panel is directly comparable to the factor panel.

Returned as a dict of wide (T x N) frames keyed by field — indicators are then
computed vectorised across all names at once rather than in a per-ticker loop.

Adjustment note
---------------
yfinance `auto_adjust=True` back-adjusts O/H/L/C for splits AND dividends, so
ratios within a bar (e.g. (H-L)/C) and across bars are consistent. Volume is
split-adjusted but not dividend-adjusted — correct, since volume is a share
count. Dollar volume is therefore computed as adjusted_close * volume, which
is the standard approximation and is only used in rank space.

Lookahead note
--------------
Back-adjustment uses the full history of splits/dividends, including ones
after date t. This is a known and accepted approximation across this repo (the
factor sleeves share it): it distorts price LEVELS, not the cross-sectional
RANKING of returns or of any ratio-based indicator, which is all this module
consumes. Indicators built on raw levels would not be safe; none here are.
"""

from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import yfinance as yf
from loguru import logger

FIELDS = ["Open", "High", "Low", "Close", "Volume"]


def fetch_ohlcv_survivorship_free(
    tickers: List[str],
    start: str,
    end: str,
    cache_dir: Optional[str] = None,
    min_obs: int = 252,
    batch_size: int = 200,
) -> Dict[str, pd.DataFrame]:
    """
    Fetch OHLCV KEEPING partial-history (delisted) names.

    Returns {field: (T x N) DataFrame}. A name that stops trading simply has
    NaN from its delisting date onward and drops out of each cross-section
    thereafter — the same mechanism the factor sleeves rely on.

    Keeps any name with >= `min_obs` valid closes (enough history to warm up
    the 252-day indicators).
    """
    cache_path = Path(cache_dir) / f"ohlcv_sf_{start}_{end}.parquet" if cache_dir else None
    if cache_path and cache_path.exists():
        logger.info(f"Loading cached OHLCV from {cache_path}")
        long = pd.read_parquet(cache_path)
        return {f: long[f].unstack("ticker") for f in FIELDS}

    logger.info(f"Fetching OHLCV for {len(tickers)} tickers [{start} -> {end}]...")
    frames: Dict[str, List[pd.DataFrame]] = {f: [] for f in FIELDS}

    # Batch: yfinance degrades badly (and silently drops names) on very large
    # single requests.
    for i in range(0, len(tickers), batch_size):
        batch = tickers[i:i + batch_size]
        logger.info(f"  batch {i // batch_size + 1}: {len(batch)} tickers")
        raw = yf.download(batch, start=start, end=end, auto_adjust=True,
                          progress=False, group_by="column")
        if raw is None or raw.empty:
            logger.warning(f"  batch {i // batch_size + 1} returned nothing, skipping")
            continue
        for f in FIELDS:
            if isinstance(raw.columns, pd.MultiIndex):
                if f not in raw.columns.get_level_values(0):
                    continue
                frames[f].append(raw[f])
            elif len(batch) == 1:
                frames[f].append(raw[[f]].rename(columns={f: batch[0]}))

    out: Dict[str, pd.DataFrame] = {}
    for f in FIELDS:
        if not frames[f]:
            raise RuntimeError(f"No data returned for field {f}")
        out[f] = pd.concat(frames[f], axis=1).sort_index()
        out[f] = out[f].loc[:, ~out[f].columns.duplicated()]

    # A single keep-list from Close, applied to every field, so the frames stay
    # column-aligned.
    close = out["Close"]
    keep = close.columns[close.notna().sum() >= min_obs]
    logger.info(f"Kept {len(keep)} of {len(tickers)} tickers (>= {min_obs} obs)")

    # ffill(limit=5) matches fetch_prices_survivorship_free: bridges short
    # holiday/halt gaps without inventing a long flat stretch for a dead name.
    for f in FIELDS:
        out[f] = out[f].reindex(columns=keep).ffill(limit=5)
    # Volume genuinely can be 0 (halt); that is information, not a gap.
    out["Volume"] = out["Volume"].fillna(0.0)

    if cache_path:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        long = pd.concat(
            {f: out[f].stack(future_stack=True) for f in FIELDS}, axis=1
        )
        long.index.names = ["date", "ticker"]
        long.to_parquet(cache_path)
        logger.info(f"Cached OHLCV -> {cache_path}")

    return out


def fetch_market_context(
    start: str, end: str, cache_dir: Optional[str] = None
) -> pd.DataFrame:
    """
    Market-state series for the regime-conditioning analysis: VIX level and
    SPY close. Returned as a (T x 2) frame ['vix', 'spy'].

    These are used ONLY to bucket dates into states, never as features.
    """
    cache_path = Path(cache_dir) / f"market_ctx_{start}_{end}.parquet" if cache_dir else None
    if cache_path and cache_path.exists():
        return pd.read_parquet(cache_path)

    logger.info("Fetching market context (^VIX, SPY)...")
    raw = yf.download(["^VIX", "SPY"], start=start, end=end,
                      auto_adjust=True, progress=False)
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    ctx = pd.DataFrame({
        "vix": close["^VIX"],
        "spy": close["SPY"],
    }).ffill(limit=5)

    if cache_path:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        ctx.to_parquet(cache_path)
    return ctx
