"""
Point-in-time market capitalisation, free of split/dividend lookahead.

Why this exists (SPLIT_FINDING.md): the obvious construction
`adjusted_price x EDGAR shares_outstanding` is wrong in a way that leaks the future.
yfinance adjusted prices divide every past price by all LATER splits and dividends,
while EDGAR's share count is as-reported. A stock that will split k:1 shows a past
market cap k times too small. It looks cheap on every price multiple, and since
stocks split after rising, a value factor built this way sorts partly on future
returns. In this repo that artifact WAS the development-period value premium.

Construction:
    raw_close(t)  = split-adjusted Close(t) x prod(splits after t)   # Close: not dividend-adjusted
    shares_now(t) = shares_pit count at last filing f x prod(SHARE splits in (f, t])
    market_cap(t) = raw_close(t) x shares_now(t)

Yahoo lists spin-offs as odd-ratio "splits". They adjust Close, so they belong in raw_close,
but they do not change the share count. See shares_pit.py, which also repairs filing errors.
Names with no raw price data on Yahoo (fully delisted) fall back to the old
construction and are counted in the log, because leaving them out would change
the universe.
"""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf
from loguru import logger

from edgar_pit import fetch as fetch_facts
from shares_pit import STALE_DAYS, shares_neutral, split_log_cum


def fetch_raw_close_splits(tickers, start: str, cache_dir: Optional[str] = None) -> pd.DataFrame:
    """Split-adjusted (not dividend-adjusted) Close and split events, downloaded through
    today so every split in the Close adjustment basis is also in the event list."""
    p = Path(cache_dir) / "raw_close_splits.parquet" if cache_dir else None
    if p is not None and p.exists():
        cached = pd.read_parquet(p)
        if set(tickers) <= set(cached["close"].columns):
            return cached
    logger.info(f"Fetching raw Close + splits for {len(tickers)} tickers ...")
    raw = yf.download(list(tickers), start=start, auto_adjust=False, actions=True, progress=False)
    out = pd.concat({"close": raw["Close"], "splits": raw["Stock Splits"]}, axis=1)
    if p is not None:
        p.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(p)
    return out


def _log_split_cum(splits: pd.Series):
    sp = splits.replace(0.0, np.nan).dropna()
    if sp.empty:
        return None
    return np.log(sp).cumsum()


def _cum_at(logC, x) -> np.ndarray:
    """log prod of splits on or before each date in x."""
    if logC is None:
        return np.zeros(len(x))
    i = np.searchsorted(logC.index.values, np.asarray(x, dtype="datetime64[ns]"), side="right")
    return np.where(i > 0, logC.values[np.maximum(i - 1, 0)], 0.0)


def market_cap_panel(tickers, dates, adj_prices: pd.DataFrame, raw: pd.DataFrame, facts: dict) -> pd.DataFrame:
    """date x ticker market cap from EDGAR facts (edgar_pit.fetch) and raw prices."""
    close, splits = raw["close"], raw["splits"]
    out, fallback = {}, []
    for t in tickers:
        sp = splits[t] if t in splits.columns else pd.Series(dtype=float)
        shareC, priceC = split_log_cum(sp, t), _log_split_cum(sp)
        s = shares_neutral(facts[t], shareC, _cum_at, t)
        if s.empty:
            out[t] = pd.Series(np.nan, index=dates)
            continue
        avail = pd.Series(s.values, index=s.index + pd.Timedelta(days=1))
        idx = avail.index.union(dates)
        n = avail.reindex(idx).ffill().reindex(dates)
        last = pd.Series(avail.index, index=avail.index).reindex(idx).ffill().reindex(dates)
        n = n.where((pd.Series(dates, index=dates) - last).dt.days <= STALE_DAYS) * np.exp(_cum_at(shareC, dates))
        if t in close.columns and close[t].notna().sum() >= 60:
            total = priceC.iloc[-1] if priceC is not None else 0.0
            px = close[t].reindex(dates).ffill(limit=5) * np.exp(total - _cum_at(priceC, dates))
        else:
            px = adj_prices[t].reindex(dates) if t in adj_prices.columns else np.nan
            fallback.append(t)
        out[t] = px * n
    if fallback:
        logger.warning(f"market cap: {len(fallback)} names without raw Yahoo data use "
                       f"adjusted prices: {fallback}")
    return pd.DataFrame(out, index=dates)


def add_market_cap(fundamentals: pd.DataFrame, adj_prices: pd.DataFrame, start: str,
                   cache_dir: Optional[str] = None) -> pd.DataFrame:
    """Add a `market_cap` column to a (date, ticker) fundamentals panel."""
    dates = pd.DatetimeIndex(fundamentals.index.get_level_values("date").unique()).sort_values()
    tickers = list(fundamentals.index.get_level_values("ticker").unique())
    raw = fetch_raw_close_splits(tickers, start, cache_dir)
    mc = market_cap_panel(tickers, dates, adj_prices, raw, fetch_facts(tickers, cache_dir))
    fundamentals = fundamentals.copy()
    fundamentals["market_cap"] = mc.stack(future_stack=True).reindex(fundamentals.index).to_numpy()
    return fundamentals
