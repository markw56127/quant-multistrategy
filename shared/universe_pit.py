"""
Point-in-time S&P 500 membership — survivorship-bias correction.

The sector_model and factor_model v0 used *current* S&P 500 constituents,
which silently selects survivors: stocks that are in today's index are the
ones that didn't go bankrupt or get removed. This made the size factor look
like a free +187% (positive every single year — impossible for a real factor).

This module reconstructs which stocks were in the index ON EACH DATE using the
fja05680/sp500 historical-components dataset (derived from S&P's own change
announcements). The universe at each rebalance is then the actual membership at
that time, not today's.

Irreducible limitation with free data:
  ~55% of dropped names are fully delisted (acquisitions, bankruptcies) and
  have no yfinance price history. We recover the ~45% that still trade. This
  reduces but does not eliminate survivorship bias — bankruptcies (the worst
  outcomes) are disproportionately the unrecoverable ones. Absolute returns
  remain mildly optimistic; relative factor rankings are trustworthy.
"""

from io import StringIO
from pathlib import Path
from typing import Dict, List, Optional, Set

import pandas as pd
import requests
import yfinance as yf
from loguru import logger

_RAW_BASE = "https://raw.githubusercontent.com/fja05680/sp500/master/"
_API_CONTENTS = "https://api.github.com/repos/fja05680/sp500/contents/"

# Upstream renames this file periodically. It previously carried the build date
# in the name ("...Changes(01-17-2026).csv"), which 404'd as soon as upstream
# published a new one — silently breaking every sleeve's universe load.
#
# CAREFUL: there are two similarly-named files in that repo and only one is
# current. "S&P 500 Historical Components & Changes.csv" stops at 2019-01-11;
# the "(Updated)" variant runs to the present. Picking the wrong one does not
# error — membership_matrix() forward-fills the last snapshot, so every date
# after 2019 would silently inherit the January-2019 index. That is a
# survivorship bug that produces plausible-looking numbers, which is the
# dangerous kind. Order below is deliberate; the guard in load_membership
# enforces it regardless.
_COMPONENTS_CANDIDATES = [
    "S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv",
    "S%26P%20500%20Historical%20Components%20%26%20Changes.csv",
]

# A components file that ends before this cannot support the repo's test
# window (configs run to 2026-06-30) and is treated as stale, cached or not.
_MIN_LAST_DATE = pd.Timestamp("2024-01-01")


def _resolve_components_url() -> str:
    """Find a working URL for the components file, newest-usable first."""
    for name in _COMPONENTS_CANDIDATES:
        url = _RAW_BASE + name
        try:
            r = requests.head(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"},
                              allow_redirects=True)
            if r.status_code == 200:
                return url
        except requests.RequestException:
            continue

    # Last resort: ask the GitHub API what is actually there, so a future
    # rename degrades to a slow path instead of a hard failure.
    logger.warning("Known component filenames all failed; querying GitHub API...")
    r = requests.get(_API_CONTENTS, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    names = [f["name"] for f in r.json()
             if f.get("name", "").startswith("S&P 500 Historical Components")]
    if not names:
        raise RuntimeError("No S&P 500 components file found upstream")
    # Prefer an "(Updated)" variant if one exists.
    names.sort(key=lambda n: ("Updated" not in n, n))
    return _RAW_BASE + requests.utils.quote(names[0])


def load_membership(cache_dir: Optional[str] = None) -> pd.DataFrame:
    """
    Return DataFrame with columns [date, tickers] where tickers is a
    comma-separated string of members on that date. Cached locally.

    Staleness guard: a cached file whose last date predates `_MIN_LAST_DATE`
    is discarded and refetched. Without it, an old cache would forward-fill an
    ancient membership snapshot across the whole out-of-sample window and
    reintroduce survivorship bias without raising anything — the same failure
    mode the earnings-events cache guard was added for (see OOS_FINDING.md).
    """
    cache_path = Path(cache_dir) / "sp500_historical_components.csv" if cache_dir else None
    if cache_path and cache_path.exists():
        df = pd.read_csv(cache_path)
        df["date"] = pd.to_datetime(df["date"])
        if df["date"].max() >= _MIN_LAST_DATE:
            return df
        logger.warning(
            f"Cached components end {df['date'].max().date()} (< "
            f"{_MIN_LAST_DATE.date()}) — stale, refetching. A stale universe "
            f"silently reintroduces survivorship bias.")

    logger.info("Fetching historical S&P 500 components (fja05680)...")
    url = _resolve_components_url()
    r = requests.get(url, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    df = pd.read_csv(StringIO(r.text))
    df["date"] = pd.to_datetime(df["date"])

    if df["date"].max() < _MIN_LAST_DATE:
        raise RuntimeError(
            f"Components file {url} ends {df['date'].max().date()}, before "
            f"{_MIN_LAST_DATE.date()}. Refusing to build a universe that would "
            f"forward-fill stale membership across the test window.")

    logger.info(f"  components: {len(df)} snapshots, "
                f"{df['date'].min().date()} -> {df['date'].max().date()}")
    if cache_path:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_path, index=False)
    return df


def _clean(ticker: str) -> str:
    """Strip date suffixes like 'ADT-201604' → 'ADT' and normalise for yfinance."""
    return ticker.split("-")[0].replace(".", "-").strip()


def historical_universe(
    start: str, end: str, cache_dir: Optional[str] = None
) -> List[str]:
    """All distinct tickers that were S&P 500 members at any point in [start, end]."""
    df = load_membership(cache_dir)
    mask = (df["date"] >= start) & (df["date"] <= pd.Timestamp(end) + pd.Timedelta(days=400))
    sub = df[mask] if mask.any() else df
    universe: Set[str] = set()
    for row in sub["tickers"]:
        for tk in str(row).split(","):
            c = _clean(tk)
            if c:
                universe.add(c)
    return sorted(universe)


# The ticker's price and filing history belongs to a DIFFERENT company than the index member
# before this date (None = always). Membership is masked, so the wrong company is never traded.
TICKER_REUSED = {
    "BBT": None,            # BB&T (now TFC); ticker now Beacon Financial
    "BBBY": None,           # Bed Bath & Beyond; ticker now the former Overstock
    "PARA": None,           # Paramount Global (now PSKY); ticker now Parabolic
    "COL": None,            # Rockwell Collins; Yahoo series is an unrelated sub-$1 stock
    "HAR": None,            # Harman; Yahoo series is a foreign listing
    "IR": "2020-03-02",     # Ingersoll-Rand plc (now TT); earlier prices are Gardner Denver
    "DD": "2017-09-01",     # old DuPont; earlier prices are Dow Chemical
}


def membership_matrix(
    trading_dates: pd.DatetimeIndex, cache_dir: Optional[str] = None
) -> pd.DataFrame:
    """
    Boolean DataFrame [trading_dates × tickers]: True where the ticker was an
    index member on that date. The components file is sparse (rows only on
    change dates), so we forward-fill the most recent membership snapshot.
    """
    df = load_membership(cache_dir).sort_values("date")

    # Build membership sets per change date
    snapshots = {row["date"]: {_clean(t) for t in str(row["tickers"]).split(",")}
                 for _, row in df.iterrows()}
    snap_dates = sorted(snapshots)

    all_tickers = sorted(set().union(*snapshots.values()))
    mat = pd.DataFrame(False, index=trading_dates, columns=all_tickers)

    for d in trading_dates:
        prior = [sd for sd in snap_dates if sd <= d]
        if not prior:
            continue
        members = snapshots[prior[-1]]
        mat.loc[d, list(members & set(all_tickers))] = True
    for t, valid_from in TICKER_REUSED.items():
        if t in mat.columns:
            mat.loc[mat.index < pd.Timestamp(valid_from or "2262-01-01"), t] = False
    return mat


# yfinance .info sector names → GICS sector names (for consistency with the
# Wikipedia GICS labels used for current members)
_YF_TO_GICS = {
    "Technology":             "Information Technology",
    "Financial Services":     "Financials",
    "Healthcare":             "Health Care",
    "Consumer Cyclical":      "Consumer Discretionary",
    "Consumer Defensive":     "Consumer Staples",
    "Communication Services": "Communication Services",
    "Industrials":            "Industrials",
    "Energy":                 "Energy",
    "Basic Materials":        "Materials",
    "Real Estate":            "Real Estate",
    "Utilities":              "Utilities",
}


def fetch_prices_survivorship_free(
    tickers: List[str],
    start: str,
    end: str,
    cache_dir: Optional[str] = None,
) -> pd.DataFrame:
    """
    Fetch adjusted-close prices KEEPING partial-history names. Unlike
    sector_model's fetch_prices (which drops >20% missing), this retains
    delisted stocks — they have valid prices until delisting, then NaN. The
    factor computation handles NaN per-date, so a stock simply leaves the
    investable universe once it stops trading. This is essential for
    survivorship-free backtesting.

    Keeps any column with ≥60 valid observations (enough to be scored at all).
    """
    if cache_dir:
        p = Path(cache_dir) / f"prices_sf_{start}_{end}.parquet"
        if p.exists():
            logger.info(f"Loading cached survivorship-free prices from {p}")
            return pd.read_parquet(p)

    logger.info(f"Fetching {len(tickers)} tickers (survivorship-free) [{start} → {end}]...")
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    prices = prices.ffill(limit=5)
    keep = prices.columns[prices.notna().sum() >= 60]
    prices = prices[keep]
    logger.info(f"Kept {prices.shape[1]} of {len(tickers)} tickers (≥60 obs)")

    if cache_dir:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        prices.to_parquet(Path(cache_dir) / f"prices_sf_{start}_{end}.parquet")
    return prices


def fetch_sectors(
    tickers: List[str],
    seed: Optional[Dict[str, str]] = None,
    cache_dir: Optional[str] = None,
) -> pd.Series:
    """
    GICS sector per ticker. `seed` provides already-known GICS labels (current
    members from Wikipedia). Only tickers missing from both seed and cache are
    looked up via yfinance .info (delisted names), mapped to GICS. Unresolved →
    'Unknown' (their own neutralisation group, harmless).
    """
    cache_path = Path(cache_dir) / "historical_sectors.csv" if cache_dir else None
    known: Dict[str, str] = dict(seed) if seed else {}
    if cache_path and cache_path.exists():
        cached = pd.read_csv(cache_path, index_col=0)["sector"].to_dict()
        known = {**cached, **known}   # seed (Wikipedia GICS) takes precedence

    missing = [t for t in tickers if t not in known]
    if missing:
        logger.info(f"Looking up {len(missing)} delisted-name sectors via yfinance.info...")
        for i, t in enumerate(missing):
            try:
                raw = yf.Ticker(t).info.get("sector")
                known[t] = _YF_TO_GICS.get(raw, "Unknown")
            except Exception:
                known[t] = "Unknown"
            if (i + 1) % 50 == 0:
                logger.info(f"  sectors: {i+1}/{len(missing)}")
                if cache_path:
                    pd.Series(known, name="sector").to_frame().to_csv(cache_path)
        if cache_path:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            pd.Series(known, name="sector").to_frame().to_csv(cache_path)

    return pd.Series({t: known.get(t, "Unknown") for t in tickers}, name="sector")
