"""
Build the technical-indicator panel: (date, ticker) x [indicators, targets].

Reuses the exact survivorship-free machinery the factor sleeves trade on
(`shared/universe_pit.py`), so any difference between this study and
`factor_research` is a difference in FEATURES, not in universe, dates, or
survivorship treatment.

Lookahead discipline (LOOKAHEAD_FINDING.md rule 1)
--------------------------------------------------
A row dated t contains indicators computed from data through t inclusive, and
targets earned from **t+1 onward**:

    fwd_ret(t, h) = C[t+1+h] / C[t+1] - 1

Not `C[t+h]/C[t]`. That one-bar shift is precisely the leak that inflated the
retired pinn_rl sleeve — a position decided with day-t information cannot be
paid day-t's return. The synthetic test in that finding put the cost of
getting this wrong at +372% vs +1%.

Two targets
-----------
`fwd_ret_vn_{h}`  forward return divided by trailing 20d vol. Vol-normalising
                  makes a 2019 observation and a 2022 observation comparable,
                  and removes the arbitrary threshold problem in any
                  gain/loss/neutral framing: bands become multiples of sigma.
                  Trailing (not forward) vol is used as the divisor so the
                  scaling is knowable at t.
`fwd_vol_{h}`     realised vol over the forward window. The second-moment
                  target — the one with a real prior, and the one that feeds
                  position sizing rather than direction.
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional

import _console  # noqa: F401  -- forces UTF-8 stdout; see module docstring

import numpy as np
import pandas as pd
import yaml
from loguru import logger

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "shared"))
sys.path.insert(0, str(ROOT / "sector_model"))

from universe_pit import (  # noqa: E402
    historical_universe, membership_matrix, fetch_sectors,
)
from data_ohlcv import fetch_ohlcv_survivorship_free  # noqa: E402
from indicators import compute_indicators  # noqa: E402


def load_config() -> dict:
    # encoding is explicit: config.yaml contains non-ASCII box-drawing
    # characters and Windows would otherwise decode it as cp1252 and crash.
    with open(HERE / "config.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _forward_targets(
    close: pd.DataFrame, horizons: List[int]
) -> Dict[str, pd.DataFrame]:
    """
    Forward targets, all shifted so they start EARNING at t+1.

    Returns wide (T x N) frames keyed 'fwd_ret_vn_{h}' and 'fwd_vol_{h}'.
    """
    ret = close.pct_change().replace([np.inf, -np.inf], np.nan)
    trail_vol = ret.rolling(20).std()          # known at t — the divisor

    out: Dict[str, pd.DataFrame] = {}
    for h in horizons:
        # entry at t+1, exit at t+1+h
        entry = close.shift(-1)
        exit_ = close.shift(-(1 + h))
        fwd = (exit_ / entry) - 1.0

        # realised vol over exactly the window that is held
        fwd_var = (ret ** 2).shift(-(1 + h)).rolling(h).sum()
        fwd_vol = np.sqrt(fwd_var / h) * np.sqrt(252.0)

        out[f"fwd_ret_vn_{h}"] = (fwd / (trail_vol * np.sqrt(h))).replace(
            [np.inf, -np.inf], np.nan)
        out[f"fwd_ret_{h}"] = fwd            # raw, for cost/PnL accounting
        out[f"fwd_vol_{h}"] = fwd_vol.replace([np.inf, -np.inf], np.nan)
    return out


def _relative(df: pd.DataFrame, sectors: pd.Series) -> pd.DataFrame:
    """
    Indicator minus its SECTOR MEDIAN on the same date.

    This is dimension-adder #1: a stock's RSI relative to its sector's RSI is
    a different MEASUREMENT from its raw RSI, not a monotone transform of it.
    Two names can share an RSI of 70 while one is the strongest in a weak
    sector and the other the weakest in a strong one. Median (not mean) so a
    single blown-up name cannot move its sector's baseline.
    """
    sec = sectors.reindex(df.columns)
    med = df.T.groupby(sec).transform("median").T
    return df - med


def build_panel(
    rebuild: bool = False,
    cfg: Optional[dict] = None,
    tickers: Optional[List[str]] = None,
    panel_path: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Build (or load) the indicator panel.

    `cfg` / `tickers` / `panel_path` exist so the data path can be exercised on
    a small slice without a full-universe fetch; the production call passes
    none of them.
    """
    cfg = cfg if cfg is not None else load_config()
    d, u, p = cfg["data"], cfg["universe"], cfg["panel"]
    panel_path = panel_path or (HERE / "cache" / "panel.parquet")
    if panel_path.exists() and not rebuild:
        logger.info(f"Loading cached panel from {panel_path}")
        return pd.read_parquet(panel_path)

    cache = str(HERE / d["cache_dir"])
    logger.info("=== Building technical-indicator panel ===")

    tickers = tickers or historical_universe(
        d["start_date"], d["end_date"], cache_dir=cache)
    ohlcv = fetch_ohlcv_survivorship_free(
        tickers, d["start_date"], d["end_date"],
        cache_dir=cache, min_obs=u["min_obs"])
    close = ohlcv["Close"]
    dates = close.index

    sectors = fetch_sectors(list(close.columns), cache_dir=cache)
    members_mat = (membership_matrix(dates, cache_dir=cache)
                   if u["point_in_time"] else None)

    logger.info("Computing indicators (vectorised across the full cube)...")
    ind = compute_indicators(ohlcv)
    logger.info(f"  {len(ind)} indicators computed")

    targets = _forward_targets(close, cfg["targets"]["horizons"])

    # Sample weekly AFTER warmup, and only where a forward window can close.
    max_h = max(cfg["targets"]["horizons"])
    usable = dates[p["warmup_days"]: len(dates) - (max_h + 2)]
    sample_dates = usable[::p["sample_every"]]
    logger.info(f"{len(sample_dates)} weekly cross-sections "
                f"[{sample_dates[0].date()} → {sample_dates[-1].date()}]")

    # Subset to the sampled rows BEFORE building relative twins — this is what
    # keeps the panel in memory (530 rows, not 2900, x 64 frames).
    ind = {k: df.reindex(sample_dates) for k, df in ind.items()}

    if cfg["relative"]["enabled"]:
        suffix = cfg["relative"]["suffix"]
        rel = {f"{k}{suffix}": _relative(df, sectors) for k, df in ind.items()}
        ind.update(rel)
        logger.info(f"  + {len(rel)} sector-relative twins -> {len(ind)} columns")

    frames = {k: df.stack(future_stack=True) for k, df in ind.items()}
    for k, df in targets.items():
        frames[k] = df.reindex(sample_dates).stack(future_stack=True)

    panel = pd.concat(frames, axis=1)
    panel.index.names = ["date", "ticker"]
    panel = panel.reset_index()

    # Point-in-time membership filter — a name is only in a cross-section if
    # it was an index member ON THAT DATE.
    if members_mat is not None:
        mm = members_mat.reindex(index=sample_dates).reindex(
            columns=close.columns, fill_value=False)
        flag = mm.stack(future_stack=True).rename("is_member").reset_index()
        flag.columns = ["date", "ticker", "is_member"]
        panel = panel.merge(flag, on=["date", "ticker"], how="left")
        before = len(panel)
        panel = panel[panel["is_member"].fillna(False)].drop(columns="is_member")
        logger.info(f"PIT membership filter: {before:,} -> {len(panel):,} rows")

    panel["sector"] = panel["ticker"].map(sectors)

    # A row is useless without at least the primary target.
    primary = f"fwd_ret_vn_{cfg['targets']['horizons'][0]}"
    panel = panel.dropna(subset=[primary])

    # Drop cross-sections too thin for a meaningful rank correlation.
    counts = panel.groupby("date")["ticker"].transform("size")
    widest = int(counts.max()) if len(counts) else 0
    panel = panel[counts >= u["min_names_per_date"]]

    if panel.empty:
        raise RuntimeError(
            f"Panel is empty. The widest cross-section had {widest} names but "
            f"universe.min_names_per_date is {u['min_names_per_date']}, so every "
            f"date was dropped. Either the ticker list is too small or the "
            f"universe/membership filter removed more than expected.")

    # Reset the index before returning. The filters above leave GAPS in it,
    # while the parquet round-trip (`to_parquet(index=False)` + read) yields a
    # clean 0..n-1 index. Without this reset, `build_panel()` returns a
    # differently-indexed object depending on whether it built or loaded, and
    # any downstream `pd.concat(..., axis=1)` against a reset-index frame
    # aligns on labels and silently produces garbage. That made cluster-level
    # ICs differ between `run.py` and `run.py --rebuild` — same code, same
    # data, different numbers. Alignment bugs do not raise; they just answer
    # the wrong question.
    panel = panel.reset_index(drop=True)

    panel_path.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(panel_path, index=False)
    logger.info(f"Panel: {len(panel):,} stock-weeks, "
                f"{panel['date'].nunique()} dates, {panel['ticker'].nunique()} names, "
                f"{len([c for c in panel.columns if c.startswith(('trend','rev','vol','shape'))])} "
                f"indicator columns → {panel_path}")
    return panel


def indicator_columns(panel: pd.DataFrame, cfg: dict, relative: bool = True) -> List[str]:
    """All indicator column names present in the panel, in family order."""
    suffix = cfg["relative"]["suffix"]
    cols: List[str] = []
    for members in cfg["families"].values():
        for m in members:
            if m in panel.columns:
                cols.append(m)
            if relative and f"{m}{suffix}" in panel.columns:
                cols.append(f"{m}{suffix}")
    return cols


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    build_panel(rebuild=ap.parse_args().rebuild)
