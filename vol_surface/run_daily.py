"""
Build every collected surface and append its daily summary parameters.

    python run_daily.py            # all days not yet processed
    python run_daily.py --rebuild  # reprocess everything

Outputs (write-only per day, so it is safe on the iCloud-synced Desktop):
    results/params/{date}.csv   one row per underlying: ATM 30/90d vol, skew, curvature, term slope,
                                fit quality and no-arbitrage counts
    results/svi/{date}/{underlying}.csv   per-expiry forward, discount, SVI parameters
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
from loguru import logger

from surface import build_surface, SNAP

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "options_data"))
from collect_extras import CORE  # noqa: E402  (the frozen forward-test 50)
from safeio import atomic, is_dataless  # noqa: E402

ROOT = Path(__file__).resolve().parent
OUT_P, OUT_S = ROOT / "results" / "params", ROOT / "results" / "svi"
INDEX = {"SPX": "_SPX.parquet", "SPY": "SPY.parquet", "QQQ": "QQQ.parquet", "IWM": "IWM.parquet"}
FALLBACK_RATE = 0.04


def days():
    return sorted(p.name for p in SNAP.iterdir() if p.is_dir() and p.name[:2] == "20")


def process(day, rebuild=False, download=False):
    out = OUT_P / f"{day}.csv"
    if out.exists() and not rebuild:
        return False
    jobs = [(u, SNAP / day / f) for u, f in INDEX.items()]
    jobs += [(p.stem, p) for p in sorted((SNAP / day / "stocks").glob("*.parquet"))] if (SNAP / day / "stocks").exists() else []
    present = [p for _, p in jobs if p.exists()]
    offloaded = [p for p in present if is_dataless(p)]
    if offloaded and download:             # foreground only: opening a placeholder makes macOS download it
        logger.info(f"{day}: downloading {len(offloaded)} offloaded chain files from iCloud ...")
        for p in offloaded:
            with open(p, "rb") as fh:
                fh.read(1)
    elif offloaded:                        # background jobs cannot read iCloud placeholders
        logger.warning(f"{day}: {len(offloaded)}/{len(present)} chain files are offloaded to iCloud; "
                       f"skipped. Build it from a foreground terminal: python vol_surface/run_daily.py --download")
        return False
    rows = []
    (OUT_S / day).mkdir(parents=True, exist_ok=True)
    for und, path in jobs:
        if not path.exists():
            continue
        try:
            s = build_surface(path, und, day, FALLBACK_RATE, max_days=400 if und in INDEX else 190)
            if s.expiries.empty or s.expiries.a.notna().sum() < 2:
                logger.warning(f"{day} {und}: too few fitted expiries")
                continue
            rows.append({**s.summary(), "kind": "index" if und in INDEX else "stock", "core": und in CORE})
            atomic(OUT_S / day / f"{und}.csv", lambda t: s.expiries.to_csv(t, index=False))
        except Exception as e:
            logger.warning(f"{day} {und}: {e}")
    if rows:
        OUT_P.mkdir(parents=True, exist_ok=True)
        atomic(out, lambda t: pd.DataFrame(rows).to_csv(t, index=False))
        logger.info(f"{day}: {len(rows)} surfaces")
    return True


def resummarize(day):
    """Recompute daily summaries from the saved per-expiry SVI fits (no refitting)."""
    from surface import Surface
    old = pd.read_csv(OUT_P / f"{day}.csv").set_index("underlying")
    rows = []
    for f in sorted((OUT_S / day).glob("*.csv")):
        und = f.stem
        if und not in old.index:
            continue
        raw = pd.read_parquet(SNAP / day / (INDEX[und] if und in INDEX else f"stocks/{und}.parquet"),
                              columns=["fetched_utc"])
        asof = pd.Timestamp(raw.fetched_utc.iloc[0]).tz_convert("America/New_York")
        regular = asof.date().isoformat() == day and (9, 30) <= (asof.hour, asof.minute) <= (16, 15) and asof.weekday() < 5
        s = Surface(und, day, float(old.loc[und, "spot"]), "regular" if regular else "after_hours",
                    pd.read_csv(f), pd.DataFrame(index=range(int(old.loc[und, "n_points"]))))
        rows.append({**s.summary(), "kind": old.loc[und, "kind"], "core": und in CORE})
    atomic(OUT_P / f"{day}.csv", lambda t: pd.DataFrame(rows).to_csv(t, index=False))


def load_params():
    return pd.concat([pd.read_csv(p) for p in sorted(OUT_P.glob("*.csv"))], ignore_index=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--resummarize", action="store_true", help="recompute summaries from saved SVI fits")
    ap.add_argument("--download", action="store_true",
                    help="foreground only: first download any iCloud-offloaded chain files, then build")
    a = ap.parse_args()
    for d in days():
        if a.resummarize and (OUT_P / f"{d}.csv").exists():
            resummarize(d)
        else:
            process(d, a.rebuild, a.download)
