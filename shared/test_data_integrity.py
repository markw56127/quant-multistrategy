"""
Regression tests for the 2026-12-02 data audit (DATA_AUDIT_2026-12.md). Needs cached data. Run:
    python -c "import test_data_integrity as t; [getattr(t, f)() for f in dir(t) if f.startswith('test_')]"
"""

import sys

import numpy as np
import pandas as pd

from edgar_pit import REPO, fetch
from forward_returns import holding_return
from market_cap import fetch_raw_close_splits, market_cap_panel
from shares_pit import is_share_split
from universe_pit import membership_matrix

sys.path.insert(0, str(REPO / "earnings_model"))
CACHE = str(REPO / "factor_model" / "cache")

# (ticker, date, published market cap in $B)
CAPS = [("NVDA", "2016-06-30", 25), ("AAPL", "2018-06-29", 910), ("AMZN", "2020-06-30", 1376),
        ("GOOGL", "2024-03-28", 1900), ("META", "2024-03-28", 1250), ("UPS", "2024-03-28", 127),
        ("XOM", "2018-06-29", 350), ("BLK", "2020-06-30", 84), ("AEP", "2020-06-30", 40)]
SANE = ["PKG", "YUM", "STX", "HBAN", "GRMN", "EIX", "AJG", "CCL", "PSA", "RMD", "CMG"]  # had 1,000x errors


def test_market_caps():
    tk = sorted({t for t, _, _ in CAPS} | set(SANE))
    raw = pd.read_parquet(f"{CACHE}/raw_close_splits.parquet")
    dates = pd.bdate_range("2015-06-01", "2026-06-30")
    mc = market_cap_panel(tk, dates, pd.DataFrame(), raw, fetch(tk, CACHE)) / 1e9
    for t, d, pub in CAPS:
        assert abs(mc.at[pd.Timestamp(d), t] / pub - 1) < 0.07, (t, d, mc.at[pd.Timestamp(d), t], pub)
    for t in SANE:
        m = mc.loc[:"2024-12-31", t]
        assert m.max() < 200 and m.min() > 1, (t, m.min(), m.max())


def test_splits_vs_spinoffs():
    assert all(is_share_split(r) for r in [2, 3, 1.5, 4, 7, 10, 20, 1 / 8, 1 / 3, 1.25, 0.02])
    assert not any(is_share_split(r) for r in [2.376, 1.281, 1.841, 1.005, 2.545, 1.196])


def test_wrong_company_masked():
    m = membership_matrix(pd.bdate_range("2016-01-04", "2016-01-08"), cache_dir=CACHE)
    for t in ["BBT", "BBBY", "COL", "HAR", "IR", "DD"]:
        assert not m[t].any(), t
    assert m["AAPL"].all()


def test_delisted_label_kept():
    px = pd.DataFrame({"A": [10, 11, 12, 13.0], "B": [10, 12, np.nan, np.nan]})
    r = holding_return(px, 0, 3)
    assert abs(r["A"] - 0.3) < 1e-12 and abs(r["B"] - 0.2) < 1e-12


def test_earnings_events():
    from events import _surprises
    s = _surprises(fetch(["AAPL"], CACHE)["AAPL"]).set_index("end")
    assert s.index.is_unique and s.filed.is_monotonic_increasing
    assert ((s.filed - s.index).dt.days < 100).all()             # never a year late
    q4 = s.loc["2023-09-30"]                                     # FY 6.13 - 9M 4.67
    assert abs(q4.eps - 1.46) < 0.02 and str(q4.filed.date()) == "2023-11-03"
