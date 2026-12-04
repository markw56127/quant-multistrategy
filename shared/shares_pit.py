"""
Point-in-time share counts for market cap, robust to EDGAR filing errors.

The cover-page count (dei:EntityCommonStockSharesOutstanding) alone is not usable:
  - unit errors: some filings state it 1,000x or 1,000,000x too large (PKG read as a $20T company)
  - multi-class issuers (GOOGL, META, V, UPS) tag it per class, which the companyfacts API omits
  - pre-merger shells file counts of 100 or 1,000 shares

Each filing therefore gives up to two independent readings:
  cover      the dei cover count
  income     diluted weighted-average shares, else net income / diluted EPS (covers all classes)
Agreement (within AGREE) -> cover. Disagreement -> the reading nearer the last accepted value,
compared on a split-neutral basis. A reading more than JUMP from the last accepted value is held
back until the next filing confirms it. Only information in filings to date is used.
"""

import numpy as np
import pandas as pd

from edgar_pit import EPS_TAGS, WSHARE_TAGS

AGREE, JUMP, MIN_SHARES = 1.6, 20.0, 1e6
STALE_DAYS = 400
# Class-A-equivalent weighted counts; one A share converts to 1,500 B shares.
# Events where a reverse share split and a spin-off share one Yahoo ratio, or a real reverse
# split has an odd ratio: (ticker, date) -> share-count ratio.
SPLIT_OVERRIDE = {("DD", "2019-06-03"): 1 / 3, ("HLT", "2017-01-04"): 1 / 3, ("WTW", "2016-01-05"): 0.3775}
CLASS_RATIO = {"BRK-B": 1500.0}


def is_share_split(r: float) -> bool:
    """Yahoo's split feed also lists spin-offs as odd price ratios (EBAY/PYPL 2.376). Those
    adjust price but not share count. Real splits are small whole or half ratios, or 5:4."""
    x = r if r >= 1 else 1 / r
    if not 1.2 < x <= 100:
        return False
    return abs(x - 1.25) < 0.002 or abs(2 * x - round(2 * x)) < 0.002


def split_log_cum(splits: pd.Series, ticker: str = ""):
    """Cumulative log ratio of true share splits, or None."""
    sp = splits.replace(0.0, np.nan).dropna()
    for d in sp.index:
        sp[d] = SPLIT_OVERRIDE.get((ticker, str(d.date())), sp[d])
    sp = sp[[is_share_split(v) or (ticker, str(d.date())) in SPLIT_OVERRIDE for d, v in sp.items()]]
    return np.log(sp).cumsum() if len(sp) else None


def _latest_by_filing(d: pd.DataFrame) -> pd.Series:
    """Per filing: the latest-ending, shortest-duration value (the current quarter)."""
    d = d.assign(dur=(d["end"] - d["start"]).dt.days.fillna(0)).sort_values(
        ["filed", "end", "dur"], ascending=[True, True, False])
    return d.drop_duplicates("filed", keep="last").set_index("filed")["val"]


def _income_shares(df: pd.DataFrame) -> pd.Series:
    out = pd.Series(dtype=float)
    for tag in WSHARE_TAGS:
        out = out.combine_first(_latest_by_filing(df[df.tag == tag]))
    ni = df[df.tag.isin(["NetIncomeLoss", "ProfitLoss"])].sort_values(
        "tag").drop_duplicates(["filed", "start", "end"])           # NetIncomeLoss first
    for tag in EPS_TAGS:
        e = df[df.tag == tag].drop_duplicates(["filed", "start", "end"])
        m = e.merge(ni, on=["filed", "start", "end"], suffixes=("_e", "_n"))
        m = m[(m.val_e.abs() >= 0.10) & (m.val_e * m.val_n > 0)]
        m = m.assign(tag="x", val=m.val_n / m.val_e)
        out = out.combine_first(_latest_by_filing(m))
    return out


def shares_neutral(df: pd.DataFrame, logC, cum_at, ticker: str = "") -> pd.Series:
    """Accepted share counts indexed by filing date, divided by cumulative splits to date.
    Multiply by exp(cum_at(logC, t)) to get shares on date t."""
    cov = df[df.tag == "dei:SharesOutstanding"].sort_values(["filed", "end"]).drop_duplicates("filed", keep="last")
    inc = _income_shares(df)
    if ticker in CLASS_RATIO:                    # cover counts are per class; only A-equivalents are usable
        cov, inc = cov.iloc[0:0], inc * CLASS_RATIO[ticker]
    c = pd.Series(cov.val.values * np.exp(-cum_at(logC, pd.DatetimeIndex(cov.end))), index=cov.filed)
    w = pd.Series(inc.values * np.exp(-cum_at(logC, pd.DatetimeIndex(inc.index))), index=inc.index)
    # A cover count can already include a split that takes effect just after its date.
    c, w = c[c >= MIN_SHARES / 10], w[w >= MIN_SHARES / 10]
    prev, held, out = None, None, {}
    for f in sorted(set(c.index) | set(w.index)):
        a, b = c.get(f), w.get(f)
        if a is not None and b is not None:
            if max(a / b, b / a) <= AGREE:
                x = a
            elif prev is not None:
                x = min((a, b), key=lambda v: abs(np.log(v / prev)))
            else:
                x = b
        else:
            x = a if a is not None else b
        if prev is not None and max(x / prev, prev / x) > JUMP:
            if held is None or max(x / held, held / x) > AGREE:
                held = x                          # unconfirmed: keep the last good value
                continue
        held = None
        prev = out[f] = x
    return pd.Series(out, dtype=float)
