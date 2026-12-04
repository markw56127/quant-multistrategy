"""
Event study: abnormal returns around S&P 500 index changes.

Two tests, and which is primary matters more than either result.

PRIMARY — calendar-time portfolio
---------------------------------
Index changes cluster on quarterly rebalance dates, so several events share the
same market conditions and their abnormal returns are cross-sectionally
CORRELATED. A cross-sectional CAR t-test treats each event as independent and
overstates significance — the same class of error the Newey-West correction
fixes for overlapping windows in `technical_research`.

The calendar-time portfolio removes clustering by construction: on each trading
day, hold every name whose event was 1..K days ago, equal-weighted, and record
ONE portfolio return. Concurrent events collapse into a single observation
instead of pretending to be several. Regress that series on the market; the
intercept is the abnormal return. (Fama 1998; Mitchell & Stafford 2000, who
show exactly how badly the cross-sectional approach misleads under clustering.)

SECONDARY — cross-sectional CAR
-------------------------------
Reported for comparability with the literature, with standard errors clustered
by event date. The gap between clustered and naive SEs is itself worth showing.

Abnormal returns
----------------
Market model, `r_i = a + b*r_mkt + e`, with beta estimated on [-250, -30] —
a window that ENDS BEFORE the event so the estimate cannot absorb it. If beta
is unestimable (too little history), fall back to market-adjusted (beta = 1)
rather than dropping the event, so the sample does not quietly condition on
data availability.
"""

import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from loguru import logger

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "shared"))

import console  # noqa: F401,E402
from universe_pit import fetch_prices_survivorship_free  # noqa: E402


# ── data ──────────────────────────────────────────────────────────────────

def load_prices(events: pd.DataFrame, cfg: dict) -> Tuple[pd.DataFrame, pd.Series]:
    """Adjusted closes for every event ticker plus the benchmark."""
    d = cfg["data"]
    cache = str(HERE / d["cache_dir"])
    tickers = sorted(set(events["ticker"]) | {d["benchmark"]})
    px = fetch_prices_survivorship_free(tickers, d["start_date"], d["end_date"],
                                        cache_dir=cache)
    bench = d["benchmark"]
    if bench not in px.columns:
        raise RuntimeError(f"benchmark {bench} missing from price data")
    return px.drop(columns=[bench]), px[bench]


# ── abnormal returns ──────────────────────────────────────────────────────

def _beta(r_i: pd.Series, r_m: pd.Series, min_obs: int) -> Tuple[float, float]:
    """
    OLS alpha, beta of stock on market over the estimation window.

    Returns (alpha, beta). Whether the alpha is USED is decided by
    `expected_return.include_alpha` — and it must be False here. See the note
    in `abnormal_returns`.
    """
    s = pd.concat([r_i, r_m], axis=1).dropna()
    if len(s) < min_obs or s.iloc[:, 1].std() < 1e-12:
        return 0.0, 1.0                      # market-adjusted fallback
    x, y = s.iloc[:, 1].values, s.iloc[:, 0].values
    b = np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1)
    return float(y.mean() - b * x.mean()), float(b)


def abnormal_returns(
    events: pd.DataFrame, px: pd.DataFrame, bench: pd.Series, cfg: dict,
) -> pd.DataFrame:
    """
    Per-event abnormal returns across the full event window.

    Returns long frame [event_date, ticker, kind, rel_day, ar], where rel_day is
    trading days relative to the effective date.
    """
    er = cfg["expected_return"]
    ev_cfg = cfg["events"]
    est_lo, est_hi = er["estimation_window"]
    lo = min(w[0] for w in cfg["windows"].values())
    hi = max(w[1] for w in cfg["windows"].values())

    rets = px.pct_change()
    rm = bench.pct_change()
    dates = px.index
    rows, dropped = [], {"no_price": 0, "short_history": 0, "low_price": 0,
                         "short_future": 0}

    for _, e in events.iterrows():
        tk, ed = e["ticker"], e["event_date"]
        if tk not in px.columns:
            dropped["no_price"] += 1
            continue
        # locate the effective date on the trading calendar (first date >= ed)
        pos = dates.searchsorted(ed)
        if pos >= len(dates):
            dropped["no_price"] += 1
            continue
        if pos + est_lo < 0 or pos - est_lo > len(dates):
            dropped["short_history"] += 1
            continue
        if pos + hi >= len(dates):
            dropped["short_future"] += 1
            continue

        price_at = px[tk].iloc[pos]
        if not np.isfinite(price_at) or price_at < ev_cfg["min_price"]:
            dropped["low_price"] += 1
            continue

        est = slice(max(0, pos + est_lo), pos + est_hi)
        r_i_est, r_m_est = rets[tk].iloc[est], rm.iloc[est]
        if r_i_est.notna().sum() < er["min_estimation_obs"]:
            # keep the event, fall back to beta = 1 (documented in config)
            a, b = 0.0, 1.0
        else:
            a, b = _beta(r_i_est, r_m_est, er["min_estimation_obs"])

        # ── THE ALPHA MUST BE DROPPED. This is not a style choice. ─────────
        # Names enter the S&P 500 BECAUSE they ran up, so the estimation
        # window is contaminated by the exact selection that causes the event:
        # mean fitted alpha for additions is +0.1255%/day, i.e. +2.51% over a
        # 20-day window. Subtracting it from every post-event day manufactures
        # a spurious negative abnormal return of precisely that size.
        #
        # Measured on this sample, CAR[+1,+20] for additions is
        #   -2.93% (t=-4.05)  with the fitted alpha   <- fake, and it PASSED
        #                                                every pre-registered bar
        #   -0.42% (t=-0.62)  with alpha forced to 0  <- the truth
        # and corr(fitted alpha, CAR) = -0.348, i.e. mechanically linked.
        #
        # The general rule: never include a fitted alpha when the estimation
        # window overlaps the selection mechanism. Beta is fine — it is a
        # second-moment quantity and is not what the selection sorts on.
        if not er.get("include_alpha", False):
            a = 0.0

        win = slice(pos + lo, pos + hi + 1)
        r_i, r_m = rets[tk].iloc[win], rm.iloc[win]
        if r_i.notna().sum() < (hi - lo) * 0.5:
            dropped["short_future"] += 1
            continue

        ar = (r_i - (a + b * r_m)).values
        win_dates = dates[win]               # the ACTUAL trading dates
        for k, rel in enumerate(range(lo, hi + 1)):
            if k < len(ar) and np.isfinite(ar[k]):
                # `date` is the real calendar date of this observation, carried
                # through so the calendar-time portfolio can align concurrent
                # events exactly instead of approximating trading days.
                rows.append({"event_date": ed, "date": win_dates[k], "ticker": tk,
                             "kind": e["kind"], "rel_day": rel,
                             "ar": ar[k], "beta": b})

    logger.info(f"Abnormal returns for "
                f"{pd.DataFrame(rows)['ticker'].nunique() if rows else 0} names; "
                f"dropped {dropped}")
    return pd.DataFrame(rows)


# ── tests ─────────────────────────────────────────────────────────────────

def car_by_window(ar: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Cumulative abnormal return per event, per pre-registered window."""
    out = []
    for name, (lo, hi) in cfg["windows"].items():
        sub = ar[(ar["rel_day"] >= lo) & (ar["rel_day"] <= hi)]
        g = sub.groupby(["event_date", "ticker", "kind"])["ar"].sum().reset_index()
        g["window"] = name
        out.append(g)
    return pd.concat(out, ignore_index=True).rename(columns={"ar": "car"})


def _clustered_t(car: pd.Series, cluster: pd.Series) -> float:
    """
    t-stat for mean CAR with SEs clustered by event date.

    Events sharing a date share market conditions; treating them as independent
    inflates the t-stat by roughly sqrt(events per cluster).
    """
    df = pd.DataFrame({"y": car.values, "g": cluster.values}).dropna()
    if len(df) < 10:
        return np.nan
    mean = df["y"].mean()
    # cluster-robust variance of the mean: sum of squared cluster sums / n^2
    n = len(df)
    dev = df["y"] - mean
    cl_sums = dev.groupby(df["g"]).sum()
    var = (cl_sums ** 2).sum() / (n ** 2)
    return float(mean / np.sqrt(var)) if var > 0 else np.nan


def cross_section_test(cars: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Mean CAR per (kind, window) with naive and clustered t-stats."""
    oos = cfg["oos_start"]
    rows = []
    for (kind, window), g in cars.groupby(["kind", "window"]):
        dev = g[g["event_date"] < oos]
        oo = g[g["event_date"] >= oos]
        if len(dev) < 10:
            continue
        naive = dev["car"].mean() / (dev["car"].std() / np.sqrt(len(dev)))
        rows.append({
            "kind": kind, "window": window, "n_dev": len(dev),
            "dev_car": dev["car"].mean(),
            "dev_t_clustered": _clustered_t(dev["car"], dev["event_date"]),
            "dev_t_naive": naive,
            "n_oos": len(oo),
            "oos_car": oo["car"].mean() if len(oo) else np.nan,
            "sign_match": (bool(np.sign(dev["car"].mean()) == np.sign(oo["car"].mean()))
                           if len(oo) else False),
        })
    return pd.DataFrame(rows)


def calendar_time_portfolio(
    ar: pd.DataFrame, cfg: dict, kind: str,
) -> Dict:
    """
    PRIMARY TEST. One return per calendar day from all currently-active events.

    A name enters the portfolio the day after its event and stays `holding_days`
    days. Days with no active event produce no observation. Because every
    concurrent event is averaged into a single daily number, event clustering
    cannot inflate the test.
    """
    ct = cfg["tests"]["calendar_time"]
    K = ct["holding_days"]
    sub = ar[(ar["kind"] == kind) & (ar["rel_day"] >= 1) & (ar["rel_day"] <= K)]
    if sub.empty:
        return {}

    # Group on the REAL trading date carried through from abnormal_returns.
    # Every event active on a given day contributes to that day's single
    # portfolio return, so concurrent events cannot be double-counted.
    series = sub.groupby("date")["ar"].mean().sort_index()
    n_active = sub.groupby("date")["ticker"].nunique()
    series = series[n_active >= ct["min_names"]]

    oos = cfg["oos_start"]
    out = {"n_days": len(series), "avg_names": float(n_active.mean()),
           "max_names": int(n_active.max())}
    for seg, s in [("dev", series[series.index < oos]),
                   ("oos", series[series.index >= oos]),
                   ("all", series)]:
        if len(s) < 10:
            continue
        t = s.mean() / (s.std() / np.sqrt(len(s))) if s.std() > 0 else np.nan
        out[seg] = {"n": len(s), "mean_daily_ar": s.mean(),
                    "t": t, "cum": s.sum(), "ann": s.mean() * 252}
    out["series"] = series
    return out
