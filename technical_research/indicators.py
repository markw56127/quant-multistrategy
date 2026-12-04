"""
Technical indicator computation — 33 indicators in 5 pre-registered families.

Everything here is computed VECTORISED across the whole (T x N) OHLCV cube,
never in a per-ticker loop: ~500 names x ~2900 days is 1.45M bars per field,
and a Python loop over tickers turns a 20-second job into a 20-minute one.

Design rules
------------
1.  NO SIGN FLIPPING. Indicators are computed in their textbook orientation.
    Whether high RSI predicts up or down is measured from development data
    (`score.py`, `cluster_weight: dev_ic_sign_only`), never assumed here.
    Baking in an assumed direction is a quiet way of fitting.

2.  SCALE-FREE. Every indicator is a ratio, a rank, a correlation, or a
    z-score — never a raw price or share count. A cross-sectional comparison
    between a $15 stock and a $900 stock has to be dimensionless.

3.  STRICTLY BACKWARD-LOOKING. Every window ends at t inclusive and uses no
    value dated after t. `panel.py` then pairs the row at t with a return
    earned from t+1 onward (LOOKAHEAD_FINDING.md rule 1).

On the redundancy question this module exists to answer
-------------------------------------------------------
Families `trend`, `reversal` and `volatility` are, deliberately, mostly
different windows and rescalings of the same two statistics — where price sits
in its recent range, and how wide that range is. They are expected to collapse
under clustering, and the point of including them densely is to MEASURE that
collapse rather than assert it.

Families `volume` and `shape` are the ones carrying genuinely different
information: `volume` reads a second data series (share count) rather than a
transform of price, and `shape` measures PATH properties (asymmetry, skew,
drawdown geometry, overnight-vs-intraday decomposition) rather than LOCATION
properties. Those are the two families with a real chance of surviving
orthogonalisation on trend+reversal — which is exactly what the pre-registered
orthogonalisation order is built to test.
"""

from typing import Dict

import numpy as np
import pandas as pd

ANN = np.sqrt(252.0)
_EPS = 1e-12


# ── helpers ───────────────────────────────────────────────────────────────

def _safe_div(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Elementwise divide, mapping /0 and inf to NaN rather than propagating."""
    out = a / b.replace(0.0, np.nan)
    return out.replace([np.inf, -np.inf], np.nan)


def _rolling_slope(y: pd.DataFrame, n: int) -> pd.DataFrame:
    """
    OLS slope of each column of `y` on time, over a trailing window of `n`.

    Closed form instead of `rolling().apply()`: with x = 0..n-1 fixed inside
    every window, the denominator is a constant and the numerator reduces to
    two rolling sums, so the whole panel is one vectorised pass:

        slope_t = [n * S_iy  -  S_i * S_y] / [n * S_ii  -  S_i^2]

    where the i-sums are over the fixed within-window positions.
    """
    idx = pd.Series(np.arange(len(y), dtype=float), index=y.index)
    s_y = y.rolling(n).sum()
    s_iy = y.mul(idx, axis=0).rolling(n).sum()
    # Re-base the global index to a within-window 0..n-1 position.
    start = idx - (n - 1)
    s_iy_local = s_iy.sub(s_y.mul(start, axis=0))

    k = np.arange(n, dtype=float)
    s_i, s_ii = k.sum(), (k ** 2).sum()
    denom = n * s_ii - s_i ** 2
    return (n * s_iy_local - s_i * s_y) / denom


def _wilder(x: pd.DataFrame, n: int) -> pd.DataFrame:
    """Wilder's smoothing — an EWM with alpha = 1/n (used by ATR, ADX)."""
    return x.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def _true_range(h: pd.DataFrame, l: pd.DataFrame, c: pd.DataFrame) -> pd.DataFrame:
    pc = c.shift(1)
    return pd.concat([(h - l), (h - pc).abs(), (l - pc).abs()]).groupby(level=0).max()


# ── families ──────────────────────────────────────────────────────────────

def _trend(o, h, l, c, v, ret) -> Dict[str, pd.DataFrame]:
    sma50, sma200 = c.rolling(50).mean(), c.rolling(200).mean()
    ema12 = c.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = c.ewm(span=26, adjust=False, min_periods=26).mean()

    # ADX(14): Wilder's directional movement system.
    up_move, down_move = h.diff(), -l.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    atr14 = _wilder(_true_range(h, l, c), 14)
    plus_di = 100 * _safe_div(_wilder(plus_dm, 14), atr14)
    minus_di = 100 * _safe_div(_wilder(minus_dm, 14), atr14)
    dx = 100 * _safe_div((plus_di - minus_di).abs(), (plus_di + minus_di))

    return {
        # distance above/below the long trend
        "trend_sma_ratio": _safe_div(c, sma200) - 1.0,
        # classic golden/death-cross spread, as a ratio
        "trend_sma_cross": _safe_div(sma50, sma200) - 1.0,
        # MACD normalised by price so it is comparable across names
        "trend_macd": _safe_div(ema12 - ema26, c),
        # 12-1 momentum: skip the most recent month (Jegadeesh & Titman 1993)
        "trend_mom_12_1": _safe_div(c.shift(21), c.shift(252)) - 1.0,
        # drawdown from the 52w high — "nearness to high" (George & Hwang 2004)
        "trend_dist_high": _safe_div(c, c.rolling(252).max()) - 1.0,
        # slope of log price over 60d, per-day, so it reads as a drift rate
        "trend_slope_60": _rolling_slope(np.log(c.clip(lower=_EPS)), 60),
        "trend_adx": _wilder(dx, 14),
    }


def _reversal(o, h, l, c, v, ret) -> Dict[str, pd.DataFrame]:
    # RSI(14), Wilder-smoothed
    delta = c.diff()
    gain = _wilder(delta.clip(lower=0.0), 14)
    loss = _wilder((-delta).clip(lower=0.0), 14)
    rsi = 100 - 100 / (1 + _safe_div(gain, loss))

    hh14, ll14 = h.rolling(14).max(), l.rolling(14).min()
    stoch_k = 100 * _safe_div(c - ll14, hh14 - ll14)

    tp = (h + l + c) / 3.0
    sma_tp, std_tp = tp.rolling(20).mean(), tp.rolling(20).std()
    # Textbook CCI uses 0.015 * mean-absolute-deviation. Rolling MAD has no
    # vectorised form, so we use the Gaussian identity MAD = sqrt(2/pi)*sd
    # ~= 0.7979*sd. This is a monotone rescaling of the denominator; since
    # every indicator is consumed as a CROSS-SECTIONAL RANK, it cannot change
    # any result here. It would matter if CCI were used at absolute levels.
    cci = _safe_div(tp - sma_tp, 0.015 * 0.7979 * std_tp)

    return {
        "rev_rsi14": rsi,
        "rev_stoch_k": stoch_k,
        # PLANTED CANARY: Williams %R == Stoch %K - 100 exactly, so their true
        # correlation is 1.0. redundancy.py asserts they land in the same
        # cluster; if they do not, the clustering is broken and the run is
        # void. Excluded from the score (config: exclude_from_score).
        "rev_williams": -100 * _safe_div(hh14 - c, hh14 - ll14),
        "rev_cci20": cci,
        "rev_zscore20": _safe_div(c - c.rolling(20).mean(), c.rolling(20).std()),
        # raw 1-week return — the cleanest expression of short-horizon
        # reversal (Lehmann 1990); no smoothing to hide behind
        "rev_ret_5d": _safe_div(c, c.shift(5)) - 1.0,
    }


def _volatility(o, h, l, c, v, ret) -> Dict[str, pd.DataFrame]:
    rv20 = ret.rolling(20).std() * ANN
    rv60 = ret.rolling(60).std() * ANN

    log_hl = np.log(_safe_div(h, l).clip(lower=_EPS))
    log_co = np.log(_safe_div(c, o).clip(lower=_EPS))
    parkinson = np.sqrt((log_hl ** 2).rolling(20).mean() / (4 * np.log(2))) * ANN
    gk_var = (0.5 * log_hl ** 2 - (2 * np.log(2) - 1) * log_co ** 2).rolling(20).mean()
    garman_klass = np.sqrt(gk_var.clip(lower=0.0)) * ANN

    sma20, std20 = c.rolling(20).mean(), c.rolling(20).std()

    return {
        "vol_rv20": rv20,
        "vol_rv60": rv60,
        "vol_atr": _safe_div(_wilder(_true_range(h, l, c), 14), c),
        "vol_parkinson": parkinson,
        "vol_gk": garman_klass,
        # is the vol level itself stable? (uncertainty about risk, not risk)
        "vol_of_vol": _safe_div(rv20.rolling(60).std(), rv20.rolling(60).mean()),
        "vol_bb_width": _safe_div(4.0 * std20, sma20),
        # Range vol over close-to-close vol. > 1 means the day's path is wide
        # relative to its net move => choppy/mean-reverting; < 1 means moves
        # persist within the day => trending. This RATIO is the one genuinely
        # non-redundant member of the family: it is a shape statistic wearing
        # a volatility costume, and it is the reason both Parkinson and rv20
        # are computed rather than just one.
        "vol_range_ratio": _safe_div(parkinson, rv20),
    }


def _volume(o, h, l, c, v, ret) -> Dict[str, pd.DataFrame]:
    dollar_vol = (c * v).replace(0.0, np.nan)
    obv = (np.sign(ret).fillna(0.0) * v).cumsum()

    # Chaikin money flow: where in the bar's range did it close, volume-weighted
    mfm = _safe_div((c - l) - (h - c), h - l)
    mfv = mfm * v

    return {
        "volu_ratio": _safe_div(v.rolling(5).mean(), v.rolling(60).mean()),
        # OBV slope scaled by typical volume => a dimensionless accumulation rate
        "volu_obv_slope": _safe_div(_rolling_slope(obv, 20), v.rolling(20).mean()),
        "volu_cmf": _safe_div(mfv.rolling(20).sum(), v.rolling(20).sum()),
        # Amihud (2002) illiquidity: price impact per dollar traded. Logged —
        # the raw measure spans orders of magnitude across the cross-section.
        "volu_amihud": np.log(
            _safe_div(ret.abs(), dollar_vol).rolling(20).mean().clip(lower=_EPS)
        ),
        "volu_dollar_trend": np.log(
            _safe_div(dollar_vol.rolling(20).mean(),
                      dollar_vol.rolling(120).mean()).clip(lower=_EPS)
        ),
        # do big moves come with big volume? (conviction vs noise)
        "volu_pv_corr": ret.abs().rolling(60).corr(v),
    }


def _shape(o, h, l, c, v, ret) -> Dict[str, pd.DataFrame]:
    neg, pos = ret.where(ret < 0), ret.where(ret > 0)
    overnight = np.log(_safe_div(o, c.shift(1)).clip(lower=_EPS))
    total = np.log(_safe_div(c, c.shift(1)).clip(lower=_EPS))

    return {
        "shape_skew": ret.rolling(60).skew(),
        "shape_kurt": ret.rolling(60).kurt(),
        # net fraction of up days — a path statistic, NOT the same as the
        # 60d return: many small gains and one crash is a different shape
        # from one big gain and many small losses, at identical total return
        "shape_updown": np.sign(ret).rolling(60).mean(),
        "shape_dd": _safe_div(c, c.rolling(60).max()) - 1.0,
        # Downside vs upside vol: volatility asymmetry, invisible to rv20.
        # min_periods is REQUIRED here: masking to one sign leaves ~30 valid
        # points in a 60-day window, and the default min_periods=window would
        # return all-NaN. (It did, until the smoke test caught it.)
        "shape_downup_vol": _safe_div(neg.rolling(60, min_periods=10).std(),
                                      pos.rolling(60, min_periods=10).std()),
        # what share of variance arrives overnight (news/gaps) vs intraday
        # (flow)? A genuinely different data cut — it uses Open, which no
        # other family here touches.
        "shape_gap_share": _safe_div(overnight.rolling(60).var(),
                                     total.rolling(60).var()),
    }


_FAMILY_FN = {
    "trend": _trend,
    "reversal": _reversal,
    "volatility": _volatility,
    "volume": _volume,
    "shape": _shape,
}


def compute_indicators(ohlcv: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """
    Compute every indicator from the OHLCV cube.

    Returns {indicator_name: (T x N) DataFrame}, strictly backward-looking.
    """
    o, h, l = ohlcv["Open"], ohlcv["High"], ohlcv["Low"]
    c, v = ohlcv["Close"], ohlcv["Volume"]
    ret = c.pct_change().replace([np.inf, -np.inf], np.nan)

    out: Dict[str, pd.DataFrame] = {}
    for fn in _FAMILY_FN.values():
        out.update(fn(o, h, l, c, v, ret))
    return {k: df.replace([np.inf, -np.inf], np.nan) for k, df in out.items()}


def indicator_family(name: str, families: Dict[str, list]) -> str:
    """Reverse-lookup an indicator's pre-registered family."""
    for fam, members in families.items():
        if name in members or name.replace("_rel", "") in members:
            return fam
    return "unknown"
