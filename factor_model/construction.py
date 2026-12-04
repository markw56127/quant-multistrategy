"""
Portfolio construction from factor composite scores.

Long-short market-neutral quintile spread:
  - Long  the top quintile  (highest composite scores), equal-weighted
  - Short the bottom quintile (lowest composite scores), equal-weighted
  - Dollar-neutral: equal capital long and short, so market beta ≈ 0

This is the standard academic factor-portfolio construction. The long-short
spread isolates the factor signal from market direction, which is exactly
what we want — and it's why factor Sharpe ratios are reported on the spread,
not the long leg alone.

A long-only variant (top quintile vs benchmark) is also provided for
comparison against the sector_model, which was long-only.
"""

from typing import Dict, Tuple

import numpy as np
import pandas as pd


def long_short_weights(
    scores: pd.Series,
    quantile: float = 0.20,
) -> pd.Series:
    """
    Build dollar-neutral long-short weights from composite scores.

    Returns a weight Series (positive = long, negative = short) summing to ~0,
    with gross exposure 2.0 (1.0 long + 1.0 short).
    """
    s = scores.dropna()
    if len(s) < 10:
        return pd.Series(dtype=float)

    n_side = max(1, int(len(s) * quantile))
    ranked = s.sort_values(ascending=False)
    longs  = ranked.index[:n_side]
    shorts = ranked.index[-n_side:]

    w = pd.Series(0.0, index=s.index)
    w[longs]  = +1.0 / n_side
    w[shorts] = -1.0 / n_side
    return w


def long_only_weights(
    scores: pd.Series,
    quantile: float = 0.20,
) -> pd.Series:
    """Top-quintile long-only, equal-weighted, gross exposure 1.0."""
    s = scores.dropna()
    if len(s) < 10:
        return pd.Series(dtype=float)
    n = max(1, int(len(s) * quantile))
    longs = s.sort_values(ascending=False).index[:n]
    w = pd.Series(0.0, index=s.index)
    w[longs] = 1.0 / n
    return w


def vol_scaled_weights(
    w: pd.Series,
    vol: pd.Series,
    max_ratio: float = 4.0,
) -> pd.Series:
    """
    Re-size an existing long-short book by inverse predicted volatility.

    The BOOK IS UNCHANGED — same names, same signs. Only the weights within
    each side move, and each side is renormalised to its original gross, so
    dollar-neutrality and total exposure are preserved exactly. Any change in
    the result is attributable to sizing alone, never to different holdings.

    `vol` is a forward-vol forecast per ticker (annualised) from
    technical_research.vol_sizing.predicted_vol_panel — cluster c20, which
    beats plain trailing vol by +0.11 OOS IC (incremental IC +0.18, t = 21.5).

    `max_ratio` caps the spread between the largest and smallest weight within
    a side. Uncapped 1/vol concentrates the book into whichever names happen to
    look quietest, which is a good way to accumulate a hidden short-vol
    position; 4x is the usual practitioner clamp.

    Names with no forecast fall back to the side's median vol rather than being
    dropped, so the book composition never depends on data availability.
    """
    if w.empty:
        return w
    v = vol.reindex(w.index).astype(float)
    out = w.copy()

    for side in (+1, -1):
        mask = (np.sign(w) == side) & (w != 0)
        if not mask.any():
            continue
        gross = float(w[mask].abs().sum())
        vv = v[mask]
        med = vv.median()
        if not np.isfinite(med) or med <= 0:
            continue                       # no usable forecast: leave side as-is
        vv = vv.where(vv > 0).fillna(med)
        # clamp the vol spread before inverting, so the cap is on the ratio of
        # weights rather than on the raw forecast
        lo, hi = med / np.sqrt(max_ratio), med * np.sqrt(max_ratio)
        vv = vv.clip(lo, hi)
        inv = 1.0 / vv
        out[mask] = side * gross * (inv / inv.sum())
    return out


def buffered_long_short_weights(
    scores: pd.Series,
    prev_w: pd.Series,
    quantile: float = 0.20,
    buffer_mult: float = 2.0,
) -> pd.Series:
    """
    Long-short quintile spread with a hold buffer (turnover reduction).

    Entry band is the plain top/bottom `quantile`; a name already held stays
    in the book until it leaves the wider top/bottom `quantile * buffer_mult`
    band (2x is the standard practitioner convention, cf. MSCI index buffer
    zones). This trades away the churn of names oscillating around the
    quantile boundary while keeping the same signal. Each side is normalized
    to gross 1.0, so the book stays dollar-neutral.

    Requires quantile * buffer_mult <= 0.5 so the two hold bands cannot overlap.
    """
    s = scores.dropna()
    if len(s) < 10:
        return pd.Series(dtype=float)
    if quantile * buffer_mult > 0.5:
        raise ValueError("quantile * buffer_mult must be <= 0.5 (bands would overlap)")

    n_entry = max(1, int(len(s) * quantile))
    n_hold  = max(1, int(len(s) * quantile * buffer_mult))
    ranked  = s.sort_values(ascending=False)

    top_entry = set(ranked.index[:n_entry])
    top_hold  = set(ranked.index[:n_hold])
    bot_entry = set(ranked.index[-n_entry:])
    bot_hold  = set(ranked.index[-n_hold:])

    # Names that left the scoreable universe drop out automatically (& s.index)
    prev_longs  = set(prev_w[prev_w > 0].index) & set(s.index)
    prev_shorts = set(prev_w[prev_w < 0].index) & set(s.index)

    longs  = top_entry | (prev_longs & top_hold)
    shorts = bot_entry | (prev_shorts & bot_hold)

    w = pd.Series(0.0, index=s.index)
    w[list(longs)]  = +1.0 / len(longs)
    w[list(shorts)] = -1.0 / len(shorts)
    return w


def turnover(prev: pd.Series, new: pd.Series) -> float:
    """One-sided turnover between two weight vectors."""
    all_idx = prev.index.union(new.index)
    p = prev.reindex(all_idx).fillna(0.0)
    n = new.reindex(all_idx).fillna(0.0)
    return float((n - p).abs().sum())
