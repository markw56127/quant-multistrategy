"""
Volatility sizing — is the vol forecast good enough to size positions with?

A risk model must be judged on RISK, not on returns. So the book is held fixed
across schemes and only the WEIGHTS change; any difference in outcome is
attributable to the sizing rule alone. The book itself is drawn at random with
a fixed seed, deliberately: a book with alpha would confound a risk-model test
with a signal test.

The benchmark is NOT equal weighting. It is INVERSE TRAILING VOL, which every
desk already does for free. A vol forecast only earns its place by beating
that.

Decision-relevant metric
------------------------
Cross-sectional IC says the forecast RANKS names correctly. Sizing needs
CALIBRATION — the level has to be right too. So the test is a vol-targeting
one: scale each scheme to a 10% ex-ante annualised target and measure how close
ex-post realised vol lands. The best risk model is the one whose realised vol
tracks its target most tightly, because that is what makes a leverage decision
safe.

Findings that shaped this module
--------------------------------
`score.py`'s equal-weight-across-clusters rule is right for direction (every
cluster weak and similar) and WRONG for volatility, where one cluster dominates
by an order of magnitude: the 21-cluster composite scores OOS IC +0.31 and
LOSES to plain trailing vol (+0.56), while cluster c20 alone scores +0.67 with
incremental IC +0.18 (t = 21.5) over trailing vol. This module therefore sizes
on c20 — the average of rv20, rv60, ATR, Parkinson and Garman-Klass — not on
the composite. The averaging is the point: it beats every one of its members.
"""

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

import _console  # noqa: F401  -- forces UTF-8 stdout

from loguru import logger

HERE = Path(__file__).resolve().parent

# The five raw volatility estimators that make up cluster c20. Averaging them
# in rank space is what beats any single one.
C20_MEMBERS = ["vol_rv20", "vol_rv60", "vol_atr", "vol_parkinson", "vol_gk"]
TRADING_DAYS = 252


def predicted_vol(panel: pd.DataFrame, members: List[str] = None) -> pd.Series:
    """
    Forecast of forward volatility, in ANNUALISED UNITS (not a rank).

    Sizing needs a level, not an ordering, so the rank-average of the
    estimators is mapped back onto the cross-sectional distribution of rv20 by
    quantile matching. This keeps the ensemble's superior *ranking* while
    inheriting a sane *scale* from a real volatility measure.
    """
    members = [m for m in (members or C20_MEMBERS) if m in panel.columns]
    if not members:
        raise ValueError("no c20 members present in panel")

    df = pd.DataFrame({"date": panel["date"].values})
    ranks = [panel.groupby("date")[m].rank(pct=True) for m in members]
    df["r"] = pd.concat(ranks, axis=1).mean(axis=1).values
    df["r"] = df.groupby("date")["r"].rank(pct=True)          # re-rank the average
    df["anchor"] = panel["vol_rv20"].values

    # quantile-match to rv20's cross-sectional distribution, per date
    out = np.full(len(df), np.nan)
    for _, idx in df.groupby("date").groups.items():
        i = np.asarray(idx)
        r, a = df["r"].values[i], df["anchor"].values[i]
        ok = np.isfinite(r) & np.isfinite(a)
        if ok.sum() < 10:
            continue
        out[i[ok]] = np.quantile(a[ok], np.clip(r[ok], 0.001, 0.999))
    return pd.Series(out, index=panel.index)


def predicted_vol_panel(cache_dir: str = None) -> pd.DataFrame:
    """
    (T x N) forecast of forward volatility, annualised — for other sleeves.

    Same construction as `predicted_vol` but on wide frames, so a sleeve with a
    daily date index (e.g. factor_model) can look up `panel.loc[rebal_date]`
    directly. Built from the cached survivorship-free OHLCV cube.

    Uses cluster c20 (rv20, rv60, ATR, Parkinson, Garman-Klass averaged in rank
    space, then quantile-matched back onto rv20's cross-sectional scale). c20
    beats every one of its members individually and beats plain trailing vol by
    +0.11 OOS IC, with incremental IC +0.18 (t = 21.5).

    Lookahead: every estimator is strictly backward-looking, and the
    cross-sectional rank/quantile mapping uses only same-date information.
    """
    import sys
    sys.path.insert(0, str(HERE))
    from data_ohlcv import fetch_ohlcv_survivorship_free, FIELDS  # noqa: PLC0415
    from indicators import compute_indicators  # noqa: PLC0415
    from panel import load_config  # noqa: PLC0415

    cfg = load_config()
    d = cfg["data"]
    cache = cache_dir or str(HERE / d["cache_dir"])
    cache_path = Path(cache) / f"ohlcv_sf_{d['start_date']}_{d['end_date']}.parquet"
    if not cache_path.exists():
        raise FileNotFoundError(
            f"{cache_path} not found — run technical_research/run.py --rebuild first")

    long = pd.read_parquet(cache_path)
    ohlcv = {f: long[f].unstack("ticker") for f in FIELDS}
    ind = compute_indicators(ohlcv)

    members = [m for m in C20_MEMBERS if m in ind]
    logger.info(f"Vol forecast from {len(members)} estimators: {members}")

    # cross-sectional rank of each estimator, averaged
    ranks = [ind[m].rank(axis=1, pct=True) for m in members]
    avg = sum(ranks) / len(ranks)
    avg = avg.rank(axis=1, pct=True)

    anchor = ind["vol_rv20"]
    out = pd.DataFrame(np.nan, index=avg.index, columns=avg.columns)
    a_vals, r_vals = anchor.to_numpy(), avg.to_numpy()
    for i in range(len(avg)):
        a, r = a_vals[i], r_vals[i]
        ok = np.isfinite(a) & np.isfinite(r)
        if ok.sum() < 10:
            continue
        out.iloc[i, np.where(ok)[0]] = np.quantile(a[ok], np.clip(r[ok], .001, .999))
    return out


def _weights(scheme: str, g: pd.DataFrame, long_names, short_names) -> pd.Series:
    """Long-short weights summing to +0.5 / -0.5 under the given sizing rule."""
    w = pd.Series(0.0, index=g["ticker"].values)
    for side, names, gross in [("L", long_names, 0.5), ("S", short_names, -0.5)]:
        if len(names) == 0:
            continue
        if scheme == "equal":
            raw = pd.Series(1.0, index=names)
        else:
            col = "vol_rv20" if scheme == "trailing" else "_pred"
            v = g.set_index("ticker").loc[names, col].astype(float)
            v = v.replace(0.0, np.nan)
            raw = 1.0 / v
            raw = raw.fillna(raw.median())
        w.loc[names] = gross * (raw / raw.sum()).values
    return w


def run(panel: pd.DataFrame, cfg: dict, target_vol: float = 0.10,
        seed: int = 7, book_size: int = 20) -> pd.DataFrame:
    """
    Compare sizing schemes on an identical, randomly-drawn long-short book.

    `book_size` names per side. Kept CONCENTRATED (default 20x20) on purpose: a
    100x100 random market-neutral book realises ~2% annualised vol because
    idiosyncratic risk nets out almost entirely, and at that point per-name vol
    differences cannot move the portfolio. A position-level risk model is only
    testable where position-level risk matters.

    Records, per period and per scheme:
      ret     realised portfolio return
      eff_n   EFFECTIVE NUMBER OF RISK CONTRIBUTORS, 1 / sum(p_i^2) where
              p_i is position i's share of realised squared P&L. This is the
              direct measure of what inverse-vol weighting exists to achieve --
              equal risk contribution -- and unlike a vol-target it cannot be
              confounded by a binding leverage cap.
    """
    panel = panel.dropna(subset=["vol_rv20", "fwd_ret_5"]).copy()
    panel["_pred"] = predicted_vol(panel).values
    panel = panel.dropna(subset=["_pred"])

    rng = np.random.default_rng(seed)
    schemes = ["equal", "trailing", "predicted"]
    rows = []

    for d, g in panel.groupby("date"):
        if len(g) < 4 * book_size:
            continue
        tk = g["ticker"].values
        pick = rng.permutation(len(tk))
        longs, shorts = tk[pick[:book_size]], tk[pick[book_size:2 * book_size]]

        rec = {"date": d}
        for s in schemes:
            w = _weights(s, g, longs, shorts)
            r = g.set_index("ticker")["fwd_ret_5"].reindex(w.index).astype(float)
            contrib = (w * r).dropna()
            rec[s] = float(contrib.sum())
            sq = contrib.values ** 2
            tot = sq.sum()
            rec[f"{s}_effn"] = float(1.0 / np.sum((sq / tot) ** 2)) if tot > 0 else np.nan
        rows.append(rec)

    per = pd.DataFrame(rows).set_index("date").sort_index()

    # Vol-target each scheme on TRAILING realised vol (shifted -- no lookahead).
    # Cap is deliberately loose (20x): a tight cap binds on a diversified
    # market-neutral book and then the "targeting error" measures the cap
    # rather than the risk model, which invalidated an earlier version of this
    # test. Leverage this high is NOT a deployment proposal -- it exists so the
    # comparison is about forecast quality alone.
    ann = np.sqrt(TRADING_DAYS / cfg["panel"]["sample_every"])
    for s in schemes:
        rv = per[s].expanding(min_periods=26).std().shift(1) * ann
        lev = (target_vol / rv).clip(upper=20.0)
        per[f"{s}_vt"] = per[s] * lev
    return per


def report(panel: pd.DataFrame, cfg: dict, target_vol: float = 0.10) -> pd.DataFrame:
    per = run(panel, cfg, target_vol)
    oos = cfg["oos_start"]
    ann = np.sqrt(TRADING_DAYS / cfg["panel"]["sample_every"])

    print(f"\n{'=' * 76}")
    print("VOLATILITY SIZING — identical random book, weights differ only")
    print(f"{'=' * 76}")
    print(f"  book: random 20x20 long/short, seed 7 (no alpha, by design)")
    print(f"  benchmark: inverse TRAILING vol -- what a desk already does free")
    print(f"  target: {target_vol:.0%} annualised, leverage cap 20x (deliberately")
    print(f"          non-binding, so this measures the forecast not the cap)\n")

    print(f"  {'scheme':<12}{'period':<6}{'realised vol':>14}{'|error| to target':>19}")
    out = []
    for seg, sub in [("dev", per[per.index < oos]), ("OOS", per[per.index >= oos])]:
        for s in ["equal", "trailing", "predicted"]:
            v = sub[f"{s}_vt"].dropna()
            if len(v) < 10:
                continue
            rv = v.std() * ann
            err = abs(rv - target_vol)
            out.append({"scheme": s, "seg": seg, "realised_vol": rv, "err": err})
            print(f"  {s:<12}{seg:<6}{rv:>13.2%}{err:>18.2%}")
        print()

    df = pd.DataFrame(out)
    o = df[df["seg"] == "OOS"].set_index("scheme")
    if {"trailing", "predicted"}.issubset(o.index):
        gain = o.loc["trailing", "err"] - o.loc["predicted", "err"]
        print(f"  OOS targeting error: trailing {o.loc['trailing','err']:.2%} vs "
              f"predicted {o.loc['predicted','err']:.2%}  -> {gain:+.2%}")
        print(f"  {'PREDICTED WINS' if gain > 0 else 'no improvement over trailing vol'}")

    # Raw (un-targeted) dispersion: a better risk model should also produce a
    # more stable book period to period.
    print(f"\n  {'scheme':<12}{'OOS ann vol (untargeted)':>26}")
    for s in ["equal", "trailing", "predicted"]:
        v = per.loc[per.index >= oos, s].dropna()
        print(f"  {s:<12}{v.std() * ann:>25.2%}")

    # The direct measure: does the forecast equalise realised risk contribution?
    print(f"\n  -- Effective number of risk contributors (higher = better) --")
    print(f"  perfect equalisation would give {2 * 20} on a 20x20 book\n")
    print(f"  {'scheme':<12}{'dev':>10}{'OOS':>10}")
    effs = {}
    for s in ["equal", "trailing", "predicted"]:
        c = f"{s}_effn"
        d_ = per.loc[per.index < oos, c].mean()
        o_ = per.loc[per.index >= oos, c].mean()
        effs[s] = o_
        print(f"  {s:<12}{d_:>10.2f}{o_:>10.2f}")
    lift = effs["predicted"] - effs["trailing"]
    print(f"\n  OOS: predicted {effs['predicted']:.2f} vs trailing "
          f"{effs['trailing']:.2f}  ->  {lift:+.2f}")
    print(f"  {'PREDICTED WINS' if lift > 0 else 'no improvement over trailing vol'}"
          f" on risk equalisation")

    res = HERE / "results"
    res.mkdir(exist_ok=True)
    per.to_csv(res / "vol_sizing.csv")
    df.to_csv(res / "vol_sizing_summary.csv", index=False)
    return per


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(HERE))
    from panel import build_panel, load_config  # noqa: E402

    cfg = load_config()
    pnl = build_panel()
    pnl["date"] = pd.to_datetime(pnl["date"])
    report(pnl, cfg)
