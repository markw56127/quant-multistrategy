"""
Does our volatility forecast beat the literature's standard model?

`technical_research` benchmarked cluster c20 against PLAIN TRAILING VOL and won
(+0.67 vs +0.56 OOS IC). That is the right benchmark for "is this better than
doing nothing", but it is NOT the benchmark the volatility-forecasting
literature actually uses.

That benchmark is HAR-RV (Corsi 2009, "A Simple Approximate Long-Memory Model
of Realized Volatility"), which regresses future realised variance on realised
variance measured over short, medium and long horizons:

    log RV_fwd  =  c + b_s * log RV_short + b_m * log RV_med + b_l * log RV_long

It is deliberately simple, it captures the long-memory/volatility-cascade
structure of RV, and it is notoriously hard to beat. Any new vol model is
expected to clear it. We never tested it, so this module does.

Two outcomes, both worth having:
  - c20 adds nothing over HAR  -> our result shrinks to "we rediscovered a
    worse version of the standard model", and the sizing work needs reframing.
  - c20 adds incrementally     -> the ensemble genuinely contributes, and the
    claim survives its strongest test.

Adaptation to daily data
------------------------
Corsi's original components are daily/weekly/monthly RV built from INTRADAY
returns. With daily closes the 1-day component is just a squared daily return,
which is far too noisy to be a useful regressor. The standard daily-data
analogue shifts every horizon out one step — 5d / 22d / 66d — preserving the
short/medium/long cascade structure the model is actually about. That change is
documented here rather than buried, because it makes our HAR slightly weaker
than a true intraday HAR would be, i.e. it BIASES THIS TEST IN OUR FAVOUR.

Fitting discipline
------------------
HAR coefficients are fit on DEV DATA ONLY (pre-2025) and applied unchanged out
of sample, exactly as c20's cluster signs were. Neither model sees the OOS
window. The comparison is therefore fair in both directions.
"""

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

import _console  # noqa: F401  -- UTF-8 stdout

from loguru import logger

HERE = Path(__file__).resolve().parent

# Short / medium / long realised-vol horizons, in trading days.
HAR_WINDOWS = [5, 22, 66]
ANN = np.sqrt(252.0)
_EPS = 1e-8


def har_components(close: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Log realised vol over each HAR horizon, as wide (T x N) frames."""
    ret = close.pct_change().replace([np.inf, -np.inf], np.nan)
    out = {}
    for w in HAR_WINDOWS:
        rv = ret.rolling(w).std() * ANN
        out[f"har_{w}"] = np.log(rv.clip(lower=_EPS))
    return out


def fit_har(panel: pd.DataFrame, target: str, dev_mask: pd.Series) -> Dict:
    """
    Pooled OLS of log(forward vol) on the log HAR components, dev data only.

    Pooled rather than per-stock on purpose: 594 separate regressions would add
    594 x 4 free parameters, and this repo has repeatedly found that fitted
    per-unit parameters lose out of sample (signal_combiner; the per-sector test
    in technical_research). A pooled HAR is also the harder benchmark to beat,
    which is the point of a benchmark.
    """
    cols = [f"har_{w}" for w in HAR_WINDOWS]
    d = panel.loc[dev_mask, cols + [target]].dropna()
    X = np.column_stack([np.ones(len(d))] + [d[c].values for c in cols])
    y = np.log(d[target].clip(lower=_EPS).values)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    r2 = 1 - resid.var() / y.var()
    logger.info(f"HAR fit on {len(d):,} dev observations, in-sample R^2 = {r2:.3f}")
    logger.info("  coefficients: const %.3f  " % beta[0] +
                "  ".join(f"{c} {b:+.3f}" for c, b in zip(cols, beta[1:])))
    return {"beta": beta, "cols": cols, "r2_dev": r2}


def har_predict(panel: pd.DataFrame, fit: Dict) -> pd.Series:
    """Apply dev-fitted HAR coefficients. Returns predicted vol (not log)."""
    cols, beta = fit["cols"], fit["beta"]
    X = np.column_stack([np.ones(len(panel))] + [panel[c].values for c in cols])
    return pd.Series(np.exp(X @ beta), index=panel.index)


def report(panel: pd.DataFrame, cfg: dict, horizon: int = 21) -> pd.DataFrame:
    """Compare c20, plain trailing vol, and HAR-RV on the same OOS window."""
    import ic_study  # noqa: PLC0415

    target = f"fwd_vol_{horizon}"
    oos = cfg["oos_start"]
    dev_mask = panel["date"] < oos

    fit = fit_har(panel, target, dev_mask)
    panel = panel.copy()
    panel["har"] = har_predict(panel, fit).values

    def oos_ic(col: str):
        s = panel[panel["date"] >= oos].dropna(subset=[col, target])
        d = pd.DataFrame({"date": s["date"].values, "s": s[col].values,
                          "y": s[target].values})
        ics = ic_study.ic_series(d, "s", "y")
        return ics.mean(), ic_study.newey_west_t(ics, 5)

    print(f"\n{'=' * 76}")
    print(f"VOL BENCHMARK vs HAR-RV (Corsi 2009) — target {target}, OOS only")
    print(f"{'=' * 76}")
    # Equal-weight rank blend of the two. No fitted blend weight: this repo has
    # found repeatedly (signal_combiner; the per-sector test) that fitted
    # weights lose out of sample, and 1/N has nothing to overfit.
    panel["c20_har"] = (
        panel.groupby("date")["c20"].rank(pct=True)
        + panel.groupby("date")["har"].rank(pct=True)
    ) / 2.0

    print(f"  {'model':<44}{'OOS IC':>10}{'NW t':>9}")
    rows = []
    for label, col in [("vol_rv20   (plain trailing vol)", "vol_rv20"),
                       ("HAR-RV     (pooled, dev-fitted)", "har"),
                       ("c20        (our 5-estimator ensemble)", "c20"),
                       ("c20 + HAR  (equal-weight rank blend)", "c20_har")]:
        if col not in panel.columns:
            continue
        ic, t = oos_ic(col)
        rows.append({"model": col, "oos_ic": ic, "nw_t": t})
        print(f"  {label:<44}{ic:>+10.4f}{t:>+9.2f}")

    # ── The decisive test: incremental IC in BOTH directions ──────────────
    print(f"\n  ── Incremental content (residualise the target, then re-IC) ──")
    sub = panel[panel["date"] >= oos].dropna(subset=["har", "c20", target])
    inc = {}
    for base, extra in [("har", "c20"), ("c20", "har")]:
        vals = []
        for d, g in sub.groupby("date"):
            if len(g) < 50:
                continue
            x = g[base].rank(pct=True).values
            y = g[target].rank(pct=True).values
            resid = y - np.polyval(np.polyfit(x, y, 1), x)
            v = g[extra].rank(pct=True).values
            if np.std(v) > 1e-9:
                vals.append(np.corrcoef(v, resid)[0, 1])
        s = pd.Series(vals)
        inc[(base, extra)] = (s.mean(), ic_study.newey_west_t(s, 5))
        print(f"    {extra:<5} beyond {base:<5}: IC {s.mean():+.4f}  "
              f"(NW t {ic_study.newey_west_t(s, 5):+.2f})")

    a = inc[("har", "c20")][0]      # what c20 adds to HAR
    b = inc[("c20", "har")][0]      # what HAR adds to c20
    print(f"\n  VERDICT:")
    if a > 0.02 and a > b:
        print(f"    c20 adds MORE to HAR ({a:+.4f}) than HAR adds to c20 ({b:+.4f}).")
        print(f"    The ensemble survives its strongest benchmark.")
    elif b > a:
        print(f"    HAR adds MORE to c20 ({b:+.4f}) than c20 adds to HAR ({a:+.4f}).")
        print(f"    HAR-RV is the better core model; c20's claim should be")
        print(f"    reframed as 'comparable to, not better than, the standard'.")
    else:
        print(f"    Neither adds much to the other ({a:+.4f} / {b:+.4f}) — they are")
        print(f"    measuring the same thing by different routes.")

    out = pd.DataFrame(rows)
    (HERE / "results").mkdir(exist_ok=True)
    out.to_csv(HERE / "results" / "vol_benchmark.csv", index=False)
    return out


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(HERE))
    from panel import build_panel, load_config  # noqa: E402
    from data_ohlcv import fetch_ohlcv_survivorship_free, FIELDS  # noqa: E402
    import ic_study  # noqa: E402

    cfg = load_config()
    pnl = build_panel()
    pnl["date"] = pd.to_datetime(pnl["date"])

    d = cfg["data"]
    cache = Path(HERE / d["cache_dir"]) / f"ohlcv_sf_{d['start_date']}_{d['end_date']}.parquet"
    long = pd.read_parquet(cache)
    close = long["Close"].unstack("ticker")

    comp = har_components(close)
    for k, v in comp.items():
        stacked = v.stack(future_stack=True).rename(k).reset_index()
        stacked.columns = ["date", "ticker", k]
        pnl = pnl.merge(stacked, on=["date", "ticker"], how="left")

    clusters = pd.read_csv(HERE / "results" / "indicator_clusters.csv",
                           index_col=0)["cluster"]
    comps = ic_study.cluster_composites(pnl, clusters)
    pnl["c20"] = comps["c20"].values

    report(pnl, cfg)
