"""
Scores the PRE-REGISTERED 2010-2015 extension of factor_model (see the header of
config_2010_2015.yaml). Written before the run finished; thresholds are not
changed after seeing results.

Bar (all must hold):
  1. net Sharpe > 0
  2. stationary-bootstrap P(Sharpe <= 0) < 0.10  (mean block 6 months, 10,000 draws)
  3. mean 1-month value rank IC > 0   (computed from the cached fundamentals + prices)

Run: python eval_2010_2015.py   (from factor_model/, in the trading-model env)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sharpe_uncertainty import MEAN_BLOCK, N_BOOT, sharpe, stationary_idx  # noqa: E402

ANN = 12
OUT = Path(__file__).resolve().parent / "results" / "backtest_2010_2015.csv"


def value_ic_and_coverage() -> tuple[float, int, float, float]:
    """Mean 1-month value rank IC, n rebalances, t-stat, and price-coverage fraction.

    Rebuilds the scores exactly as run.py does, from the cache_2010 caches the
    run just populated (no new network calls beyond cache misses).
    """
    import yaml
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sector_model"))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from data.sp500 import fetch_sp500_universe
    from universe_pit import (fetch_prices_survivorship_free, fetch_sectors,
                              historical_universe, membership_matrix)
    from data_fundamentals import fetch_cik_map, fetch_factor_fundamentals
    from factors import compute_factor_scores
    from market_cap import add_market_cap
    from forward_returns import holding_return

    cfg = yaml.safe_load(open(Path(__file__).resolve().parent / "config_2010_2015.yaml"))
    d, bt = cfg["data"], cfg["backtest"]
    cache = str(Path(__file__).resolve().parent / d["cache_dir"])
    tickers = historical_universe(d["start_date"], d["end_date"], cache_dir=cache)
    prices = fetch_prices_survivorship_free(tickers, d["start_date"], d["end_date"], cache_dir=cache)
    coverage = prices.shape[1] / len(tickers)
    valid = list(prices.columns)
    seed = fetch_sp500_universe(cache_dir=cache).set_index("Symbol")["GICS Sector"].to_dict()
    sectors = fetch_sectors(valid, seed=seed, cache_dir=cache)
    members_mat = membership_matrix(prices.index, cache_dir=cache)
    fund = fetch_factor_fundamentals(valid, prices.index, cache_dir=f"{cache}/factor_fund",
                                     cik_map=fetch_cik_map(cache_dir=cache))
    fund = add_market_cap(fund, prices, d["start_date"], cache_dir=cache)
    dates = prices.index
    ics = []
    for rd in dates[bt["warmup_days"]::bt["rebalance_freq"]]:
        row = members_mat.loc[rd]
        sc = compute_factor_scores(rd, prices, fund, sectors,
                                   members=set(row.index[row.values]),
                                   composite_factors=cfg["factors"]["composite"])
        if sc.empty:
            continue
        i = dates.get_loc(rd)
        j = min(i + bt["rebalance_freq"], len(dates) - 1)
        fwd = holding_return(prices, i, j).reindex(sc.index)
        ok = sc["value"].notna() & fwd.notna()
        if ok.sum() > 30:
            ics.append(sc.loc[ok, "value"].rank().corr(fwd[ok].rank()))
    ics = np.array(ics)
    t = ics.mean() / (ics.std(ddof=1) / np.sqrt(len(ics)))
    return float(ics.mean()), len(ics), float(t), coverage


def main():
    df = pd.read_csv(OUT, index_col=0, parse_dates=True)
    eq = df["capital"].resample("ME").last().ffill()
    r = eq.pct_change().dropna().to_numpy()
    n = len(r)
    s = sharpe(r)
    boot = np.array([sharpe(r[stationary_idx(n)]) for _ in range(N_BOOT)])
    p_le0 = float(np.mean(boot <= 0))
    cum = (1 + r).cumprod()
    dd = (cum / np.maximum.accumulate(cum) - 1).min()
    print(f"Months: {n}  ({eq.index[1].date()} -> {eq.index[-1].date()})")
    print(f"Net: total {cum[-1] - 1:+.1%}  Sharpe {s:.2f}  maxDD {dd:+.1%}")
    print(f"Bootstrap 95% CI [{np.percentile(boot, 2.5):.2f}, {np.percentile(boot, 97.5):.2f}]  "
          f"P(S<=0) = {p_le0:.3f}")

    ic, n_ic, t_ic, cov = value_ic_and_coverage()
    print(f"Value 1-month rank IC: {ic:+.4f} over {n_ic} rebalances (t = {t_ic:+.2f})")
    print(f"Price coverage of ever-members: {cov:.1%}  (missing {1 - cov:.1%}; survivorship residual)")

    checks = [("net Sharpe > 0", s > 0), ("P(S<=0) < 0.10", p_le0 < 0.10),
              ("mean value IC > 0", ic > 0)]
    print("\n== Verdict ==")
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")


if __name__ == "__main__":
    main()
