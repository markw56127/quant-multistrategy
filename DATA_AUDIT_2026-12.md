# Data audit, December 2026: what the split and TTM fixes left behind

**Date:** 2026-12-02. Follows [SPLIT_FINDING.md](SPLIT_FINDING.md). All reruns use frozen configs.

| # | defect | evidence | fix |
|---|---|---|---|
| 1 | Share counts 1,000x or more wrong in some filings | PKG $20T, YUM $33,000T market cap | `shared/shares_pit.py`: cover count cross-checked against diluted shares or NI / EPS, point-in-time |
| 2 | Yahoo lists spin-offs as splits; they multiplied share counts | 101 odd ratios (EBAY 2.376, GE 1.281) | only true share-split ratios change the count |
| 3 | No market cap for 10% of member-days | GOOGL, META, V, UPS (per-class counts) | same module; coverage 90.0% -> 99.0% |
| 4 | Ticker now maps to a new SEC registrant, history lost | XOM, BLK, DIS, CI, AVGO, AEP and others | verified predecessor and override CIKs; book equity coverage 97.9% -> 99.9% |
| 5 | Recycled tickers: another company's prices and filings | BBT, BBBY, PARA, COL, HAR; IR before 2020-03; DD before 2017-09 | masked in `membership_matrix` |
| 6 | Names that stop trading were dropped from labels or given 0% | `dropna` / `fillna(0)` on forward returns | `shared/forward_returns.py`: exit at last price |
| 7 | Final panel label covered a partial month | 2026-06-12 row | dropped |
| 8 | Gross profit missing | 37% coverage | derive revenue - cost; 59% (rest are mostly banks, insurers) |
| 9 | A failed EDGAR download was cached as "no data" | `edgar_pit.fetch` | retries, then raises |
| 10 | PEAD mixed quarterly, YTD and annual EPS, and dated events at the LAST filing, often a year late | `_quarterly_series` | `earnings_model/events.py`: first filing, same-filing comparatives, Q4 = FY - 9M |

Tests: `shared/test_data_integrity.py`, `shared/test_edgar_pit.py`.

## Results (Sharpe, dev <2025 / OOS 2025+)

| | before (split + TTM fixed) | after |
|---|---|---|
| factor_model value+quality | -0.07 / -0.18 | **-0.03 / -0.11** |
| PEAD | +0.49 / -0.29 | **-0.16 / +1.30** |
| bake-off EW, gross | -0.44 / -0.42 | **-0.39 / -0.46** |
| bake-off ridge, gross | -0.01 / +0.41 | **-0.14 / +0.18** |
| bake-off XGBoost, gross | -0.06 / +0.70 | **-0.10 / +0.06** |

First two rows are recomputed from the committed and new `results/backtest.csv` with one formula, so
the "before" differs slightly from the figures quoted in SPLIT_FINDING.md.

2010-2015 pre-registered extension, rerun on corrected data: monthly net Sharpe -0.78,
P(S<=0) = 0.97, value IC -0.013. **Fails all three bars.**

PEAD's OOS +1.30 is NOT evidence of an edge: 18 periods (SE about 0.8), the opposite sign in the
9-year dev sample, and a window already viewed. Filing dates also lag the actual announcement.

## Still open

- V, STZ, HSY, ERIE, ARES and BRK-B after 2018 or so have no reliable share count (left missing).
- Ever-members with no free price data: survivorship remains (35% of 2010-2015 ever-members).
- Merged companies' share counts can lag up to a quarter after closing.
- `smallcap_factor`, `alpha_research`, `dynamic_trading`, `premia_portfolio` not rerun here.
- `sector_model/data/sec_edgar.py` (superseded) keeps the old market cap and quarterly logic.
