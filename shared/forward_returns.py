"""
Holding-period returns that keep names which stop trading mid-period.

price[end] / price[start] is NaN for a delisted name. Dropping it removes the name because of
something that happened AFTER the decision date; filling 0 ignores its last days of trading.
Here the position is closed at its last available price and held as cash. The true delisting
return after the last trade is not in free data.
"""

import pandas as pd


def holding_return(prices: pd.DataFrame, start: int, end: int) -> pd.Series:
    """Simple returns between integer row positions; NaN only if there is no entry price."""
    return prices.iloc[start:end + 1].ffill().iloc[-1] / prices.iloc[start] - 1.0
