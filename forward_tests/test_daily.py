"""Signal-day selection and the pre-open guard."""

import datetime as dt
import sys
import tempfile
from pathlib import Path

import pandas as pd

import daily

UTC = dt.timezone.utc
WED, THU = dt.date(2026, 12, 2), dt.date(2026, 12, 3)


def _day(capture=None, signal=False):
    tmp = Path(tempfile.mkdtemp())
    for sub in ("est", "params", "signals"):
        (tmp / sub).mkdir()
    saved = daily.ROOT, daily.signals.EST, daily.signals.PARAMS
    daily.ROOT, daily.signals.EST, daily.signals.PARAMS = tmp, tmp / "est", tmp / "params"
    try:
        if capture:
            (tmp / "est" / f"{WED}.parquet").touch()
            pd.DataFrame([{"kind": "stock", "capture": capture, "underlying": "AAPL"}]).to_csv(
                tmp / "params" / f"{WED}.csv", index=False)
        if signal:
            (tmp / "signals" / f"{WED}.csv").touch()
        return daily.signal_day_for(THU)
    finally:
        daily.ROOT, daily.signals.EST, daily.signals.PARAMS = saved


def test_thursday_choices():
    assert _day() == THU                               # nothing on Wednesday
    assert _day("after_hours") == THU                  # after-hours must not block the fallback
    assert _day("regular") == WED                      # usable Wednesday, job never ran
    assert _day("regular", signal=True) is None        # already done


def test_before_open():
    from netwait import before_open
    assert before_open(dt.datetime(2026, 12, 3, 8, 0, tzinfo=UTC))          # 03:00 ET Thu
    assert before_open(dt.datetime(2026, 12, 5, 18, 0, tzinfo=UTC))         # Saturday
    assert not before_open(dt.datetime(2026, 12, 3, 20, 0, tzinfo=UTC))     # 15:00 ET Thu
    assert not before_open(dt.datetime(2026, 12, 3, 23, 0, tzinfo=UTC))     # post-close fallback
