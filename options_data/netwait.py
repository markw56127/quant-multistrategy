"""Block until Yahoo's API host resolves (or a timeout passes). Jobs started during a brief
dark wake can run before the network is up, and then every download fails with
'curl: (6) Could not resolve host' (2026-10-13)."""

import socket
import time

from loguru import logger


def before_open(now=None) -> bool:
    """True before 09:30 ET on a weekday, or on a weekend. Chains saved then are stale quotes
    under the new date, and idempotency would make the real pre-close capture skip them.
    launchd runs missed slots on wake, so this happens whenever the Mac wakes overnight."""
    import datetime as dt
    from zoneinfo import ZoneInfo
    et = (now or dt.datetime.now(dt.timezone.utc)).astimezone(ZoneInfo("America/New_York"))
    return et.weekday() >= 5 or (et.hour, et.minute) < (9, 30)


def market_day(now=None) -> str:
    """The session a capture describes: today once the market has opened, otherwise the previous
    weekday. Estimates/ETF assets fetched at 00:15 Thursday are Wednesday's end-of-day values, and
    labeling them Thursday would make the real Thursday capture skip as 'already collected'."""
    import datetime as dt
    from zoneinfo import ZoneInfo
    et = (now or dt.datetime.now(dt.timezone.utc)).astimezone(ZoneInfo("America/New_York"))
    d = et.date()
    if before_open(now):
        d -= dt.timedelta(days=1)
        while d.weekday() >= 5:
            d -= dt.timedelta(days=1)
    return d.isoformat()


def wait_for_network(host="query1.finance.yahoo.com", timeout=300, step=10):
    """Wait up to `timeout` seconds of AWAKE time. time.monotonic() stops while the Mac sleeps
    (macOS), unlike time.time(): on 2026-12-17 a 300 s wall-clock wait expired after ~26 minutes
    of brief dark wakes, i.e. a few seconds actually awake, and the run gave up."""
    t0 = time.monotonic()
    while True:
        try:
            socket.getaddrinfo(host, 443)
            return True
        except OSError:
            if time.monotonic() - t0 > timeout:
                logger.error(f"network still down after {timeout}s; giving up this run")
                return False
            time.sleep(step)
