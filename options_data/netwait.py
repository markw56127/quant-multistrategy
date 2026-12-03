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


def wait_for_network(host="query1.finance.yahoo.com", timeout=300, step=10):
    t0 = time.time()
    while True:
        try:
            socket.getaddrinfo(host, 443)
            return True
        except OSError:
            if time.time() - t0 > timeout:
                logger.error(f"network still down after {timeout}s; giving up this run")
                return False
            time.sleep(step)
