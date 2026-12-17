"""time_limit must kill a process blocked in a system call (a hung network read), also
under caffeinate as launchd runs it; atomic must leave no partial file on failure."""

import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from safeio import atomic

HERE = Path(__file__).resolve().parent
HANG = ("import socket, safeio; safeio.time_limit(2); s = socket.socket(); "
        "s.bind(('127.0.0.1', 0)); s.listen(); s.accept()")       # blocks forever in accept()


def _run(cmd):
    t0 = time.time()
    r = subprocess.run(cmd, cwd=HERE, capture_output=True, timeout=30)
    return r.returncode, time.time() - t0


def test_time_limit_kills_blocked_syscall():
    code, secs = _run([sys.executable, "-c", HANG])
    assert code == -signal.SIGALRM and secs < 10, (code, secs)


def test_time_limit_under_caffeinate():
    code, secs = _run(["/usr/bin/caffeinate", "-i", "-s", sys.executable, "-c", HANG])
    assert code != 0 and secs < 10, (code, secs)                 # caffeinate exits with its child


def test_atomic_leaves_nothing_on_failure():
    d = Path(tempfile.mkdtemp())
    target = d / "x.parquet"

    def half_write(tmp):
        tmp.write_text("partial")
        raise RuntimeError("killed mid-write")
    try:
        atomic(target, half_write)
    except RuntimeError:
        pass
    assert not target.exists() and not list(d.iterdir())
    atomic(target, lambda t: t.write_text("ok"))
    assert target.read_text() == "ok" and [p.name for p in d.iterdir()] == ["x.parquet"]


def test_market_day_labels_pre_open_as_previous_session():
    import datetime as dt
    from netwait import market_day
    U = dt.timezone.utc
    assert market_day(dt.datetime(2026, 12, 17, 8, 15, tzinfo=U)) == "2026-12-16"    # Thu 03:15 ET
    assert market_day(dt.datetime(2026, 12, 17, 22, 0, tzinfo=U)) == "2026-12-17"    # Thu 17:00 ET
    assert market_day(dt.datetime(2026, 12, 21, 9, 0, tzinfo=U)) == "2026-12-18"     # Mon pre-open -> Fri
    assert market_day(dt.datetime(2026, 12, 19, 18, 0, tzinfo=U)) == "2026-12-18"    # Saturday -> Fri
