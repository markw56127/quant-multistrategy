"""
Two safeguards for the scheduled jobs.

time_limit(seconds): the process is killed by SIGALRM once the limit passes, even while
    blocked inside a network call. launchd will not start a job while an earlier copy is
    still running, so one stuck run (likely the 2026-11-24 network drop) silently blocked
    every later run for 9 days. With a limit, the next scheduled slot always gets to run.

atomic(path, write): write to `<name>.tmp`, then rename into place. A job killed mid-write
    leaves either the complete file or none. A half-written file would count as "already
    collected" and make every retry skip it.
"""

import os
import signal
from pathlib import Path


SF_DATALESS = 0x40000000          # macOS: file content lives only in iCloud (Optimize Mac Storage)


def is_dataless(path) -> bool:
    """True if the file is an iCloud placeholder. A foreground program that opens one triggers a
    download, but a background (launchd) job gets `[Errno 11] Resource deadlock avoided`.
    stat() only reads metadata, so this check works on placeholders."""
    return bool(os.stat(path).st_flags & SF_DATALESS)


def time_limit(seconds: int) -> None:
    """Kill this process after `seconds`. Python installs no SIGALRM handler, so the default
    action (terminate) applies even inside blocking system calls."""
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.alarm(int(seconds))


def atomic(path, write) -> None:
    """write(tmp_path) then rename to `path`. The temp name ends in .tmp, so globs for
    *.parquet / *.csv never see a partial file."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
