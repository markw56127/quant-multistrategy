"""
UTF-8 console setup — import once, at the top of any entry point.

Every report in this repo prints box-drawing characters and arrows ('═', '──',
'→', '≥'). A Windows console defaults to cp1252, cannot encode any of them, and
raises UnicodeEncodeError on the first such `print`. Because reports are
printed at the END of a run, this kills the script *after* all the compute is
finished — the worst possible time, and it took out a completed 20-minute
factor_model run before this module existed.

Import for the side effect:

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
    import console  # noqa: F401

Only ENTRY POINTS need this. Library modules write to whatever stdout the entry
point already reconfigured, so they inherit the fix for free.

`errors="replace"` rather than `"strict"`: a mangled glyph in a table header is
a cosmetic annoyance, whereas a crash after the compute is a lost run. Failure
to reconfigure at all is swallowed for the same reason — console setup must
never be the thing that breaks a job.
"""

import sys

for _stream in (sys.stdout, sys.stderr):
    try:
        if hasattr(_stream, "reconfigure"):
            _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001 — never let console setup break a run
        pass
