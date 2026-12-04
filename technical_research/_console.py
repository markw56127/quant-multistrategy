"""
Force UTF-8 on stdout/stderr.

The report tables use box-drawing characters and arrows. On Windows the
console defaults to cp1252, which cannot encode them, and an otherwise
finished 20-minute analysis dies on a `print`. Imported for its side effect by
every module in this package that writes a report.

`errors="replace"` rather than `"strict"`: a mangled glyph in a header is an
annoyance, a crash after the compute is a lost run.
"""

import sys

for _stream in (sys.stdout, sys.stderr):
    try:
        if hasattr(_stream, "reconfigure"):
            _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001 — never let console setup break a run
        pass
