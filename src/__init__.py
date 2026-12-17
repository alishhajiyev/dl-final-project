import sys

for _s in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252; tables contain non-ASCII symbols
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
