# This file marks the src/ directory as a Python package.
# Isse hum src.model, src.data_loader, etc. import kar sakte hain.

import sys

# Windows terminal UTF-8 support to avoid cp1252 charmap encoding errors with emojis
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
