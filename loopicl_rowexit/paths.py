"""Repository paths, and the two pinned upstream checkouts put on ``sys.path``.

``scripts/setup.sh`` clones them into ``external/``:
    external/loopicl  github.com/amirbalef/loopicl  @ 4f762f5  (model code + released weights)
    external/tabicl   github.com/soda-inria/tabicl  @ d83091b  (synthetic prior, used to train the gate)
Neither is modified.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOOPICL_SRC = ROOT / "external" / "loopicl" / "src"
TABICL_ROOT = ROOT / "external" / "tabicl"
TABICL_SRC = TABICL_ROOT / "src"

for _p in (LOOPICL_SRC, TABICL_SRC):
    if not _p.exists():
        raise ImportError(f"{_p} is missing: run scripts/setup.sh first")
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
