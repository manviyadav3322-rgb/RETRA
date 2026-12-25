"""RTOShield backend API package.

Make sure the backend folder is importable so that ``preprocessing`` (which
holds the DomainClipper class used by the saved model) can be loaded.
"""

from __future__ import annotations

import sys
from pathlib import Path

_BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))
