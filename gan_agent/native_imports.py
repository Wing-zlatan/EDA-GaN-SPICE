"""Locate checked-in simulator packages without importing legacy execution code."""
from __future__ import annotations

from pathlib import Path
import sys


def enable_native_imports() -> None:
    """Add only the shared catalog and native source package locations."""
    code_root = Path(__file__).resolve().parents[1]
    for path in (code_root / "shared", code_root / "nano31/src"):
        if not path.is_dir():
            raise FileNotFoundError(f"Native source directory is missing: {path}")
        value = str(path)
        if value not in sys.path:
            sys.path.insert(0, value)
