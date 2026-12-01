"""Compatibility entry for scripts/experiments/fitting.py; both cases use the shared implementation."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fitting as _implementation

sys.modules[__name__] = _implementation
