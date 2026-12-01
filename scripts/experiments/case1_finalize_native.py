"""Compatibility entry for scripts/experiments/finalize_native.py; both cases use the shared implementation."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import finalize_native as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
