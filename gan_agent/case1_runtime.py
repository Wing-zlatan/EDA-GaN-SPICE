"""Compatibility entry for gan_agent/runtime.py; both cases use the shared implementation."""
import sys
from . import runtime as _implementation

sys.modules[__name__] = _implementation
