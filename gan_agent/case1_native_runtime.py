"""Compatibility entry for gan_agent/native_runtime.py; both cases use the shared implementation."""
import sys
from . import native_runtime as _implementation

sys.modules[__name__] = _implementation
