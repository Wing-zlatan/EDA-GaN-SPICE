"""Compatibility entry for gan_agent/service.py; both cases use the shared implementation."""
import sys
from . import service as _implementation

sys.modules[__name__] = _implementation
