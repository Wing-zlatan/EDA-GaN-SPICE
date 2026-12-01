"""Compatibility entry for gan_agent/jobs.py; both cases use the shared implementation."""
import sys
from . import jobs as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
