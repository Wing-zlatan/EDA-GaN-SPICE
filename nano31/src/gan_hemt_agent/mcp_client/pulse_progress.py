"""Bounded observations of a new local Pulse output; never controls a process."""
from pathlib import Path
import math
import re
import statistics
import time

from .pmms_client import PmmsProtocolError


class PulseProgress:
    """Reject sustained roundoff-scale stepping, leaving teardown to the owner.

    Only new uniquely named outputs in this exact runtime are observed. A
    cancelled RPC does not settle a solve: the existing unsafe-session recovery
    must still terminate and verify all of its owned processes before reuse.
    """

    def __init__(self, runtime, *, minimum_sample_s, window_s=15.,
                 max_bytes=64 * 2**20, clock=time.monotonic, record=None):
        self.root = Path(runtime).resolve() / 'tmp/.jms-meqlab/output.output'
        self.existing = {p: p.stat().st_size for p in self.root.glob('AgentPulse*') if p.is_file()}
        self.minimum_sample_s = minimum_sample_s
        self.window_s, self.max_bytes = window_s, max_bytes
        self.clock, self.record = clock, record
        self.bad_since = None
        self.previous_file = None

    def __call__(self):
        try:
            candidates = [p for p in self.root.glob('AgentPulse*')
                          if not p.suffix and p.is_file() and not p.is_symlink()
                          and p.resolve().parent == self.root
                          and (p not in self.existing or p.stat().st_size > self.existing[p])]
            path = max(candidates, key=lambda p: p.stat().st_mtime_ns) if candidates else None
        except OSError:
            return
        if path is None:
            return
        if path != self.previous_file:
            self.bad_since = None
            self.previous_file = path
        try:
            size = path.stat().st_size
            with path.open('rb') as stream:
                stream.seek(max(0, size - 16384))
                tail = stream.read(16384).decode('ascii', errors='ignore')
        except OSError:
            return  # A normal export/cleanup can race an observation.
        if re.search(r'\bEND\s*$', tail):
            self.bad_since = None
            return
        times = [float(v) for v in re.findall(r'time=\s*([\deE+.-]+)', tail)]
        times = [v for v in times if math.isfinite(v)]
        steps = [b-a for a, b in zip(times, times[1:]) if b >= a]
        threshold = max(128 * math.ulp(times[-1]), self.minimum_sample_s * 1e-8) if times else 0.
        tiny = (size >= 256*1024 and len(steps) >= 20
                and statistics.median(steps) <= threshold)
        now = self.clock()
        if not tiny:
            self.bad_since = None
        elif self.bad_since is None:
            self.bad_since = now
        reason = ('native_output_limit' if size >= self.max_bytes else
                  'sustained_roundoff_steps' if tiny and now-self.bad_since >= self.window_s else None)
        if reason is None:
            return
        evidence = {'reason': reason, 'file': str(path), 'bytes': size,
                    'last_simulation_time': times[-1] if times else None,
                    'median_reported_step': statistics.median(steps) if steps else None,
                    'step_threshold': threshold, 'window_s': self.window_s,
                    'state': 'terminal_unknown', 'simulation_replayed': False}
        if self.record:
            self.record(evidence)
        raise PmmsProtocolError('save_sim_result timed out: Pulse progress guard: ' + reason)
