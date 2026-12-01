"""Native-process failures and output integrity, independent of fit acceptance."""
from __future__ import annotations

import math
import re
from pathlib import Path


class SimulatorLaunchError(Exception):
    """An environment failure must stop a worker, never become a bad candidate."""

    def __init__(self, executable: Path, cause: OSError):
        self.executable = str(executable)
        self.winerror = getattr(cause, "winerror", None)
        self.failure_category = (
            "windows_application_control" if self.winerror == 4551 else "simulator_launch"
        )
        super().__init__(f"Cannot launch {executable}: {cause}. "
                         "No numerical retry or automatic security-policy change is permitted.")


def last_numeric_row(path: Path) -> list[float]:
    # Do not read a 25 MB transient file just to check its terminal timestamp.
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 16384))
        tail = stream.read().decode("utf-8", errors="replace").splitlines()
    for line in reversed(tail):
        try:
            row = [float(value) for value in line.split()]
        except ValueError:
            continue
        if row:
            if not all(math.isfinite(value) for value in row):
                raise RuntimeError("Non-finite native output")
            return row
    raise RuntimeError("Native output contains no numeric records")


def validate_native_output(netlist: Path, expected: Path, returncode: int, stderr: str) -> None:
    log_path = netlist.parent / "ngspice.log"
    log = log_path.read_text(errors="replace") if log_path.exists() else stderr
    failed = re.search(r"simulation\(s\) aborted|timestep too small|^\s*(?:error:|fatal\b)",
                       log, re.IGNORECASE | re.MULTILINE)
    if returncode or failed or not expected.is_file() or not expected.stat().st_size:
        raise RuntimeError(f"ngspice failed or produced incomplete output: {log[-4000:]}")
    if not re.search(r"ngspice-[^\r\n]*\bdone\b", log, re.IGNORECASE):
        raise RuntimeError("Missing ngspice completion receipt")
    last = last_numeric_row(expected)
    for line in netlist.read_text(encoding="utf-8").splitlines():
        if line.lstrip().lower().startswith("tran "):
            stop = float(line.split()[2])
            if len(last) != 2 or last[0] < stop - max(abs(stop) * 1e-9, 1e-18):
                raise RuntimeError(f"Partial transient output: terminal time {last[0]} < {stop}")
            break
