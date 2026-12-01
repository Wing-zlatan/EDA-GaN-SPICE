from dataclasses import replace
import math
import re
from typing import Any, Protocol

class AnalysisSweep(Protocol):
    points: list[dict]
    conditions: dict
    scales: dict
    temperature_k: float
    current_per_mm: bool


PULSE_SOLVER_OPTIONS = {
    'legacy_strict_v1': 'method=gear maxord=2 reltol=1e-9 abstol=1e-16 vntol=1e-11 gmin=1e-10',
    # The Nano built-in gate node can diverge with the legacy relative
    # convergence criterion. Absolute voltage/current criteria stay unchanged.
    # maxord is explicitly reported as unsupported by this Nano build.
    'stable_gate_v2': 'method=gear reltol=1e-5 abstol=1e-16 vntol=1e-11 gmin=1e-10',
}


def time_windows(points: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    windows: list[list[dict[str, Any]]] = []
    for point in sorted(points, key=lambda row: float(row["time"])):
        if not windows or (
            float(windows[-1][0]["time"]) > 0
            and float(point["time"]) / float(windows[-1][0]["time"]) > 100
        ):
            windows.append([])
        windows[-1].append(point)
    return windows


def render_transient(
    sweep: AnalysisSweep,
    *,
    model_path: str,
    w_um: float,
    l_um: float,
    model_name: str = "asmhemt1010",
    solver_profile: str = 'legacy_strict_v1',
) -> str:
    import numpy as np

    c = sweep.conditions
    options = PULSE_SOLVER_OPTIONS[solver_profile]
    times = np.array([float(row["time"]) * sweep.scales["time"] for row in sweep.points])
    # Output the initial fast response finely. Refuse an infeasible uniform
    # output grid rather than losing the earliest measured transient points.
    step = min(float(times.min()) / 4, float(times.max()) / 200)
    if times.max() / step > 20_000:
        raise ValueError("Pulse output window is too broad")
    transition = c["pre_time"] + c["rise_time"]
    stop = transition + float(times.max()) + 2 * step
    return f"""ASM-HEMT 101.0 MeQLab native Pulse
.inc "{model_path}"
.temp {sweep.temperature_k - 273.15:.15g}
.options pei_gen_output=1 spice_output=1 numdgt=12 measdgt=12 ingold=2
.option {options}
x1 d g 0 0 {model_name} w={w_um * 1e-6:.15g} l={l_um * 1e-6:.15g}
vg g 0 PWL(0 {c["stress_vgs"]:.15g} {c["pre_time"]:.15g} {c["stress_vgs"]:.15g} {transition:.15g} {c["vgs"]:.15g})
vd d 0 PWL(0 {c["stress_vds"]:.15g} {c["pre_time"]:.15g} {c["stress_vds"]:.15g} {transition:.15g} {c["vds"]:.15g})
Hid idout 0 vd -1
.tran {step:.15g} {stop:.15g} {transition + float(times.min()) - step:.15g}
.print tran v(idout) v(g) v(d)
.end
"""


def pulse_windows(sweep: AnalysisSweep) -> list[AnalysisSweep]:
    """Repeat the identical stress history with bounded output acquisition windows.

    Each run starts at t=0 and includes the full pre-stress; only its printed
    acquisition interval changes. This preserves trap/thermal state while
    resolving logarithmic measured grids without millions of output rows.
    """
    return [replace(sweep, points=points) for points in time_windows(sweep.points)]


def pulse_current_divisor(sweep: AnalysisSweep, w_um: float) -> float:
    return w_um / 1000 if sweep.current_per_mm else 1.0


def transient_samples(payload: bytes) -> list[list[float]]:
    text = payload.decode("utf-8-sig")
    if "Transient Analysis" not in text or not re.search(
        r"time\s+v\(idout\)\s+v\(g\)\s+v\(d\)", text, re.IGNORECASE
    ):
        raise ValueError("Missing native transient output headers")
    rows = []
    for line in text.splitlines():
        tokens = line.split()
        if len(tokens) == 4:
            try:
                values = [float(token.replace("D", "e")) for token in tokens]
            except ValueError:
                continue
            if not all(math.isfinite(value) for value in values):
                raise ValueError("Non-finite native transient output")
            rows.append(values)
    if len(rows) < 2:
        raise ValueError("Native transient has no complete time series")
    if any(b[0] < a[0] for a, b in zip(rows, rows[1:])):
        raise ValueError("Native transient time goes backwards")
    return rows


def transient_records(
    sweep: AnalysisSweep, payload: bytes, *, w_um: float, current_scale: float = 1.0
) -> list[dict[str, Any]]:
    import numpy as np

    data = np.array(transient_samples(payload))
    transition = sweep.conditions["pre_time"] + sweep.conditions["rise_time"]
    absolute = np.array(
        [float(row["time"]) * sweep.scales["time"] + transition for row in sweep.points]
    )
    if absolute.min() < data[0, 0] or absolute.max() > data[-1, 0]:
        raise ValueError("Native transient does not cover all requested times")
    for column, key in ((2, "vgs"), (3, "vds")):
        biases = np.interp(absolute, data[:, 0], data[:, column])
        if not np.allclose(biases, sweep.conditions[key], rtol=1e-6, atol=1e-8):
            raise ValueError(f"Wrong native transient bias {key}")
    current = (
        np.interp(absolute, data[:, 0], data[:, 1])
        / pulse_current_divisor(sweep, w_um)
        / sweep.scales["id"]
        * current_scale
    )
    return [
        {**point, "id": float(value), "simulation_source": "meqlab_native_transient"}
        for point, value in zip(sweep.points, current, strict=True)
    ]
