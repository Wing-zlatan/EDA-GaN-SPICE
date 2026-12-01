"""Project-owned NanoSpice transient netlists, protocol and strict output validation."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

from gan_config.native_recovery import (
    render_transient as _render_transient,
    pulse_windows as pulse_windows,
    pulse_current_divisor as _pulse_current_divisor,
    transient_records as _transient_records,
)


from gan_hemt_agent.datasets import load_dataset_records
from gan_hemt_agent.mcp_client.analysis_data import AnalysisSweep
from gan_hemt_agent.models import DatasetSpec


def render_transient(sweep, *, nf=1.0, field_plate_geometry=None, **kwargs):
    from gan_config.geometry import nf_assignment
    text = _render_transient(sweep, **kwargs)
    suffix = nf_assignment(nf)
    if field_plate_geometry:
        from gan_hemt_agent.extraction.fieldplates import geometry_values
        suffix += ''.join(f' {n.lower()}={v:.15g}' for n, v in geometry_values(field_plate_geometry).items())
    if not suffix:
        return text
    return "\n".join(line + suffix if line.startswith("x1 ") else line
                     for line in text.splitlines()) + "\n"


def pulse_current_divisor(sweep, w_um, nf=1.0):
    from gan_config.geometry import finger_count
    return _pulse_current_divisor(sweep, w_um * finger_count(nf))


def transient_records(sweep, payload, *, w_um, current_scale=1.0, nf=1.0):
    from gan_config.geometry import finger_count
    return _transient_records(sweep, payload, w_um=w_um * finger_count(nf), current_scale=current_scale)


def pulse_sweeps(spec: DatasetSpec) -> list[AnalysisSweep]:
    factors = {
        "s": 1.0,
        "ms": 1e-3,
        "us": 1e-6,
        "ns": 1e-9,
        "V": 1.0,
        "mV": 1e-3,
        "A/mm": 1.0,
        "mA/mm": 1e-3,
        "A": 1.0,
        "mA": 1e-3,
    }
    scales = {}
    for key in ("time", "pre_time", "rise_time", "vgs", "vds", "stress_vgs", "stress_vds", "id"):
        default = "s" if key.endswith("time") else "A/mm" if key == "id" else "V"
        unit = spec.units.get(key, default)
        allowed = (
            {"s", "ms", "us", "ns"}
            if key.endswith("time")
            else {"A", "mA", "A/mm", "mA/mm"}
            if key == "id"
            else {"V", "mV"}
        )
        if unit not in allowed:
            raise ValueError(f"Unsupported Pulse unit {key}={unit}")
        scales[key] = factors[unit]
    grouped: dict[tuple, list[dict[str, Any]]] = {}
    for row in load_dataset_records(spec):
        if float(row.get("vbs", 0)) != 0 or float(row.get("ref_vs", 0)) != 0:
            raise ValueError("MeQLab Pulse currently requires vbs=0 and ref_vs=0")
        temperature = float(row.get("temperature", 300.0))
        if spec.units.get("temperature", "K") in {"C", "degC"}:
            temperature += 273.15
        elif spec.units.get("temperature", "K") != "K":
            raise ValueError("Unsupported Pulse temperature unit")
        values = {
            key: float(row.get(key, spec.protocol.get(key, default / scales[key]))) * scales[key]
            for key, default in (
                ("vgs", math.nan),
                ("vds", math.nan),
                ("stress_vgs", -5.0),
                ("stress_vds", 25.0),
                ("pre_time", 1e-3),
                ("rise_time", 1e-9),
            )
        }
        time = float(row["time"]) * scales["time"]
        if (
            not all(
                math.isfinite(value)
                for value in [*values.values(), temperature, time, float(row["id"])]
            )
            or temperature <= 0
            or time <= 0
            or values["pre_time"] <= 0
            or values["rise_time"] <= 0
        ):
            raise ValueError("Invalid Pulse coordinates or protocol")
        identity = (
            str(row.get("dataset_id", spec.id)),
            str(row.get("pulse_id", "pulse")),
            temperature,
            *values.values(),
        )
        grouped.setdefault(identity, []).append(row)
    result = []
    for identity, rows in sorted(grouped.items(), key=lambda item: str(item[0])):
        rows.sort(key=lambda row: float(row["time"]))
        if len({float(row["time"]) for row in rows}) != len(rows):
            raise ValueError("Duplicate Pulse time coordinates")
        name = "pulse_" + hashlib.sha256(json.dumps([spec.id, identity]).encode()).hexdigest()[:16]
        result.append(
            AnalysisSweep(
                name,
                "pulse",
                rows,
                ["id"],
                ["Pulse"],
                identity[2],
                None,
                dict(
                    zip(
                        ("vgs", "vds", "stress_vgs", "stress_vds", "pre_time", "rise_time"),
                        identity[3:],
                        strict=True,
                    )
                ),
                scales,
                current_per_mm="/mm" in spec.units.get("id", "A/mm"),
            )
        )
    return result


def render_pulse_pms(sweep: AnalysisSweep, *, w_um: float, l_um: float, nf: float = 1.0, field_plate_geometry=None) -> str:
    from gan_config.geometry import nf_assignment
    nf_text = nf_assignment(nf, separator=",")
    if field_plate_geometry:
        from gan_hemt_agent.extraction.fieldplates import geometry_values
        nf_text += ''.join(f',{n.lower()}={v:.15g}' for n, v in geometry_values(field_plate_geometry).items())
    conditions = ",".join(f"{key}={value:.15g}" for key, value in sweep.conditions.items())
    lines = [
        "// Primarius Technologies Co., Ltd.",
        "// Sweep Data",
        f"{{group={sweep.page_names[0]},y=(Id),x=Time,p=NoP(0),condition=({conditions}),device=(type=Mosfet,polarity=NMOS,w={w_um:.15g},t={sweep.temperature_k - 273.15:.15g},l={l_um:.15g}{nf_text})}}",
    ]
    lines.extend(
        f"{float(row['time']) * sweep.scales['time']:.15g}\t{float(row['id']) * sweep.scales['id']:.15g}"
        for row in sweep.points
    )
    return "\n".join(lines) + "\n"
