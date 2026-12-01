"""Explicit absolute-time Pulse PMS input; voltages are waveform observations."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

from gan_config.pulse_waveform import (
    PROTOCOL as PROTOCOL, validate_protocol as validate_protocol, voltage_at as voltage_at,
)


def _fields(text):
    result, depth, start = {}, 0, 0
    parts = []
    for i, char in enumerate(text):
        depth += (char == "(") - (char == ")")
        if depth < 0:
            raise ValueError("Unbalanced Pulse PMS header")
        if char == "," and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    if depth:
        raise ValueError("Unbalanced Pulse PMS header")
    parts.append(text[start:])
    for part in parts:
        key, separator, value = part.partition("=")
        key, value = key.strip().lower(), value.strip()
        if not separator or not key or not value or key in result:
            raise ValueError("Invalid/duplicate Pulse PMS header field")
        result[key] = value
    return result


def _tuple(text):
    if not text.startswith("(") or not text.endswith(")"):
        raise ValueError("Pulse PMS tuple required")
    return text[1:-1]


def _number(value):
    result = float(str(value).replace("D", "e").replace("d", "e"))
    if not math.isfinite(result):
        raise ValueError("Pulse data must be finite")
    return result






def read_pulse_pms(path):
    path = Path(path)
    raw = path.read_bytes()
    text = raw.decode("utf-8-sig", errors="strict")
    blocks, comments, header, rows = [], [], None, []

    def finish():
        if header is None:
            return
        if not rows or any(b[0] <= a[0] for a, b in zip(rows, rows[1:])):
            raise ValueError("Pulse time must be nonempty and strictly increasing")
        timing = header["timing"]
        start, stop, step = (timing[k] for k in ("tstart", "tstop", "tstep"))
        count = round((stop - start) / step)
        if len(rows) != count + 1 or any(
            not math.isclose(row[0], start + i * step, rel_tol=1e-10, abs_tol=1e-15)
            for i, row in enumerate(rows)
        ):
            raise ValueError("Pulse samples do not cover the declared complete time grid")
        blocks.append({**header, "rows": list(rows)})

    for line_number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        if line.startswith("//"):
            comments.append(line[2:].strip())
            continue
        try:
            if line.startswith("{"):
                finish()
                if not line.endswith("}"):
                    raise ValueError("Unclosed Pulse PMS header")
                fields = _fields(line[1:-1])
                if set(fields) != {"group", "y", "x", "p", "condition", "device"}:
                    raise ValueError("Pulse PMS needs group/y/x/p/condition/device")
                columns = [s.strip().lower() for s in _tuple(fields["y"]).split(",")]
                if (
                    fields["x"].lower() != "time"
                    or len(columns) != 3
                    or set(columns) != {"id", "vg", "vd"}
                ):
                    raise ValueError("Pulse PMS requires Time and labelled Id/Vg/Vd columns")
                if not re.fullmatch(r"(?:None|NoP)\(0(?:\.0+)?\)", fields["p"], re.I):
                    raise ValueError("Pulse PMS requires an explicit single None/NoP(0) branch")
                timing = {k: _number(v) for k, v in _fields(_tuple(fields["condition"])).items()}
                if (
                    set(timing) != {"tstart", "tstop", "tstep"}
                    or timing["tstart"] < 0
                    or timing["tstop"] <= timing["tstart"]
                    or timing["tstep"] <= 0
                ):
                    raise ValueError("Pulse PMS requires valid tstart/tstop/tstep")
                device = _fields(_tuple(fields["device"]))
                if not {"type", "polarity", "w", "l", "t"} <= set(device) or set(device) - {
                    "type",
                    "polarity",
                    "w",
                    "l",
                    "t",
                    "nf",
                }:
                    raise ValueError("Pulse PMS requires explicit device W/L/T")
                if device["type"].lower() != "mosfet" or device["polarity"].upper() != "NMOS":
                    raise ValueError("Unsupported Pulse device container")
                geometry = {
                    "w_um": _number(device["w"]),
                    "l_um": _number(device["l"]),
                    "nf": _number(device.get("nf", 1)),
                }
                temperature = _number(device["t"]) + 273.15
                if (
                    min(geometry.values()) <= 0
                    or not geometry["nf"].is_integer()
                    or temperature <= 0
                ):
                    raise ValueError("Invalid Pulse geometry/temperature")
                header = {
                    "group": fields["group"],
                    "columns": columns,
                    "timing": timing,
                    "geometry": geometry,
                    "temperature": temperature,
                    "nf_defaulted": "nf" not in device,
                }
                rows = []
            else:
                if header is None:
                    raise ValueError("Pulse numeric data precedes header")
                row = [_number(v) for v in line.split()]
                if len(row) != 4:
                    raise ValueError("Pulse data requires exactly four labelled columns")
                rows.append(row)
        except (ValueError, KeyError) as error:
            raise ValueError(f"{path.name}:{line_number}: {error}") from error
    finish()
    if not blocks:
        raise ValueError("No Pulse waveform PMS blocks")
    return {
        "blocks": blocks,
        "comments": comments,
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "source_kind": "same_engine_synthetic_demo"
        if any("synthetic same-engine" in c.lower() for c in comments)
        else "unspecified",
    }


def pms_records(path, protocol=None):
    parsed = read_pulse_pms(path)
    if protocol is not None:
        protocol = validate_protocol(protocol)
    records = []
    for index, block in enumerate(parsed["blocks"]):
        if protocol is not None:
            for key in ("tstart", "tstop", "tstep"):
                if not math.isclose(
                    block["timing"][key], protocol[key + "_s"], rel_tol=1e-10, abs_tol=1e-15
                ):
                    raise ValueError("Pulse protocol disagrees with PMS time grid")
        identity = hashlib.sha256(
            json.dumps(
                [index, block["geometry"], block["temperature"], protocol], sort_keys=True
            ).encode()
        ).hexdigest()[:20]
        for values in block["rows"]:
            labelled = dict(zip(block["columns"], values[1:], strict=True))
            row = dict(
                time=values[0],
                id=labelled["id"],
                vgs=labelled["vg"],
                vds=labelled["vd"],
                temperature=block["temperature"],
                **block["geometry"],
                pulse_protocol=PROTOCOL,
                pulse_id=identity,
                source_block=index + 1,
            )
            if protocol is not None:
                for axis, key in (("gate", "vgs"), ("drain", "vds")):
                    if not math.isclose(
                        row[key],
                        voltage_at(row["time"], protocol[axis]),
                        rel_tol=1e-7,
                        abs_tol=1e-8,
                    ):
                        raise ValueError(
                            f"PMS {key} waveform disagrees with explicit PULSE protocol"
                        )
            records.append(row)
    return records


def mediate_records(payload, protocol, *, current_sign):
    """Read the supplied Time,Vg,Vd,I(VD) print order with an explicit sign."""
    validate_protocol(protocol)
    if isinstance(current_sign, bool) or current_sign not in (-1, 1):
        raise ValueError("Explicit current sign +1/-1 required")
    text = payload.decode("utf-8-sig") if isinstance(payload, bytes) else payload
    if not re.search(r"time\s+v\(g\)\s+v\(d\)\s+i\(vd\)", text, re.I):
        raise ValueError("Expected Time,Vg,Vd,I(VD) native output headers")
    rows = []
    for line in text.splitlines():
        tokens = line.split()
        if len(tokens) != 4:
            continue
        try:
            values = [_number(v) for v in tokens]
        except ValueError:
            # Text headers are allowed; numeric NaN/Inf is a failed response.
            if any(v.lower().strip("+-") in {"nan", "inf", "infinity"} for v in tokens):
                raise
            continue
        rows.append(dict(time=values[0], vgs=values[1], vds=values[2], id=values[3] * current_sign))
    if len(rows) < 2 or any(b["time"] <= a["time"] for a, b in zip(rows, rows[1:])):
        raise ValueError("Incomplete/non-increasing native Pulse output")
    for row in rows:
        for axis, key in [("gate", "vgs"), ("drain", "vds")]:
            if not math.isclose(
                row[key], voltage_at(row["time"], protocol[axis]), rel_tol=1e-6, abs_tol=1e-8
            ):
                raise ValueError("Wrong native Pulse waveform bias")
    return rows


def import_bundle(source, protocol_path, output):
    """Copy the original input and publish a loader-ready, traceable bundle."""
    import shutil
    import pandas as pd

    source, protocol_path, output = map(Path, (source, protocol_path, output))
    protocol = json.loads(protocol_path.read_text(encoding="utf-8-sig"))
    parsed = read_pulse_pms(source)
    rows = pms_records(source, protocol)
    if output.exists():
        raise ValueError("A new output directory is required")
    output.mkdir(parents=True)
    shutil.copy2(source, output / "pulse.pms")
    shutil.copy2(protocol_path, output / "protocol.json")
    pd.DataFrame(rows).to_csv(output / "pulse.csv", index=False, float_format="%.17g")
    provenance = {
        "source_file": source.name,
        "source_sha256": parsed["source_sha256"],
        "source_kind": parsed["source_kind"],
        "source_comments": parsed["comments"],
        "protocol_sha256": hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
        "geometry_units": "PMS w/l in um; nf defaults to 1 only when absent, recorded per block",
        "time_reference": "absolute; t=0 retained",
        "current_semantics": "PMS Id in A, unchanged; raw Nano I(VD) requires declared sign",
        "blocks": [
            dict(
                geometry=b["geometry"],
                temperature_k=b["temperature"],
                nf_defaulted=b["nf_defaulted"],
                timing=b["timing"],
                columns=b["columns"],
            )
            for b in parsed["blocks"]
        ],
        "samples": len(rows),
        "native_calls": 0,
    }
    manifest = {
        "schema_version": 2,
        "device_id": "pulse-waveform-import",
        "datasets": [
            {
                "id": "pulse_waveform" if len(parsed["blocks"]) == 1 else f"pulse_waveform_{i + 1}",
                "kind": "pulse",
                "path": "pulse.pms",
                "format": "pulse_pms",
                "units": {"time": "s", "id": "A", "vgs": "V", "vds": "V", "temperature": "K"},
                "protocol": protocol,
                "metadata": provenance | {"source_block": i + 1},
                "geometry": block["geometry"],
            }
            for i, block in enumerate(parsed["blocks"])
        ],
        "metadata": {
            "data_role": "format_demo"
            if parsed["source_kind"] == "same_engine_synthetic_demo"
            else "supplied_data",
            "source_kind": parsed["source_kind"],
            "independent_measurement_verified": False,
        },
    }
    for name, value in [("manifest.json", manifest), ("provenance.json", provenance)]:
        (output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")
    return provenance


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(import_bundle(args.source, args.protocol, args.output), ensure_ascii=False))


if __name__ == "__main__":
    main()
