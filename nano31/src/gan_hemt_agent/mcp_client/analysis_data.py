"""Native MeQLab C-V/RF sweeps and labelled PDA result validation.

The RF columns follow the official PMS demo's matrix order (11,12,21,22),
which differs from Touchstone text order. Canonical dataset loading handles
that conversion before this module sees the records. Result groups and column
labels, rather than ZIP entry order, identify every simulated observable.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import zipfile
from dataclasses import dataclass, field, replace
from typing import Any

from gan_hemt_agent.datasets import load_dataset_records
from gan_hemt_agent.models import DatasetKind, DatasetSpec

CV_COLUMNS = ("cgs", "cgd", "cds")
RF_COLUMNS = tuple(f"s{i}{j}_{part}" for i in (1, 2) for j in (1, 2) for part in ("re", "im"))
RF_LABELS = tuple(f"s{i}{j}{part}" for i in (1, 2) for j in (1, 2) for part in ("r", "i"))


@dataclass
class AnalysisSweep:
    data_source_name: str
    kind: str
    points: list[dict[str, Any]]
    columns: list[str]
    page_names: list[str]
    temperature_k: float
    frequency_hz: float | None
    conditions: dict[str, float]
    scales: dict[str, float] = field(default_factory=dict)
    port_order: tuple[str, str] = ("g", "d")
    capacitance_via_rf: bool = False
    current_per_mm: bool = True

    @property
    def name(self) -> str:
        return self.data_source_name

    @property
    def x_name(self) -> str:
        if self.kind == "pulse":
            return "time"
        return "vgs" if self.kind == "cv" and not self.capacitance_via_rf else "frequency"

    @property
    def x_values(self) -> list[float]:
        return [float(row[self.x_name]) * self.scales.get(self.x_name, 1.0) for row in self.points]


def _scale(spec: DatasetSpec, key: str) -> float:
    defaults = {"temperature": "K", "frequency": "Hz", "cgs": "F", "cgd": "F", "cds": "F"}
    unit = spec.units.get(key, defaults.get(key, "V"))
    options = (
        {"Hz": 1.0, "kHz": 1e3, "MHz": 1e6, "GHz": 1e9}
        if key == "frequency"
        else {"F": 1.0, "mF": 1e-3, "uF": 1e-6, "nF": 1e-9, "pF": 1e-12, "fF": 1e-15}
        if key in CV_COLUMNS
        else {"K": 1.0, "C": 1.0, "degC": 1.0}
        if key == "temperature"
        else {"V": 1.0, "mV": 1e-3}
    )
    if unit not in options:
        raise ValueError(f"Unsupported MeQLab unit {unit!r} for {key} in {spec.id}")
    return options[unit]


def _number(row: dict[str, Any], key: str, default: float | None = None) -> float:
    try:
        value = float(row.get(key, default))  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Missing or invalid MeQLab input {key}") from exc
    if not math.isfinite(value):
        raise ValueError(f"Non-finite MeQLab input {key}={value}")
    return value


def analysis_sweeps(spec: DatasetSpec, *, data_source_prefix: str = "") -> list[AnalysisSweep]:
    """Split canonical records into one source per protocol, bias and temperature."""
    if spec.kind not in {DatasetKind.CV, DatasetKind.SPARAM}:
        raise ValueError(f"Unsupported native analysis kind {spec.kind}")
    if spec.kind == DatasetKind.SPARAM:
        if not math.isclose(spec.z0_ohm, 50.0, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("MeQLab native RF simulation requires 50 ohm reference impedance")
        if spec.format == "touchstone":
            import skrf

            network = skrf.Network(str(spec.path))
            if network.nports != 2 or not (abs(network.z0 - 50.0) <= 1e-12).all():
                raise ValueError("MeQLab requires a two-port Touchstone file referenced to 50 ohm")
    rows = load_dataset_records(spec)
    if not rows:
        raise ValueError(f"Empty MeQLab analysis dataset {spec.id}")
    columns = list(CV_COLUMNS if spec.kind == DatasetKind.CV else RF_COLUMNS)
    scales = {key: _scale(spec, key) for key in ("vgs", "vds", "vbs", "ref_vs", "frequency")}
    if spec.kind == DatasetKind.CV:
        scales.update({key: _scale(spec, key) for key in CV_COLUMNS})
    temp_c = spec.units.get("temperature", "K") in {"C", "degC"}
    _scale(spec, "temperature")
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for original in rows:
        row = dict(original)
        for column in columns:
            _number(row, column)
        default_temperature = 26.85 if temp_c else 300.0
        temperature = _number(row, "temperature", default_temperature) + (273.15 if temp_c else 0.0)
        vgs = _number(row, "vgs") * scales["vgs"]
        vds = _number(row, "vds") * scales["vds"]
        frequency = _number(row, "frequency", 1e4 if spec.kind == DatasetKind.CV else None)
        frequency *= scales["frequency"]
        if temperature <= 0.0 or frequency <= 0.0:
            raise ValueError("MeQLab frequency and absolute temperature must be positive")
        row.setdefault("temperature", default_temperature)
        row.setdefault("frequency", frequency / scales["frequency"])
        identity = tuple(str(row.get(key, "")) for key in ("dataset_id", "sweep_id", "pulse_id"))
        constants = (
            temperature,
            vds,
            _number(row, "vbs", 0.0) * scales["vbs"],
            _number(row, "ref_vs", 0.0) * scales["ref_vs"],
            frequency if spec.kind == DatasetKind.CV else vgs,
        )
        if constants[2] != 0.0 or constants[3] != 0.0:
            raise ValueError("MeQLab analysis currently requires vbs=0 and ref_vs=0")
        grouped.setdefault((*identity, *constants), []).append(row)
    sweeps = []
    for identity, points in sorted(grouped.items(), key=lambda item: str(item[0])):
        temperature, vds, vbs, ref_vs, last = identity[-5:]
        x_key = "vgs" if spec.kind == DatasetKind.CV else "frequency"
        points.sort(key=lambda row: _number(row, x_key))
        grid = [_number(row, x_key) * scales[x_key] for row in points]
        if len(set(grid)) != len(grid):
            raise ValueError(f"Duplicate {x_key} coordinates in MeQLab dataset {spec.id}")
        readable = re.sub(r"[^a-zA-Z0-9_]+", "_", data_source_prefix or spec.id).strip("_")[:30]
        readable = readable or spec.kind.value
        suffix = hashlib.sha256(json.dumps([spec.id, identity]).encode()).hexdigest()[:12]
        conditions = {"vds": vds, "vbs": vbs, "ref_vs": ref_vs}
        if spec.kind == DatasetKind.SPARAM:
            conditions["vgs"] = last
        sweeps.append(
            AnalysisSweep(
                data_source_name=f"{readable}_{suffix}",
                kind=spec.kind.value,
                points=points,
                columns=columns,
                page_names=["Cgs", "Cgd", "Cds"] if spec.kind == DatasetKind.CV else ["Spar"],
                temperature_k=temperature,
                frequency_hz=last if spec.kind == DatasetKind.CV else None,
                conditions=conditions,
                scales=scales,
            )
        )
    return sweeps


def render_analysis_pms(sweep: AnalysisSweep, *, w_um: float, l_um: float, nf: float = 1.0, field_plate_geometry=None) -> str:
    """Render SI observables on explicit measured grids, without clipping signed C-V.

    The device line mirrors the field order of the probes that produced real
    server-side values (w, t, l; no ``nf``): an ``nf=1`` entry silently yields
    all-zero C-V pages on NanoSpice.
    """
    if any(not math.isfinite(value) or value <= 0 for value in (w_um, l_um, nf)):
        raise ValueError("MeQLab geometry must be finite and positive")
    from gan_config.geometry import nf_assignment
    nf_text = nf_assignment(nf, separator=",")
    if field_plate_geometry:
        from gan_hemt_agent.extraction.fieldplates import geometry_values
        nf_text += ''.join(f',{n.lower()}={v:.15g}' for n, v in geometry_values(field_plate_geometry).items())
    if sweep.capacitance_via_rf:
        wire = replace(
            sweep,
            kind="sparam",
            columns=list(RF_COLUMNS),
            page_names=["Spar"],
            capacitance_via_rf=False,
        )
        wire.points = [{**row, **dict.fromkeys(RF_COLUMNS, 0.0)} for row in sweep.points]
        return render_analysis_pms(wire, w_um=w_um, l_um=l_um, nf=nf, field_plate_geometry=field_plate_geometry)
    device = (
        f"type=Mosfet,polarity=NMOS,w={w_um:.12g},"
        f"t={sweep.temperature_k - 273.15:.12g},l={l_um:.12g}{nf_text}"
    )
    lines = ["// Primarius Technologies Co., Ltd.", "// Sweep Data"]
    if sweep.kind == "cv":
        for column, page in zip(sweep.columns, sweep.page_names, strict=True):
            conditions = {key: value for key, value in sweep.conditions.items() if key != "vds"}
            conditions["freq"] = float(sweep.frequency_hz)
            condition_text = ",".join(f"{key}={value:.12g}" for key, value in conditions.items())
            lines.append(
                f"{{group={page},y=({column.capitalize()}),x=Vgs,p=Vds({sweep.conditions['vds']:.12g}),"
                f"condition=({condition_text}),device=({device})}}"
            )
            for x, row in zip(sweep.x_values, sweep.points, strict=True):
                lines.append(f"{x:.12g}\t{float(row[column]) * sweep.scales[column]:.12g}")
    elif sweep.kind == "sparam":
        conditions = ",".join(f"{key}={value:.12g}" for key, value in sweep.conditions.items())
        lines.append(
            f"{{group=Spar,port=({','.join(sweep.port_order)}),y=({','.join(RF_LABELS)}),"
            f"x=freq,p=NoP(0),condition=({conditions}),device=({device})}}"
        )
        for x, row in zip(sweep.x_values, sweep.points, strict=True):
            lines.append(
                "\t".join([f"{x:.12g}", *(f"{float(row[key]):.12g}" for key in sweep.columns)])
            )
    else:
        raise ValueError(f"Unsupported native analysis kind {sweep.kind}")
    return "\n".join(lines) + "\n"


@dataclass
class _ResultPage:
    group: str
    labels: list[str]
    rows: list[list[float]]
    conditions: list[str] = field(default_factory=list)
    port_count: int | None = None
    temperature_c: float | None = None


def _result_pages(payload: bytes | str) -> list[_ResultPage]:
    if isinstance(payload, bytes) and zipfile.is_zipfile(io.BytesIO(payload)):
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            texts = [
                archive.read(name).decode("utf-8-sig")
                for name in archive.namelist()
                if name.lower().endswith(".dat")
            ]
        if not texts:
            raise ValueError("MeQLab result ZIP has no PDA .dat files")
    else:
        texts = [payload.decode("utf-8-sig") if isinstance(payload, bytes) else payload]
    pages = []
    for text in texts:
        current: _ResultPage | None = None
        output_labels: list[str] = []
        input_labels: list[str] = []
        port_count: int | None = None
        temperature_c: float | None = None
        for raw in text.splitlines():
            line = raw.strip()
            if not line:
                continue
            if match := re.fullmatch(r"Output\{([^{}]+)\}", line):
                output_labels = [label.strip() for label in match.group(1).split(",")]
            elif match := re.fullmatch(r"Input\{([^{}]+)\}", line):
                input_labels = [label.strip() for label in match.group(1).split(",")]
            elif match := re.fullmatch(r"PortNumber\{([0-9]+)\}", line):
                port_count = int(match.group(1))
            elif line.startswith("Instance{"):
                match = re.search(r"(?:\{|,)T=([-+0-9.eE]+)(?:,|\})", line, re.IGNORECASE)
                if match:
                    temperature_c = float(match.group(1))
            elif match := re.fullmatch(r"\{([^{}]+)\}", line):
                current = _ResultPage(
                    match.group(1).casefold(),
                    [],
                    [],
                    port_count=port_count,
                    temperature_c=temperature_c,
                )
                pages.append(current)
            elif line.startswith("[") and line.endswith("]"):
                if current is None or current.labels:
                    raise ValueError("MeQLab result has misplaced or duplicate column headers")
                header_fields = re.split(r",(?![^()]*\))", line[1:-1])
                if header_fields[0].startswith("IN("):
                    if port_count != 2 or len(input_labels) != 1 or not output_labels:
                        raise ValueError("Native RF result lacks two-port Input/Output metadata")
                    current.labels = [*input_labels, *output_labels]
                    current.conditions = header_fields
                else:
                    current.labels = header_fields
            elif current is not None:
                if not current.labels:
                    raise ValueError("MeQLab result page is missing labelled columns")
                try:
                    row = [float(cell) for cell in line.split(",")]
                except ValueError as exc:
                    raise ValueError("Invalid MeQLab result numeric row") from exc
                if not all(math.isfinite(value) for value in row):
                    raise ValueError("Non-finite MeQLab simulated result")
                current.rows.append(row)
    if not pages:
        raise ValueError("MeQLab result has no labelled analysis pages")
    return pages


def _close_printed(actual: float, expected: float, *, frequency: bool = False) -> bool:
    # Native exports have about six significant digits. Keep the original
    # coordinate only after verifying that the printed coordinate is compatible.
    return math.isclose(actual, expected, rel_tol=5e-6, abs_tol=1e-4 if frequency else 1e-10)


def analysis_records(sweep: AnalysisSweep, payload: bytes | str) -> list[dict[str, Any]]:
    """Validate every result group, labelled column and grid before restoring IDs."""
    if sweep.capacitance_via_rf:
        import numpy as np

        wire = replace(
            sweep,
            kind="sparam",
            columns=list(RF_COLUMNS),
            page_names=["Spar"],
            capacitance_via_rf=False,
        )
        records = analysis_records(wire, payload)
        converted = []
        for source, row in zip(sweep.points, records, strict=True):
            s = np.array(
                [[complex(row[f"s{i}{j}_re"], row[f"s{i}{j}_im"]) for j in (1, 2)] for i in (1, 2)]
            )
            try:
                y = np.linalg.solve((np.eye(2) + s).T, (np.eye(2) - s).T).T / 50.0
            except np.linalg.LinAlgError as exc:
                raise ValueError("Singular MeQLab S-to-Y conversion") from exc
            omega = 2 * math.pi * float(sweep.frequency_hz)
            caps = {
                "cgd": -y[0, 1].imag / omega,
                "cgs": (y[0, 0] + y[0, 1]).imag / omega,
                "cds": (y[1, 1] + y[0, 1]).imag / omega,
            }
            if not all(math.isfinite(value) for value in caps.values()):
                raise ValueError("Non-finite MeQLab terminal capacitance")
            result = {
                key: value
                for key, value in source.items()
                if key not in {*CV_COLUMNS, "cgg"} and not re.fullmatch(r"c[gsdb][gsdb]i", key)
            }
            result.update({key: value / sweep.scales[key] for key, value in caps.items()})
            result.update(
                cgg=result["cgs"] + result["cgd"], capacitance_source="meqlab_native_two_port"
            )
            converted.append(result)
        return converted
    pages = _result_pages(payload)
    expected_groups = {name.casefold() for name in sweep.page_names}
    if len(pages) != len(expected_groups) or {page.group for page in pages} != expected_groups:
        raise ValueError("MeQLab result contains missing, duplicate or unexpected analysis pages")
    values: dict[str, list[float]] = {}
    for page in pages:
        if sweep.kind == "sparam" and page.port_count != 2:
            raise ValueError("MeQLab RF result is missing the two-port analysis marker")
        if page.temperature_c is not None and not math.isclose(
            page.temperature_c, sweep.temperature_k - 273.15, rel_tol=5e-6, abs_tol=1e-4
        ):
            raise ValueError("Wrong MeQLab result temperature")
        expected_labels = (
            [sweep.columns[[name.casefold() for name in sweep.page_names].index(page.group)]]
            if sweep.kind == "cv"
            else ["id"]
            if sweep.kind == "pulse"
            else list(RF_LABELS)
        )
        numeric_labels = [label for label in page.labels if "=" not in label or "(" in label]
        labels = [label.split("(", 1)[0].strip().casefold() for label in numeric_labels]
        expected_x = "vgs" if sweep.kind == "cv" else "time" if sweep.kind == "pulse" else "freq"
        if (
            len(labels) != len(expected_labels) + 1
            or labels[0] not in {expected_x, "vg" if sweep.kind == "cv" else "frequency"}
            or set(labels[1:]) != set(expected_labels)
        ):
            raise ValueError(f"Wrong MeQLab result columns for {page.group}: {labels}")
        if len(page.rows) != len(sweep.points):
            raise ValueError(f"Incomplete MeQLab result grid for {page.group}")
        for label in [*page.labels, *page.conditions]:
            for key, printed in re.findall(r"([a-zA-Z_]+)=([-+0-9.eE]+)", label):
                canonical = {"vg": "vgs", "vd": "vds", "vb": "vbs", "freq": "frequency"}.get(
                    key.casefold(), key.casefold()
                )
                expected = (
                    sweep.frequency_hz
                    if canonical == "frequency"
                    else sweep.conditions.get(canonical)
                )
                if expected is not None and not _close_printed(
                    float(printed), expected, frequency=canonical == "frequency"
                ):
                    raise ValueError(f"Wrong MeQLab result bias or condition {key}")
        for row_index, row in enumerate(page.rows):
            if len(row) != len(labels):
                raise ValueError(f"Wrong MeQLab result numeric column count for {page.group}")
            if not _close_printed(
                row[0], sweep.x_values[row_index], frequency=sweep.kind == "sparam"
            ):
                raise ValueError(
                    f"Wrong MeQLab result coordinate at row {row_index} for {page.group}"
                )
        for label in expected_labels:
            column_index = labels.index(label)
            canonical = (
                label if sweep.kind in {"cv", "pulse"} else RF_COLUMNS[RF_LABELS.index(label)]
            )
            values[canonical] = [
                row[column_index] / sweep.scales.get(canonical, 1.0) for row in page.rows
            ]
    result = []
    for index, point in enumerate(sweep.points):
        row = {
            key: value
            for key, value in point.items()
            if key not in {*CV_COLUMNS, "cgg", *RF_COLUMNS}
            and not re.fullmatch(r"c[gsdb][gsdb]i", key)
        }
        row.update({column: column_values[index] for column, column_values in values.items()})
        if sweep.kind == "cv":
            row["cgg"] = row["cgs"] + row["cgd"]
            row["capacitance_source"] = "meqlab_native"
        result.append(row)
    return result


def cv_frequency_sources(sweeps: list[AnalysisSweep]) -> list[AnalysisSweep]:
    """Use real two-port AC at each requested bias/frequency; native C-V is fixed at 10 kHz."""
    result = []
    for sweep in sweeps:
        for index, point in enumerate(sweep.points):
            result.append(
                replace(
                    sweep,
                    data_source_name=f"{sweep.name}_b{index}",
                    points=[point],
                    conditions={
                        **sweep.conditions,
                        "vgs": float(point["vgs"]) * sweep.scales["vgs"],
                    },
                    capacitance_via_rf=True,
                )
            )
    return result
