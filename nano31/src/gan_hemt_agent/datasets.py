from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd
import numpy as np

from gan_hemt_agent.conditions import resolve_geometry
from gan_hemt_agent.models import DatasetBundleManifest, DatasetKind, DatasetSpec


def snapshot_dc_bundle(device_dir: Path, run_dir: Path) -> Path:
    """Snapshot only the two DC domains, preserving IDs, geometry and units."""
    destination = run_dir / "dc_input"
    if (destination / "manifest.json").exists():
        load_bundle_manifest(destination)
        return destination
    bundle = load_bundle_manifest(device_dir)
    selected = []
    destination.mkdir(parents=True, exist_ok=True)
    for index, spec in enumerate(bundle.datasets):
        if spec.kind not in {DatasetKind.DC_TRANSFER, DatasetKind.DC_OUTPUT}:
            continue
        target = destination / f"{index}_{spec.path.name}"
        shutil.copy2(spec.path, target)
        selected.append(spec.model_copy(update={"path": Path(target.name)}))
        selected[-1].metadata = spec.metadata | {
            "source_path": str(spec.path),
            "source_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        }
    if not selected:
        raise ValueError("iccap_dc requires DC transfer or output data")
    scoped = bundle.model_copy(update={"datasets": selected})
    (destination / "manifest.json").write_text(scoped.model_dump_json(indent=2), encoding="utf-8")
    from gan_hemt_agent.screened_generation import seal_derived_target
    seal_derived_target(device_dir, destination)
    return destination


def load_bundle_manifest(device_dir: Path) -> DatasetBundleManifest:
    """Load the v2 bundle format while accepting the original single-DC manifest."""

    from gan_hemt_agent.screened_generation import verify_target_freeze
    verify_target_freeze(device_dir)
    path = device_dir / "manifest.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    if "datasets" not in raw:
        raw = {
            "schema_version": 2,
            "device_id": raw["device_id"],
            "datasets": [
                {
                    "id": "dc_transfer",
                    "kind": raw["kind"],
                    "path": raw["path"],
                    "columns": raw.get("columns", {}),
                    "units": raw.get("units", {}),
                    "metadata": raw.get("metadata", {}),
                }
            ],
            "metadata": {"migrated_from_schema": 1},
        }
    bundle = DatasetBundleManifest.model_validate(raw)
    for dataset in bundle.datasets:
        if bundle.geometry:
            dataset.geometry = bundle.geometry | dataset.geometry
        if dataset.geometry:
            dataset.geometry = {key: value for key, value in
                                resolve_geometry(dataset.geometry).items() if key != "geometry_id"}
        dataset.path = _resolved(device_dir, dataset.path)
        if dataset.format == "pulse_pms" and not dataset.geometry:
            from gan_hemt_agent.pulse_pms import read_pulse_pms
            blocks = read_pulse_pms(dataset.path)["blocks"]
            selected = dataset.metadata.get("source_block")
            if selected is not None:
                if not isinstance(selected, int) or not 1 <= selected <= len(blocks):
                    raise ValueError("Invalid Pulse PMS source_block")
                blocks = [blocks[selected - 1]]
            geometries = {tuple(sorted(b["geometry"].items())) for b in blocks}
            if len(geometries) != 1:
                raise ValueError("Split Pulse PMS geometries into datasets using source_block")
            dataset.geometry = {k: v for k, v in resolve_geometry(dict(next(iter(geometries)))).items() if k != "geometry_id"}
        if dataset.fixture_path:
            dataset.fixture_path = _resolved(device_dir, dataset.fixture_path)
    return bundle


def _resolved(root: Path, path: Path) -> Path:
    return path if path.is_absolute() else (root / path).resolve()


def load_dataset_records(spec: DatasetSpec) -> list[dict[str, Any]]:
    if spec.format == "touchstone":
        return _load_touchstone(spec)
    if spec.format == "pulse_pms":
        if spec.kind != DatasetKind.PULSE:
            raise ValueError("pulse_pms is only valid for Pulse datasets")
        from gan_hemt_agent.pulse_pms import pms_records
        expected = {"time": "s", "id": "A", "vgs": "V", "vds": "V", "temperature": "K"}
        if any(spec.units.get(key, value) != value for key, value in expected.items()):
            raise ValueError("Pulse PMS uses seconds, amperes, volts and canonical kelvin")
        records = pms_records(spec.path, spec.protocol or None)
        if "source_block" in spec.metadata:
            records = [r for r in records if r["source_block"] == spec.metadata["source_block"]]
            if not records:
                raise ValueError("Pulse PMS source_block has no samples")
        frame = pd.DataFrame(records)
    else:
        frame = pd.read_csv(spec.path)
    inverse = {source: canonical for canonical, source in spec.columns.items()}
    frame = frame.rename(columns=inverse)
    for key, value in spec.conditions.items():
        if key not in frame:
            frame[key] = value
    if spec.geometry:
        geometry = resolve_geometry(spec.geometry | ({'geometry_id': spec.geometry_id} if spec.geometry_id else {}))
        for key, value in geometry.items():
            if key in frame:
                # CSV parsing can move a fractional micrometre value by one
                # ULP. Preserve the declared geometry after a tight numeric
                # check; NF and the identity string must still match exactly.
                same = (np.isclose(pd.to_numeric(frame[key], errors="coerce"), value,
                                   rtol=1e-12, atol=1e-12).all()
                        if key in {"w_um", "l_um", *(f'{p}{i}' for p in ('LFP', 'DFP') for i in range(1, 5))}
                        else (frame[key] == value).all())
                if not bool(same):
                    raise ValueError(f"Dataset {spec.id} geometry conflicts with CSV field {key}")
            frame[key] = value
    # Preserve an existing per-bias/per-protocol identifier.  RF CSV files can
    # contain several bias sweeps under one manifest entry; overwriting this
    # column collapses all sweeps and invalidates grouped holdout validation.
    if "dataset_id" not in frame:
        frame["dataset_id"] = spec.id
    frame["manifest_dataset_id"] = spec.id
    frame["kind"] = spec.kind.value
    return frame.to_dict(orient="records")


def load_bundle_records(
    device_dir: Path,
) -> tuple[DatasetBundleManifest, dict[DatasetKind, list[dict[str, Any]]]]:
    bundle = load_bundle_manifest(device_dir)
    records: dict[DatasetKind, list[dict[str, Any]]] = {}
    for spec in bundle.datasets:
        records.setdefault(spec.kind, []).extend(load_dataset_records(spec))
    return bundle, records


def _load_touchstone(spec: DatasetSpec) -> list[dict[str, Any]]:
    import skrf as rf

    measured = rf.Network(str(spec.path))
    if spec.reference_plane == "fixture":
        if spec.fixture_path is None:
            raise ValueError(f"RF dataset {spec.id} is fixture-referenced but has no fixture_path")
        fixture = rf.Network(str(spec.fixture_path))
        if fixture.frequency != measured.frequency:
            fixture = fixture.interpolate(measured.frequency)
        measured = fixture.inv**measured
    geometry = (resolve_geometry(spec.geometry | ({'geometry_id': spec.geometry_id} if spec.geometry_id else {}))
                if spec.geometry else {})
    records: list[dict[str, Any]] = []
    for index, frequency in enumerate(measured.f):
        row: dict[str, Any] = {
            "dataset_id": spec.id,
            "kind": spec.kind.value,
            "frequency": float(frequency),
            **spec.conditions,
            **geometry,
        }
        for i in range(2):
            for j in range(2):
                value = measured.s[index, i, j]
                row[f"s{i + 1}{j + 1}_re"] = float(value.real)
                row[f"s{i + 1}{j + 1}_im"] = float(value.imag)
        records.append(row)
    return records


def split_by_group(
    records: list[dict[str, Any]], validation_fraction: float = 0.2
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Hold out complete sweeps/protocols/bias sets, never individual points."""

    if not records:
        return [], []
    group_ids = sorted({_group_id(row) for row in records})
    if len(group_ids) == 1:
        return records, []
    stride = max(round(1 / validation_fraction), 2)
    validation_ids = set(group_ids[stride - 1 :: stride])
    if not validation_ids:
        validation_ids = {group_ids[-1]}
    train = [row for row in records if _group_id(row) not in validation_ids]
    validation = [row for row in records if _group_id(row) in validation_ids]
    return train, validation


def _group_id(row: dict[str, Any]) -> str:
    for key in ("sweep_id", "pulse_id", "dataset_id"):
        if row.get(key) not in (None, ""):
            return str(row[key])
    return "|".join(str(row.get(key, "")) for key in ("kind", "temperature", "vgs", "vds"))
