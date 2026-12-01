"""Shared simulator switches and checks for synthetic-data provenance."""

from __future__ import annotations

import hashlib
from typing import Any

from gan_hemt_agent.models import DatasetBundleManifest, DatasetKind


def controller_switches(profile: str = "static") -> dict[str, int]:
    if profile not in {"static", "rf", "pulse_iv", "dynamic_ron"}:
        raise ValueError(f"Unsupported ASM-HEMT controller profile: {profile}")
    return {
        "trapmod": {"pulse_iv": 2, "dynamic_ron": 3}.get(profile, 0),
        "shmod": 1,
        "rgatemod": 1,
        "rdsmod": 1,
    }


def generation_profiles() -> dict[str, dict[str, Any]]:
    return {
        kind.value: {
            "profile": "pulse_iv"
            if kind == DatasetKind.PULSE
            else "rf"
            if kind == DatasetKind.SPARAM
            else "static",
            "switches": controller_switches("pulse_iv" if kind == DatasetKind.PULSE else "static"),
        }
        for kind in DatasetKind
    }


def validate_synthetic_controllers(bundle: DatasetBundleManifest) -> None:
    """Reject unrecorded or incompatible generated switches before extraction.

    Real measurement bundles have no synthetic controller requirement. Historical
    generated data must be regenerated or supplied with a verified generation
    receipt; guessing a missing RDSMOD silently changes the experiment.
    """
    if bundle.metadata.get("generator_backend") != "ngspice":
        return
    supplied = bundle.metadata.get("controller_profiles", {})
    expected = generation_profiles()
    for dataset in bundle.datasets:
        if supplied.get(dataset.kind.value) != expected[dataset.kind.value]:
            raise ValueError(
                f"Synthetic {dataset.kind.value} controller provenance is missing or incompatible; "
                "regenerate with gan-agent generate-synthetic --backend ngspice. "
                "The parameter card alone does not record RDSMOD/SHMOD/TRAPMOD/RGATEMOD."
            )
        expected_hash = dataset.metadata.get("data_sha256")
        if (
            expected_hash
            and hashlib.sha256(dataset.path.read_bytes()).hexdigest().upper()
            != expected_hash.upper()
        ):
            raise ValueError(
                f"Synthetic data hash mismatch: {dataset.id}; regenerate the complete bundle"
            )
