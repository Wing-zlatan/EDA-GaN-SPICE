"""The shared, source-verified ASM-HEMT 101.0.0 baseline."""

from __future__ import annotations

import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

from gan_config import model_parameter_rows

MODEL_VERSION = "101.0.0"
MODEL_BUNDLE = Path(__file__).resolve().parents[2] / "models" / "asmhemt_101_0"


def validate_source(source: Path) -> None:
    provenance = json.loads((MODEL_BUNDLE / "provenance.json").read_text(encoding="utf-8"))
    for filename in ("asmhemt.va", "discipline.h", "constants.h"):
        path = source if filename.endswith(".va") else source.parent / filename
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != provenance["files"][filename]["sha256"]:
            raise ValueError(
                f"Source dependency {filename} does not match the official 101.0 bundle"
            )


@lru_cache(maxsize=4)
def parameter_catalogue(bundle: Path = MODEL_BUNDLE) -> dict[str, dict[str, Any]]:
    if bundle == MODEL_BUNDLE:
        return {row["name"]: {
            "default": row["default"], "expression": row["declaration_expression"],
            "kind": row["scope"], "integer": row["kind"] != "continuous",
            "unit": row["unit"], "description": row["description"],
            "source_line": row["source_line"],
        } for row in model_parameter_rows()}
    data = json.loads((bundle / "parameters.json").read_text(encoding="utf-8"))
    if data["model_version"] != MODEL_VERSION or data["parameter_count"] != 199:
        raise ValueError("ASM-HEMT parameter catalogue must be version 101.0.0 (199 declarations)")
    return data["parameters"]


def validate_card_version(card: Any) -> None:
    from gan_hemt_agent.provided_parameters import validate_card
    validate_card(card)
    from gan_hemt_agent.extraction.fieldplates import validate_card as validate_fieldplates
    validate_fieldplates(card)
    if card.model_version != MODEL_VERSION:
        raise ValueError(
            f"ASM-HEMT card/version mismatch: expected {MODEL_VERSION}, got {card.model_version}; "
            "historical cards must be re-extracted using the 101.0 baseline"
        )
    catalogue = parameter_catalogue()
    for name, spec in card.parameters.items():
        if name.upper() not in catalogue:
            raise ValueError(f"Parameter {name} is not declared by ASM-HEMT {MODEL_VERSION}")
        if not math.isfinite(spec.value):
            raise ValueError(f"Parameter {name} must be finite")
