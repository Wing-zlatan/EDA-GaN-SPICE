"""Explicit model identity and card layout for pure ASM101 and shared series L."""
from __future__ import annotations

import copy
import math


SERIES_MODEL = "asm101_series_l"
INDUCTANCE_NAMES = ("Lg", "Ld", "Ls")


def model_contract(manifest: dict | None = None) -> dict:
    """Resolve model identity from the task, never from a card's numeric values."""
    supplied = (manifest or {}).get("task", {}).get("model", {})
    if not isinstance(supplied, dict):
        raise ValueError("task.model must be an object")
    kind = supplied.get("kind", "asm101")
    if kind not in {"asm101", SERIES_MODEL}:
        raise ValueError(f"Unsupported task model: {kind}")
    bulk = supplied.get("bulk_connection", "external")
    if bulk != "external":
        raise ValueError("Supported models retain the external bulk terminal")
    if kind == SERIES_MODEL:
        active = supplied.get("active_inductances", list(INDUCTANCE_NAMES))
        if (not isinstance(active, list) or not active or len(active) != len(set(active))
                or not set(active) <= set(INDUCTANCE_NAMES)):
            raise ValueError("active_inductances must be a nonempty subset of Lg, Ld, Ls")
        result = {"kind": kind, "bulk_connection": bulk}
        if set(active) != set(INDUCTANCE_NAMES):
            result["active_inductances"] = [name for name in INDUCTANCE_NAMES if name in active]
        return result
    return {"kind": kind}


def manifest_with_model(manifest: dict, model: dict) -> dict:
    """Bind a candidate's circuit without changing the immutable task inputs."""
    result = {**manifest, "task": {**manifest.get("task", {}), "model": copy.deepcopy(model)}}
    result["task"]["model"] = model_contract(result)
    return result


def active_inductances(model: dict) -> tuple[str, ...]:
    if model["kind"] != SERIES_MODEL:
        return ()
    return tuple(model.get("active_inductances", INDUCTANCE_NAMES))


def model_parameter_definitions(manifest: dict | None = None) -> dict:
    """Return only task-enabled circuit rows; the original ASM catalog is unchanged."""
    model = model_contract(manifest)
    if model["kind"] != SERIES_MODEL:
        return {}
    terminals = {"Lg": "gate", "Ld": "drain", "Ls": "source"}
    return {name: {
        "name": name, "default": 1e-12,
        "lower": 0., "upper": None, "lower_closed": False, "upper_closed": False,
        "search_lower": None, "search_upper": None,
        "search_source": "Agent supplies the current search window; no historical optimum is a default",
        "unit": "H", "description": f"Shared external {terminal} series inductance",
        "category": "External circuit", "kind": "continuous", "scope": "circuit",
        "dependency": {}, "iv_applicable": True,
        "source": "Explicit task model asm101_series_l",
        "influence": "RF phase and impedance; same physical circuit used for DC and CV",
        "coupling": "Joint response with ASM charge, access-region and resistance parameters",
        "activation": "Only when task.model.kind is asm101_series_l",
    } for name, terminal in terminals.items() if name in active_inductances(model)}


def split_parameters(flat: dict[str, float], model: dict | None = None) -> tuple[dict[str, float], dict[str, float]]:
    """Split a complete extended card; circuit values are strictly positive henries."""
    names = active_inductances(model) if model is not None else INDUCTANCE_NAMES
    missing = set(names) - flat.keys()
    unexpected = (set(INDUCTANCE_NAMES) & flat.keys()) - set(names)
    if unexpected:
        raise ValueError(f"Card contains inactive circuit parameters: {sorted(unexpected)}")
    if missing:
        raise ValueError(f"Extended card is missing circuit parameters: {sorted(missing)}")
    values = {name: float(value) for name, value in flat.items()}
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError("All model and circuit parameters must be finite")
    inductances = {name: values[name] for name in names}
    if any(value <= 0 for value in inductances.values()):
        raise ValueError("Lg, Ld and Ls must be strictly positive, in henry")
    return {name: value for name, value in values.items() if name not in inductances}, inductances


def serialize_card(flat: dict[str, float], manifest: dict) -> dict:
    """Keep the optimizer's flat card and the physical model identity together."""
    model = model_contract(manifest)
    if model["kind"] == SERIES_MODEL:
        core, inductances = split_parameters(flat, model)
        return {"parameters": {**core, **inductances}, "model": model,
                "core_parameters": core, "inductances_H": inductances}
    unexpected = set(INDUCTANCE_NAMES) & flat.keys()
    if unexpected:
        raise ValueError("Circuit parameters require task.model.kind=asm101_series_l")
    values = {name: float(value) for name, value in flat.items()}
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError("All model parameters must be finite")
    return {"parameters": values, "model": model}
