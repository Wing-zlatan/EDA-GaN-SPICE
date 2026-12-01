"""Task inputs shared by data ingestion, evaluation and native acceptance.

Values in source headers remain evidence. The task records effective adapter
protocols separately, including the existing V1.1 defaults where sources omit them.
"""
from __future__ import annotations

import copy
import math
from typing import Any

CASE1_SCORING_PROFILE = "case1_linear_idvg_log_floor_1e-12_v1"
CASE2_SCORING_PROFILE = "source_headers_rms_maxy_v1"
CASE2_LOG_SCORING_PROFILE = "source_headers_idvg_log_floor_1e-12_v1"
CV_DEFINITION = "meqlab_pei_mosfet_terminal_cv_v1"
_LEGACY_GEOMETRY = {"TBAR": 2.5e-8, "EPSILON": 10.66e-11, "LSG": 1.5e-6, "LDG": 6e-6}
# These model switches are an explicit compatibility protocol, not Case1 geometry.
_COMPATIBILITY_SWITCHES = {
    "GATEMOD": 1, "RDSMOD": 1, "RGATEMOD": 1,
    "FP1MOD": 0, "FP2MOD": 0, "FP3MOD": 0, "FP4MOD": 0,
}


def _case(manifest: dict[str, Any], case: str | None = None) -> str:
    selected = case or manifest.get("task", {}).get("case")
    if selected is None:
        selected = "case2" if str(manifest.get("dataset", "")).lower().startswith("case2") else "case1"
    selected = str(selected).lower()
    if selected not in ("case1", "case2"):
        raise ValueError(f"Unsupported task case: {selected}")
    return selected


def scoring_profile(manifest: dict[str, Any]) -> str:
    case = _case(manifest)
    expected = CASE2_SCORING_PROFILE if case == "case2" else CASE1_SCORING_PROFILE
    profile = manifest.get("task", {}).get("scoring_profile", expected)
    allowed = (CASE2_SCORING_PROFILE, CASE2_LOG_SCORING_PROFILE) if case == "case2" else (expected,)
    if profile not in allowed:
        raise ValueError(f"{case} requires scoring profile in {allowed!r}, got {profile!r}")
    return profile


def candidate_policy(manifest: dict[str, Any]) -> str:
    policy = manifest.get("task", {}).get("candidate_policy", "formal")
    if policy not in {"formal", "joint"}:
        raise ValueError("candidate_policy must be formal or joint")
    return policy


def resolve_task(manifest: dict[str, Any], case: str | None = None) -> dict[str, Any]:
    """Deep-copy a manifest and make its task contract explicit.

    Old manifests without a declared case retain Case1 defaults. Explicit Case2
    manifests must supply their fixed geometry; they never inherit Case1 values.
    """
    result = copy.deepcopy(manifest)
    task = result.setdefault("task", {})
    declared = task.get("case")
    selected = _case(result, case)
    if case is not None and declared is not None and str(declared).lower() != selected:
        raise ValueError(f"Requested case {selected!r} conflicts with task case {declared!r}")
    task["case"] = selected
    constraints = result.setdefault("constraints", {})

    fixed = dict(_COMPATIBILITY_SWITCHES)
    if selected == "case1":
        fixed.update(_LEGACY_GEOMETRY)
    source_fixed = {str(name).upper(): value for name, value in
                    constraints.get("fixed_model_parameters_raw", {}).items()}
    task_fixed = {str(name).upper(): value for name, value in task.get("fixed_parameters", {}).items()}
    for name in source_fixed.keys() & task_fixed.keys():
        if float(source_fixed[name]) != float(task_fixed[name]):
            raise ValueError(f"Task fixed parameter {name} conflicts with source constraint")
    fixed.update(source_fixed)
    fixed.update(task_fixed)
    for name in _LEGACY_GEOMETRY:
        if name not in fixed:
            raise ValueError(f"{selected} is missing fixed parameter {name}")
        value = float(fixed[name])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"Fixed parameter {name} must be positive and finite")
        fixed[name] = value
    task["fixed_parameters"] = fixed
    task.setdefault("switch_compatibility_profile", "asmhemt_v1_1_gate_access_no_field_plate")
    task["scoring_profile"] = scoring_profile(result)
    task["candidate_policy"] = candidate_policy(result)
    default_mean_target = .0003 if task["scoring_profile"] == CASE2_LOG_SCORING_PROFILE else .002
    task.setdefault("acceptance_targets", {"mean_rms_maxy": default_mean_target}
                    if selected == "case2" else {})
    task.setdefault("acceptance_comparison", "lt" if selected == "case2" else "le")
    if task["acceptance_comparison"] not in ("lt", "le"):
        raise ValueError("acceptance_comparison must be 'lt' or 'le'")
    for name, target in task["acceptance_targets"].items():
        if not math.isfinite(float(target)) or float(target) < 0:
            raise ValueError(f"Acceptance target {name} must be finite and nonnegative")

    views = result.get("views", [])
    existing_flags = next((view.get("simulation", {}).get("model_flags")
                           for view in views if not view.get("auxiliary")
                           and view.get("simulation", {}).get("model_flags")), None)
    constraints.setdefault("cw_flags", existing_flags or {"TRAPMOD": 2, "SHMOD": 1})
    if any(view.get("auxiliary") for view in views):
        constraints.setdefault("auxiliary_flags", {"TRAPMOD": 0, "SHMOD": 0})

    protocol = task.setdefault("protocol", {})
    protocol.setdefault("cv_definition", CV_DEFINITION)
    if protocol["cv_definition"] != CV_DEFINITION:
        raise ValueError(f"Unsupported CV definition: {protocol['cv_definition']!r}")
    protocol.setdefault("cv_frequency_source",
                        "task_input" if "cv_frequency_Hz" in protocol else "adapter_compatibility_default")
    protocol.setdefault("cv_frequency_Hz", 1e4)
    protocol.setdefault("rf_reference_impedance_source",
                        "task_input" if "rf_reference_impedance_ohm" in protocol
                        else "adapter_compatibility_default")
    protocol.setdefault("rf_reference_impedance_ohm", 50.)
    protocol.setdefault("rf_port_order_source",
                        "task_input" if "rf_port_order" in protocol else "adapter_compatibility_default")
    protocol.setdefault("rf_port_order", ["g", "d"])
    for name in ("cv_frequency_Hz", "rf_reference_impedance_ohm"):
        value = float(protocol[name])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"Protocol {name} must be positive and finite")
        protocol[name] = value
    if protocol["rf_port_order"] not in (["g", "d"], ["d", "g"]):
        raise ValueError("rf_port_order must be ['g', 'd'] or ['d', 'g']")

    def effective_protocol(settings, key, source_key, global_key, global_source, source_value=None):
        explicit_global = protocol[global_source] == "task_input"
        if key in settings:
            value = settings[key]
            if explicit_global and value != protocol[global_key]:
                raise ValueError(f"View protocol {key} conflicts with explicit task protocol {global_key}")
            settings.setdefault(source_key, "view_input")
        elif explicit_global:
            value = protocol[global_key]
            settings[source_key] = "task_input"
        elif source_value is not None:
            value = source_value
            settings[source_key] = "source_view"
        else:
            value = protocol[global_key]
            settings[source_key] = protocol[global_source]
        settings[key] = copy.deepcopy(value)
        return value

    for view in views:
        simulation = view.setdefault("simulation", {})
        flags = (constraints.get("auxiliary_flags", {"TRAPMOD": 0, "SHMOD": 0})
                 if view.get("auxiliary") else constraints["cw_flags"])
        simulation.setdefault("model_flags", copy.deepcopy(flags))
        family = view.get("family", "")
        if family.startswith("cv_"):
            cv = simulation.setdefault("cv", {})
            frequency = effective_protocol(cv, "task_frequency_Hz", "task_frequency_source",
                                           "cv_frequency_Hz", "cv_frequency_source", cv.get("frequency_Hz"))
            if not math.isfinite(float(frequency)) or float(frequency) <= 0:
                raise ValueError(f"View {view['id']} CV frequency must be positive and finite")
            cv["task_frequency_Hz"] = float(frequency)
            if cv.get("task_definition", CV_DEFINITION) != CV_DEFINITION:
                raise ValueError(f"Unsupported CV definition for view {view['id']}")
            cv["task_definition"] = protocol["cv_definition"]
        elif family == "sparameters":
            rf = simulation.setdefault("sparameters", {})
            impedance = effective_protocol(rf, "task_reference_impedance_ohm", "task_reference_impedance_source",
                                           "rf_reference_impedance_ohm", "rf_reference_impedance_source",
                                           rf.get("reference_impedance_ohm"))
            if not math.isfinite(float(impedance)) or float(impedance) <= 0:
                raise ValueError(f"View {view['id']} RF impedance must be positive and finite")
            rf["task_reference_impedance_ohm"] = float(impedance)
            ports = effective_protocol(rf, "task_port_order", "task_port_order_source",
                                       "rf_port_order", "rf_port_order_source")
            if ports not in (["g", "d"], ["d", "g"]):
                raise ValueError(f"Invalid RF port order for view {view['id']}")
    return result


def fixed_parameters(manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return effective fixed model parameters using catalog-style uppercase names."""
    if manifest is None:
        return {**_LEGACY_GEOMETRY, **_COMPATIBILITY_SWITCHES}
    return dict(resolve_task(manifest)["task"]["fixed_parameters"])
