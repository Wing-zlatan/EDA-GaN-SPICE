"""Shared ASM-HEMT task definitions, with no simulator or Agent dependencies.

Both distributions package this directory. JSON files are the editable defaults;
backend adapters retain their existing algorithms and reject unsupported protocols.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

MODEL_VERSION = "101.0.0"
PROFILES = ("wing_compact_v2", "nano_native_v1")
_CATALOG_ASSETS = ("model_parameters", "nano_parameters")
_PROFILE_FIELDS = {"schema_version", "profile_id", "model_version", "provenance", "measurement",
                   "parameters", "evaluation", "numerics", "schedule"}


def _constant(value: str):
    raise ValueError(f"Non-finite JSON value: {value}")


def _read(text: str) -> dict:
    value = json.loads(text, parse_constant=_constant)
    if not isinstance(value, dict):
        raise ValueError("Shared GaN configuration must be a JSON object")
    return value


@lru_cache(maxsize=None)
def _asset_bytes(name: str) -> bytes:
    return files(__package__).joinpath("data", name + ".json").read_bytes()


@lru_cache(maxsize=None)
def _asset(name: str) -> dict:
    return _read(_asset_bytes(name).decode("utf-8-sig"))


def _asset_versions() -> dict[str, str]:
    # Hash the actual catalog bytes used by _asset, including formatting. A frozen
    # profile must not silently acquire new ranges when an installed catalog changes.
    return {name + ".json": hashlib.sha256(_asset_bytes(name)).hexdigest()
            for name in _CATALOG_ASSETS}


def model_parameter_rows() -> list[dict]:
    """Official model declarations, distinct from task-specific search bounds."""
    return copy.deepcopy(_asset("model_parameters")["parameters"])


def nano_parameter_catalog(section: str) -> dict:
    """Ordered Nano engineering bounds; order also fixes perturbation/seed behavior."""
    if section not in {"base", "dc", "global", "fixed67"}:
        raise ValueError(f"Unknown Nano parameter section: {section}")
    return copy.deepcopy(_asset("nano_parameters")[section])


def _merge(base: dict, overlay: dict) -> dict:
    result = copy.deepcopy(base)
    for name, value in overlay.items():
        result[name] = (_merge(result[name], value)
                        if isinstance(value, dict) and isinstance(result.get(name), dict)
                        else copy.deepcopy(value))
    return result


def _keys(value: dict, allowed: set[str], label: str) -> None:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    unknown = set(value) - allowed
    if unknown:
        raise ValueError(f"Unknown {label} fields: {', '.join(sorted(unknown))}")


def _number(value, label: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be finite")
    if positive and value <= 0:
        raise ValueError(f"{label} must be positive")
    return float(value)


def grid_values(raw) -> list[float]:
    """Expand an explicit, linear or logarithmic grid without NumPy.

    Endpoint values are kept exact. Count is a number of samples, not intervals.
    Lists remain ordered and cannot silently be sorted or de-duplicated.
    """
    if isinstance(raw, list):
        result = [_number(value, "grid value") for value in raw]
    elif isinstance(raw, dict):
        _keys(raw, {"start", "stop", "count", "spacing"}, "grid")
        start, stop = (_number(raw.get(key), f"grid.{key}") for key in ("start", "stop"))
        count = raw.get("count")
        if isinstance(count, bool) or not isinstance(count, int) or count < 2 or count > 1_000_000:
            raise ValueError("grid.count must be an integer in [2, 1000000]")
        spacing = raw.get("spacing", "linear")
        if spacing == "linear":
            step = (stop - start) / (count - 1)
            result = [start + index * step for index in range(count)]
        elif spacing == "log" and start > 0 and stop > 0:
            first, last = math.log10(start), math.log10(stop)
            step = (last - first) / (count - 1)
            result = [10 ** (first + index * step) for index in range(count)]
        else:
            raise ValueError("grid.spacing must be linear, or log with positive endpoints")
        result[0], result[-1] = start, stop
    else:
        raise ValueError("A grid must be an array or {start, stop, count, spacing}")
    if not result or any(a >= b for a, b in zip(result, result[1:])):
        raise ValueError("Grid must be nonempty and strictly increasing")
    if not all(math.isfinite(value) for value in result):
        raise ValueError("Grid expansion produced a non-finite number")
    return result


def _list(values, label: str, *, positive: bool = False) -> None:
    if not isinstance(values, list) or not values:
        raise ValueError(f"{label} must be a nonempty list")
    for value in values:
        _number(value, label, positive=positive)
    if len(set(values)) != len(values):
        raise ValueError(f"{label} contains duplicates")


def _names(values, label: str, allowed: set[str], *, nonempty: bool = False) -> None:
    if (not isinstance(values, list) or (nonempty and not values)
            or any(not isinstance(value, str) or not value for value in values)):
        raise ValueError(f"{label} must contain parameter or component names")
    if len(set(values)) != len(values):
        raise ValueError(f"{label} contains duplicates")
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"Unknown {label}: {', '.join(sorted(unknown))}")


def _interval(value, label: str) -> tuple[float, float]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{label} must be an explicit [start, stop] pair")
    start, stop = (_number(item, label) for item in value)
    if start >= stop:
        raise ValueError(f"{label} endpoints must increase")
    return start, stop


def _wing_pulse(pulse: dict) -> None:
    """The existing Curve/pulse_backend timing contract, without importing Wing."""
    required = {"prebias_vgs_v", "pulse_delay_s", "rise_time_s", "fall_time_s",
                "pulse_width_s", "period_s", "initial_state", "electrical_settled_at_s",
                "evaluation_on_interval_s", "sample_step_s", "stop_s", "windows_s"}
    template = pulse["template"]
    _keys(template, required, "pulse.template")
    if set(template) != required:
        raise ValueError("Wing Pulse requires the complete timing template")
    if "time_s" in pulse:
        raise ValueError("Wing Pulse uses its timing template, not a separate time_s grid")
    _names(pulse["components"], "Wing Pulse components",
           {"full", "early", "thermal", "late", "delta_thermal", "delta_late"}, nonempty=True)
    if "full" not in pulse["components"]:
        raise ValueError("Wing Pulse requires full for complete-waveform normalization")
    _number(template["prebias_vgs_v"], "pulse.prebias_vgs_v")
    for key in ("rise_time_s", "fall_time_s", "pulse_width_s", "period_s",
                "sample_step_s", "stop_s"):
        _number(template[key], f"pulse.{key}", positive=True)
    delay = _number(template["pulse_delay_s"], "pulse.pulse_delay_s")
    settled = _number(template["electrical_settled_at_s"], "pulse.electrical_settled_at_s")
    if template["initial_state"] != "DC operating point at prebias":
        raise ValueError("Wing Pulse requires the DC operating point at prebias initial_state")
    rise, width, fall, period = (template[key] for key in
                               ("rise_time_s", "pulse_width_s", "fall_time_s", "period_s"))
    if delay < 0 or rise + width + fall > period:
        raise ValueError("Pulse delay, edges, width and period are inconsistent")
    step, stop = template["sample_step_s"], template["stop_s"]
    if step >= stop or not math.isfinite(stop / step):
        raise ValueError("Pulse sample_step_s must be smaller than its finite stop_s grid")
    count = round(stop / step)
    if not math.isclose(count * step, stop, rel_tol=1e-10, abs_tol=1e-15):
        raise ValueError("Pulse stop_s must lie on the declared sample grid")
    on_start, on_end = delay + rise, delay + rise + width
    on = _interval(template["evaluation_on_interval_s"], "pulse.evaluation_on_interval_s")
    if any(not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-15)
           for actual, expected in zip(on, (on_start, on_end))):
        raise ValueError("Pulse evaluation interval disagrees with the source waveform")
    if not on_start <= settled < on_end < stop:
        raise ValueError("Pulse recording must include stable on-time and subsequent turn-off")

    def window(value, label: str) -> tuple[int, int]:
        first_time, last_time = _interval(value, label)
        if not settled <= first_time < last_time <= on_end:
            raise ValueError(f"{label} must be within stable on-time")
        first, last = round(first_time / step), round(last_time / step)
        if (not 0 <= first < last <= count or any(
                not math.isclose(index * step, time, rel_tol=1e-10, abs_tol=1e-15)
                for index, time in ((first, first_time), (last, last_time)))):
            raise ValueError(f"{label} must contain at least two declared grid points")
        return first, last

    windows = template["windows_s"]
    _keys(windows, {"early", "thermal", "late"}, "pulse.windows_s")
    if set(windows) != {"early", "thermal", "late"}:
        raise ValueError("Pulse requires early, thermal and late windows")
    previous = -1
    for name in ("early", "thermal", "late"):
        first, last = window(windows[name], f"pulse.windows_s.{name}")
        if first <= previous:
            raise ValueError("Pulse windows must be ordered and non-overlapping")
        previous = last
    if "sampling_window_s" in pulse:
        window(pulse["sampling_window_s"], "pulse.sampling_window_s")
    elif pulse["pulse_iv"]:
        raise ValueError("Pulse I-V requires sampling_window_s")
    if pulse["pulse_iv"]:
        for split, gates in pulse["gate_v"].items():
            if len(gates) < 2 or any(a >= b for a, b in zip(gates, gates[1:])):
                raise ValueError(f"Pulse I-V {split} needs at least two increasing gate biases")


def _parameter_recipe(parameters: dict, facts: dict) -> None:
    if parameters.get("recipe") == "configured":
        from .task import validate_parameters

        validate_parameters(parameters, facts)
        return
    common = {"recipe", "overrides"}
    wing = {"equivalent_capacitances", "fixed_inactive", "added_ranges", "case_additions",
            "fixed_values", "case_fixed_values"}
    recipe = parameters.get("recipe") if isinstance(parameters, dict) else None
    if recipe not in {"wing_source60_compact", "nano_fixed67"}:
        raise ValueError("Unknown task parameter recipe")
    _keys(parameters, common | (wing if recipe == "wing_source60_compact" else set()),
          "parameters")
    if not common <= set(parameters):
        raise ValueError("Parameter recipe and overrides are required")
    if recipe == "nano_fixed67":
        return
    if not wing <= set(parameters):
        raise ValueError("Wing compact recipe requires all of its explicit parameter settings")
    names = set(facts)
    aliases = parameters["equivalent_capacitances"]
    # Only these external-terminal groups have an established equivalence.
    # A shared unit is insufficient: e.g. CFG connects to the internal gate.
    proven_aliases = {"CGSO": {"CBGO"}, "CDSO": {"CBDO", "CFD"}}
    _keys(aliases, set(proven_aliases), "equivalent_capacitances")
    used = set()
    for representative, members in aliases.items():
        _names(members, f"equivalent_capacitances.{representative}", proven_aliases[representative])
        group = {representative, *members}
        if representative in members or group & used:
            raise ValueError("Equivalent capacitance groups must be disjoint without self-aliases")
        if any(facts[name]["kind"] != "continuous" or facts[name]["unit"] != "F"
               for name in group):
            raise ValueError("Equivalent capacitance members must be continuous capacitances")
        used |= group
    _names(parameters["fixed_inactive"], "fixed_inactive", names)
    ranges = parameters["added_ranges"]
    _keys(ranges, names, "added_ranges")
    for name, interval in ranges.items():
        _keys(interval, {"lower", "upper"}, f"added_ranges.{name}")
        if set(interval) != {"lower", "upper"}:
            raise ValueError(f"added_ranges.{name} requires both bounds")
        if facts[name]["kind"] != "continuous":
            raise ValueError(f"Cannot optimize model switch/integer {name} with a continuous solver")
        for value in interval.values():
            _legal_value(name, value, facts[name])
        if interval["lower"] >= interval["upper"]:
            raise ValueError(f"added_ranges.{name} bounds must increase")
    additions = parameters["case_additions"]
    _keys(additions, {"a", "b"}, "case_additions")
    if set(additions) != {"a", "b"}:
        raise ValueError("case_additions requires cases a and b")
    for case, values in additions.items():
        _names(values, f"case_additions.{case}", set(ranges))
    if set(ranges) - set(additions["a"]) - set(additions["b"]):
        raise ValueError("added_ranges contains parameters unused by either case")
    fixed = parameters["fixed_values"]
    _keys(fixed, names, "fixed_values")
    for name, value in fixed.items():
        _legal_value(name, value, facts[name])
    case_fixed = parameters["case_fixed_values"]
    _keys(case_fixed, {"a", "b"}, "case_fixed_values")
    if set(case_fixed) != {"a", "b"}:
        raise ValueError("case_fixed_values requires cases a and b")
    for case, values in case_fixed.items():
        _keys(values, names, f"case_fixed_values.{case}")
        for name, value in values.items():
            _legal_value(name, value, facts[name])


def _splits(values: dict, label: str, *, pairs: bool = False) -> None:
    _keys(values, {"fit", "holdout"}, label)
    if "fit" not in values:
        raise ValueError(f"{label}.fit is required")
    for split, items in values.items():
        if pairs:
            if not isinstance(items, list) or not items:
                raise ValueError(f"{label}.{split} must contain explicit [Vgs,Vds] pairs")
            for pair in items:
                if not isinstance(pair, list) or len(pair) != 2:
                    raise ValueError(f"{label}.{split} requires [Vgs,Vds] pairs")
                for value in pair:
                    _number(value, label)
            if len({tuple(pair) for pair in items}) != len(items):
                raise ValueError(f"Duplicate bias pair in {label}.{split}")
        else:
            _list(items, f"{label}.{split}")


def _legal_value(name: str, value: float, facts: dict) -> None:
    _number(value, name)
    if facts["kind"] != "continuous" and int(value) != value:
        raise ValueError(f"{name} requires an integer model value")
    for side, compare in (("lower", lambda a, b: a < b), ("upper", lambda a, b: a > b)):
        bound = facts.get(side)
        if bound is not None and (compare(value, bound) or
                (value == bound and not facts.get(side + "_closed", False))):
            raise ValueError(f"{name}={value} violates its official {side} bound")


def validate_profile(profile: dict) -> None:
    _keys(profile, _PROFILE_FIELDS | {"asset_versions", "model_implementation"}, "shared profile")
    if not _PROFILE_FIELDS <= set(profile):
        raise ValueError("Shared profile is incomplete; frozen profiles cannot inherit new defaults")
    if (type(profile.get("schema_version")) is not int or profile["schema_version"] != 1
            or profile.get("model_version") != MODEL_VERSION):
        raise ValueError("Shared config requires schema_version=1 and ASM-HEMT 101.0.0")
    if profile.get("model_implementation", "verilog_a") not in {"nano_builtin", "verilog_a"}:
        raise ValueError("Unknown shared model implementation")
    if not isinstance(profile.get("profile_id"), str) or not profile["profile_id"].strip():
        raise ValueError("profile_id must be nonempty")
    if "asset_versions" in profile:
        expected = _asset_versions()
        _keys(profile["asset_versions"], set(expected), "asset_versions")
        if profile["asset_versions"] != expected:
            raise ValueError("Frozen catalog asset_versions differ from the installed catalogs; "
                             "use the original assets or explicitly prepare a new profile")
    m = profile["measurement"]
    _keys(m, {"geometry", "temperatures_c", "body_bias_v", "dc_transfer", "dc_output", "cv", "s", "pulse", "controller_profiles"}, "measurement")
    if "controller_profiles" in m:
        from .protocols import DOMAINS, validate_controllers

        contexts = m["controller_profiles"]
        if not isinstance(contexts, dict) or set(contexts) != DOMAINS & set(m):
            raise ValueError("Controller profiles must match the provided measurement domains")
        for context in contexts.values():
            validate_controllers(context)
        steady = [value for name, value in contexts.items() if name != "pulse"]
        if any(value != steady[0] for value in steady):
            raise ValueError("The native task uses one static controller context for DC/CV/S")
        initial = profile["parameters"].get("initial", {})
        if initial and steady and any(initial[k] != v for k, v in steady[0].items()):
            raise ValueError("The complete public card must retain the static controller context")
    _keys(m["geometry"], {"width_m", "length_m", "nf"}, "geometry")
    for key in ("width_m", "length_m", "nf"):
        _list(m["geometry"][key], f"geometry.{key}", positive=True)
    if any(int(n) != n for n in m["geometry"]["nf"]):
        raise ValueError("geometry.nf must contain integers")
    _list(m["temperatures_c"], "temperatures_c")
    if any(value <= -273.15 for value in m["temperatures_c"]):
        raise ValueError("Temperature must exceed absolute zero")
    _number(m["body_bias_v"], "body_bias_v")
    if not set(m) & {"dc_transfer", "dc_output", "cv", "s", "pulse"}:
        raise ValueError("At least one measurement domain is required")
    for kind, sweep, fixed in (("dc_transfer", "gate_v", "drain_v"), ("dc_output", "drain_v", "gate_v")):
        if kind in m:
            _keys(m[kind], {"gate_v", "drain_v"}, kind)
            grid_values(m[kind][sweep])
            _splits(m[kind][fixed], f"{kind}.{fixed}")
    for domain in ("cv", "s", "pulse"):
        if domain in m:
            _validate_measurement_domain(domain, m[domain])
    p = profile["parameters"]
    facts = {row["name"]: row for row in model_parameter_rows()}
    _parameter_recipe(p, facts)
    _validate_profile_settings(profile, facts)


def _validate_measurement_domain(domain, data):
    if domain == "cv":
        _validate_cv(data)
    elif domain == "s":
        _validate_rf(data)
    else:
        _validate_pulse(data)


def _validate_cv(cv):
    _keys(cv, {"quantities", "sweep", "grid_v", "fixed_v", "frequency_hz"}, "cv")
    if cv["sweep"] not in {"vgs", "vds"}:
        raise ValueError("CV sweep must be vgs or vds")
    _names(cv["quantities"], "CV quantities", {"cgs", "cgd", "cds", "ciss", "coss", "crss"},
           nonempty=True)
    grid_values(cv["grid_v"])
    _splits(cv["fixed_v"], "cv.fixed_v")
    _number(cv["frequency_hz"], "cv.frequency_hz", positive=True)


def _validate_rf(rf):
    _keys(rf, {"quantities", "frequency_hz", "bias_v", "reference_impedance_ohm", "port_order", "reference_plane", "deembedding"}, "s")
    _names(rf["quantities"], "S quantities", {"S11", "S12", "S21", "S22"}, nonempty=True)
    if min(grid_values(rf["frequency_hz"])) <= 0:
        raise ValueError("S frequencies must be positive")
    _splits(rf["bias_v"], "s.bias_v", pairs=True)
    _number(rf["reference_impedance_ohm"], "s.reference_impedance_ohm", positive=True)
    if rf["port_order"] != ["gate", "drain"] or rf["reference_plane"] != "model_external_terminals" or rf["deembedding"] != "none":
        raise ValueError("This shared task supports the existing gate/drain external-terminal S protocol")


def _validate_pulse(pulse):
    _keys(pulse, {"protocol", "gate_v", "drain_v", "components", "pulse_iv", "sampling_window_s", "template", "time_s"}, "pulse")
    if pulse["protocol"] != "nano_pulse_waveform_v1":
        _splits(pulse["gate_v"], "pulse.gate_v")
        _splits(pulse["drain_v"], "pulse.drain_v")
    if not isinstance(pulse["pulse_iv"], bool):
        raise ValueError("pulse_iv must be a boolean")
    if pulse["protocol"] == "nano_pulse_waveform_v1":
        from .pulse_waveform import validate_protocol, time_grid
        physical = validate_protocol(pulse['template'])
        if (grid_values(pulse['time_s']) != time_grid(physical)
                or pulse['gate_v'] != {'fit': [physical['gate']['pulse_v']], 'holdout': []}
                or pulse['drain_v'] != {'fit': [physical['drain']['pulse_v']], 'holdout': []}
                or pulse['components'] != ['full'] or pulse['pulse_iv'] or 'sampling_window_s' in pulse):
            raise ValueError('Full waveform task must preserve its absolute grid and explicit excitation')
    elif pulse["protocol"] == "nano_stress_recovery_v1":
        if min(grid_values(pulse["time_s"])) <= 0:
            raise ValueError("Nano stress/recovery time_s values must be positive")
        required = {"stress_vgs", "stress_vds", "pre_time", "rise_time"}
        _keys(pulse["template"], required, "pulse.template")
        if set(pulse["template"]) != required:
            raise ValueError("Nano stress/recovery requires the complete timing template")
        for key, value in pulse["template"].items():
            _number(value, f"pulse.{key}", positive=key in {"pre_time", "rise_time"})
        if pulse["components"] != ["full"] or pulse["pulse_iv"] or "sampling_window_s" in pulse:
            raise ValueError("Nano stress/recovery supports its full trace, not Wing Pulse projections")
    elif pulse["protocol"] == "wing_transient_v1":
        _wing_pulse(pulse)
    else:
        raise ValueError("Unsupported Pulse protocol; the two protocols cannot be renamed into each other")


def _validate_profile_settings(profile, facts):
    p = profile["parameters"]
    _keys(p["overrides"], set(facts), "parameter overrides")
    for name, override in p["overrides"].items():
        if name not in facts:
            raise ValueError(f"Unknown ASM-HEMT parameter: {name}")
        _keys(override, {"active", "value", "lower", "upper", "positive"}, f"parameters.{name}")
        for field in ("active", "positive"):
            if field in override and not isinstance(override[field], bool):
                raise ValueError(f"{name}.{field} must be a boolean")
        if override.get("active") and facts[name]["kind"] != "continuous":
            raise ValueError(f"Cannot optimize model switch/integer {name} with a continuous solver")
        for field in ("value", "lower", "upper"):
            if field in override:
                _legal_value(name, override[field], facts[name])
        if "lower" in override and "upper" in override and override["lower"] >= override["upper"]:
            raise ValueError(f"{name} bounds must increase")
    e = profile["evaluation"]
    _keys(e, {"policy", "data_policy", "inclusive", "limits"}, "evaluation")
    if e["policy"] not in {"wing_target_peak_v1", "nano_native_internal"} or e["data_policy"] not in {"independent_holdout", "all"} or not isinstance(e["inclusive"], bool):
        raise ValueError("Unknown evaluation or data policy")
    _keys(e["limits"], {"dc_transfer", "dc_output", "cv", "s", "pulse", "pulse_delta", "pulse_iv"}, "evaluation.limits")
    for key, value in e["limits"].items():
        if not 0 < _number(value, key) <= 1:
            raise ValueError("Error limits must be fractions in (0,1]")
    n = profile["numerics"]
    _keys(n, {"wing", "nano", "parameters"}, "numerics")
    _keys(n["wing"], {"native_step_relative", "native_step_range_fraction", "outer_step_fraction", "ftol", "xtol", "gtol"}, "numerics.wing")
    for key, value in n["wing"].items():
        _number(value, f"numerics.wing.{key}", positive=True)
    if n["wing"]["outer_step_fraction"] > .1:
        raise ValueError("outer_step_fraction must be <=0.1")
    _keys(n["nano"], {"sensitivity_steps", "fit_diff_step"}, "numerics.nano")
    if _number(n["nano"]["fit_diff_step"], "fit_diff_step", positive=True) > .1:
        raise ValueError("fit_diff_step must be <=0.1")
    _list(n["nano"]["sensitivity_steps"], "sensitivity_steps", positive=True)
    if max(n["nano"]["sensitivity_steps"]) > .1:
        raise ValueError("sensitivity_steps must be <=0.1 in normalized coordinates")
    _keys(n["parameters"], set(facts), "step parameters")
    for name, step in n["parameters"].items():
        _keys(step, {"native_step", "range_fraction"}, f"numerics.parameters.{name}")
        if not step:
            raise ValueError(f"numerics.parameters.{name} must define an explicit step")
        for key, value in step.items():
            _number(value, f"{name}.{key}", positive=True)
        if step.get("range_fraction", 0) > .1:
            raise ValueError("range_fraction must be <=0.1 in transformed coordinates")
    s = profile["schedule"]
    _keys(s, {"relay", "wing", "nano"}, "schedule")
    allowed = {
        "relay": {"program_seconds", "handoff_seconds", "agent_seconds",
                  "finish_reserve_seconds", "closeout_seconds", "threads"},
        "wing": {"seconds", "program_seconds", "closeout_seconds", "task_closeout_seconds", "input_tokens"},
        "nano": {"local_max_nfev", "evaluation_budget", "only_steps", "skip_steps",
                 "max_run_seconds", "finish_reserve_seconds", "rth0_isolation",
                 "acceptance_policy_version", "joint_acceptance_steps"},
    }
    for backend, settings in s.items():
        _keys(settings, allowed[backend], f"schedule.{backend}")
        for key, value in settings.items():
            if backend == "nano" and key == "max_run_seconds" and value is None:
                continue
            if key == "acceptance_policy_version":
                if value not in {"stage_local_tradeoff_v2", "stage_absolute_tradeoff_v1"}:
                    raise ValueError("Unknown existing Nano acceptance policy")
            elif key in {"only_steps", "skip_steps", "joint_acceptance_steps"}:
                if not isinstance(value, list) or any(not isinstance(x, str) or not x.strip() for x in value) or len(value) != len(set(value)):
                    raise ValueError(f"{key} must contain unique stage names")
            elif backend == "nano" and key == "rth0_isolation":
                if not isinstance(value, bool):
                    raise ValueError("Nano rth0_isolation must be a boolean")
            elif backend == "nano" and key == "finish_reserve_seconds":
                if _number(value, f"schedule.{backend}.{key}") < 0:
                    raise ValueError("Nano finish_reserve_seconds must be nonnegative")
            else:
                _number(value, f"schedule.{backend}.{key}", positive=True)
                if key in {"threads", "local_max_nfev", "evaluation_budget", "input_tokens"} and int(value) != value:
                    raise ValueError(f"{key} must be an integer")
    relay = s["relay"]
    # A frozen pre-handoff profile may omit handoff_seconds. The relay adapter
    # supplies its runtime default without rewriting that profile or its hash.
    # When present it is an independent positive wall budget, validated above.
    if relay["finish_reserve_seconds"] >= relay["program_seconds"] or relay["closeout_seconds"] >= relay["agent_seconds"]:
        raise ValueError("Relay reserves must be smaller than their phase budgets")
    if "task_closeout_seconds" not in s["wing"]:
        raise ValueError("Wing schedule must declare task_closeout_seconds separately from independent closeout")
    if (s["wing"]["program_seconds"] + s["wing"]["closeout_seconds"]
            + s["wing"]["task_closeout_seconds"] >= s["wing"]["seconds"]):
        raise ValueError("Wing budget must leave time for Agent work after program and both closeout reserves")
    nano = s["nano"]
    if nano["evaluation_budget"] < 4:
        raise ValueError("Nano evaluation_budget must be at least 4")
    if set(nano["only_steps"]) & set(nano["skip_steps"]):
        raise ValueError("Nano only_steps and skip_steps must not overlap")
    if (nano.get("max_run_seconds") is not None and "finish_reserve_seconds" in nano
            and nano["finish_reserve_seconds"] >= nano["max_run_seconds"]):
        raise ValueError("Nano finish reserve must be smaller than max_run_seconds")


def load_profile(name: str = "wing_compact_v2", path: str | Path | None = None) -> dict:
    """Read a built-in profile or an explicit override; lists replace, objects merge.

    A user file may declare ``extends`` as a built-in profile name. A frozen full
    profile has no extends and is loaded exactly as saved, independent of defaults.
    """
    overlay = _read(Path(path).read_text(encoding="utf-8-sig")) if path is not None else None
    if (overlay is not None and "extends" not in overlay
            and ("asset_versions" in overlay or _PROFILE_FIELDS <= set(overlay))):
        profile = copy.deepcopy(overlay)
    else:
        selected = overlay.pop("extends", name) if overlay is not None else name
        if selected not in PROFILES:
            raise ValueError(f"Unknown built-in GaN profile: {selected}")
        profile = _merge(_asset(selected), overlay or {})
    profile.setdefault("asset_versions", _asset_versions())
    validate_profile(profile)
    return profile


def profile_hash(profile: dict) -> str:
    validate_profile(profile)
    versioned = profile | {"asset_versions": profile.get("asset_versions", _asset_versions())}
    return hashlib.sha256(json.dumps(versioned, sort_keys=True, ensure_ascii=False,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def numerical_settings(profile: dict, backend: str) -> dict:
    if backend not in {"wing", "nano"}:
        raise ValueError(f"Unknown numerical backend: {backend}")
    return copy.deepcopy(profile["numerics"][backend]) | {
        "parameter_steps": copy.deepcopy(profile["numerics"]["parameters"])}


def parameter_overrides(initial: dict, permitted: list[str], ranges: dict, profile: dict,
                        case: str | None = None) -> tuple[dict, list[str], dict]:
    """Apply explicit task roles/ranges without clipping initial values or solver guesses.

    The adapter applies its existing baseline recipe first. This function then
    applies the shared overrides to the effective task. No seed or true card is read.
    ``case`` is accepted for the A/B adapter; case defaults belong to its recipe.
    """
    del case
    initial, permitted, ranges = copy.deepcopy(initial), list(permitted), copy.deepcopy(ranges)
    facts = {row["name"]: row for row in model_parameter_rows()}
    for name, change in profile["parameters"]["overrides"].items():
        if name not in initial:
            raise ValueError(f"Override {name} is absent from the explicit initial card")
        if "value" in change:
            initial[name] = change["value"]
        if change.get("active") is False:
            permitted = [p for p in permitted if p != name]
            ranges.pop(name, None)
        elif change.get("active") is True and name not in permitted:
            if "lower" not in change or "upper" not in change:
                raise ValueError(f"Activating {name} requires both explicit task bounds")
            permitted.append(name)
            ranges[name] = {}
        if name in permitted:
            interval = ranges[name]
            for field in ("lower", "upper"):
                if field in change:
                    interval[field] = change[field]
        elif ("lower" in change or "upper" in change) and change.get("active") is not False:
            raise ValueError(f"{name} is fixed; use active=true to open a search interval")
    if not permitted:
        raise ValueError("Shared task must have at least one active parameter")
    if set(ranges) != set(permitted):
        raise ValueError("Task bounds must cover exactly its active parameters")
    for name, value in initial.items():
        if name not in facts:
            raise ValueError(f"Unknown ASM-HEMT parameter: {name}")
        _legal_value(name, value, facts[name])
    for name, interval in ranges.items():
        lower, upper = interval["lower"], interval["upper"]
        _legal_value(name, lower, facts[name])
        _legal_value(name, upper, facts[name])
        if not lower < upper or not lower <= initial[name] <= upper:
            raise ValueError(f"{name} initial value is outside its increasing task bounds")
    return initial, permitted, ranges
