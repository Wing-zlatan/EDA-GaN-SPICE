import copy
import itertools


def validate_parameters(parameters, facts):
    from . import _keys, _legal_value, _names

    _keys(parameters, {"recipe", "overrides", "initial", "permitted", "ranges", "log_parameters"}, "parameters")
    initial = parameters["initial"]
    if set(initial) != set(facts):
        raise ValueError("Configured task requires the complete model card")
    for name, value in initial.items():
        _legal_value(name, value, facts[name])
    allowed = parameters["permitted"]
    _names(allowed, "permitted", set(facts), nonempty=True)
    ranges = parameters["ranges"]
    if set(ranges) != set(allowed):
        raise ValueError("Configured ranges must match the whitelist exactly")
    _names(parameters.get("log_parameters", []), "log_parameters", set(allowed))
    for name, bounds in ranges.items():
        _keys(bounds, {"lower", "upper"}, name)
        lo, hi = bounds["lower"], bounds["upper"]
        _legal_value(name, lo, facts[name])
        _legal_value(name, hi, facts[name])
        if facts[name]["kind"] != "continuous" or not lo <= initial[name] <= hi or lo >= hi:
            raise ValueError(f"Invalid configured range or initial value: {name}")
        if name in parameters.get("log_parameters", []) and lo <= 0:
            raise ValueError(f"Log coordinate needs positive bounds: {name}")
    if parameters.get("overrides"):
        raise ValueError("Configured tasks edit initial/permitted/ranges directly, not recipe overrides")


def definition(profile):
    from . import numerical_settings, profile_hash, validate_profile

    validate_profile(profile)
    p = profile["parameters"]
    if p["recipe"] != "configured":
        raise ValueError("Generic task preparation requires a configured parameter definition")
    return {"initial": copy.deepcopy(p["initial"]), "space": {
        "model_version": profile["model_version"],
        "permitted_parameters": list(p["permitted"]),
        "initial_ranges": copy.deepcopy(p["ranges"]),
        "search_bounds": copy.deepcopy(p["ranges"]),
        "truth_sampling_ranges": copy.deepcopy(p["ranges"]),
        "fixed_parameters": {n: v for n, v in p["initial"].items() if n not in p["permitted"]},
        "shared_config": copy.deepcopy(profile), "shared_config_sha256": profile_hash(profile),
        "numerical_settings": numerical_settings(profile, "wing"),
    }}


def curves(profile):
    from . import grid_values, validate_profile
    from .protocols import RECOVERY, controller_context

    validate_profile(profile)
    m = profile["measurement"]
    result = []
    geometries = itertools.product(m["geometry"]["width_m"], m["geometry"]["length_m"], m["geometry"]["nf"])
    for w, length, nf in geometries:
        for temperature in m["temperatures_c"]:
            common = {"geometry": {"W": w, "L": length, "NF": nf}, "temperature_c": temperature,
                      "body_bias": m["body_bias_v"], "x_unit": "V", "error_inclusive": True}
            for domain, kind, sweep, fixed in (("dc_transfer", "idvg", "gate_v", "drain_v"),
                                              ("dc_output", "idvd", "drain_v", "gate_v")):
                if domain not in m:
                    continue
                for bias in m[domain][fixed]["fit"]:
                    result.append(common | {"kind": kind, "fixed_bias": bias, "y_unit": "A",
                        "x": grid_values(m[domain][sweep]), "error_limit": profile["evaluation"]["limits"][domain]})
                    if controller_context(profile, domain) is not None:
                        result[-1]["controller_profile"] = controller_context(profile, domain)
            if "cv" in m:
                cv = m["cv"]
                for bias in cv["fixed_v"]["fit"]:
                    for quantity in cv["quantities"]:
                        result.append(common | {"kind": "cv", "quantity": quantity,
                            "sweep": cv["sweep"], "frequency_hz": cv["frequency_hz"],
                            "fixed_bias": bias, "y_unit": "F", "x": grid_values(cv["grid_v"]),
                            "error_limit": profile["evaluation"]["limits"]["cv"]})
                        if controller_context(profile, "cv") is not None:
                            result[-1]["controller_profile"] = controller_context(profile, "cv")
            if "s" in m:
                s = m["s"]
                for gate, drain in s["bias_v"]["fit"]:
                    protocol = {"temperature_c": temperature, "body_bias_v": m["body_bias_v"],
                        "vgs_v": gate, "vds_v": drain, **{key: s[key] for key in
                            ("port_order", "reference_impedance_ohm", "reference_plane", "deembedding")}}
                    for quantity in s["quantities"]:
                        result.append(common | {"kind": "s", "quantity": quantity, "fixed_bias": drain,
                            "s_protocol": protocol, "x_unit": "Hz", "y_unit": "1",
                            "x": grid_values(s["frequency_hz"]), "controller_profile": controller_context(profile, "s"),
                            "error_limit": profile["evaluation"]["limits"]["s"]})
            if "pulse" in m:
                pulse = m["pulse"]
                if pulse['protocol'] == 'nano_pulse_waveform_v1':
                    from .pulse_waveform import validate_protocol, time_grid
                    physical = validate_protocol(pulse['template'])
                    times = time_grid(physical)
                    result.append(common | {'kind': 'pulse', 'fixed_bias': physical['drain']['pulse_v'],
                        'name': 'Nano complete PULSE waveform; absolute time including t=0',
                        'x_unit': 's', 'y_unit': 'A', 'x': times, 'pulse_component': 'full',
                        'pulse_protocol': physical | {'temperature_c': temperature, 'time_s': times},
                        'controller_profile': controller_context(profile,'pulse'),
                        'error_limit': profile['evaluation']['limits']['pulse']})
                    continue
                if pulse["protocol"] != RECOVERY or pulse["components"] != ["full"] or pulse["pulse_iv"]:
                    raise ValueError("The native task entry requires full Nano stress/recovery traces")
                times = grid_values(pulse["time_s"])
                for gate, drain in itertools.product(pulse["gate_v"]["fit"], pulse["drain_v"]["fit"]):
                    result.append(common | {"kind": "pulse", "fixed_bias": drain,
                        "name": "Nano stress-recovery Id(t); relative time after stress transition",
                        "x_unit": "s", "y_unit": "A", "x": times, "pulse_component": "full",
                        "pulse_protocol": {"protocol": RECOVERY, "temperature_c": temperature,
                            "vgs": gate, "vds": drain, "time_s": times, **pulse["template"]},
                        "controller_profile": controller_context(profile, "pulse"),
                        "error_limit": profile["evaluation"]["limits"]["pulse"]})
    return [row | {"id": f"{profile['profile_id']}-{i:03d}"} for i, row in enumerate(result, 1)]
