import math


CONTROLLERS = {"SHMOD", "TRAPMOD", "RGATEMOD", "RDSMOD"}
DOMAINS = {"dc_transfer", "dc_output", "cv", "s", "pulse"}
RECOVERY = "nano_stress_recovery_v1"


def validate_controllers(values):
    if not isinstance(values, dict) or set(values) != CONTROLLERS:
        raise ValueError("Controller context must declare SHMOD/TRAPMOD/RGATEMOD/RDSMOD")
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value != int(value):
            raise ValueError(f"Invalid controller value: {name}")
        if value not in (range(4) if name == "TRAPMOD" else range(2)):
            raise ValueError(f"Invalid controller value: {name}")


def controller_context(profile, domain):
    contexts = profile["measurement"].get("controller_profiles", {})
    return dict(contexts[domain]) if contexts else None


def is_recovery(protocol):
    return isinstance(protocol, dict) and protocol.get("protocol") == RECOVERY


def validate_recovery(protocol):
    required = {"protocol", "temperature_c", "stress_vgs", "stress_vds", "pre_time",
                "rise_time", "vgs", "vds", "time_s"}
    if not is_recovery(protocol) or set(protocol) != required:
        raise ValueError("Incomplete Nano stress/recovery protocol")
    numbers = [protocol[k] for k in required - {"protocol", "time_s"}]
    times = protocol["time_s"]
    if (not isinstance(times, list) or len(times) < 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                   for v in [*numbers, *times])
            or protocol["temperature_c"] <= -273.15
            or protocol["pre_time"] <= 0 or protocol["rise_time"] <= 0
            or times[0] <= 0 or any(a >= b for a, b in zip(times, times[1:]))):
        raise ValueError("Invalid Nano recovery bias, temperature or relative time grid")
