"""Shared, explicit absolute-time Nano PULSE protocol; no Nano31 dependency."""

import hashlib
import json
import math

PROTOCOL = "nano_pulse_waveform_v1"
PULSE_FIELDS = {"initial_v", "pulse_v", "delay_s", "rise_s", "fall_s", "width_s", "period_s"}


def _number(value):
    result = float(str(value).replace("D", "e").replace("d", "e"))
    if not math.isfinite(result):
        raise ValueError("Pulse data must be finite")
    return result


def validate_protocol(protocol):
    if protocol.get("protocol") != PROTOCOL or protocol.get("time_reference") != "absolute":
        raise ValueError("Explicit absolute-time Pulse waveform protocol required")
    if not {"tstart_s", "tstop_s", "tstep_s", "gate", "drain"} <= protocol.keys():
        raise ValueError("Incomplete Pulse waveform protocol")
    for key in ("tstart_s", "tstop_s", "tstep_s"):
        if isinstance(protocol.get(key), bool) or not isinstance(protocol.get(key), (int, float)):
            raise ValueError("Invalid Pulse timing")
        _number(protocol[key])
    start, stop, step = (protocol[k] for k in ("tstart_s", "tstop_s", "tstep_s"))
    count = round((stop - start) / step) if step > 0 else 0
    if start < 0 or stop <= start or step <= 0 or not 1 <= count <= 1_000_000:
        raise ValueError("Invalid/broad Pulse time grid")
    if not math.isclose(start + count * step, stop, rel_tol=1e-10, abs_tol=1e-15):
        raise ValueError("Pulse stop must lie on the declared grid")
    for axis in ("gate", "drain"):
        pulse = protocol.get(axis, {})
        if set(pulse) != PULSE_FIELDS:
            raise ValueError(f"Incomplete {axis} PULSE excitation")
        if any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
            for v in pulse.values()
        ):
            raise ValueError("Pulse excitation must contain finite numeric SI values")
        if (
            pulse["delay_s"] < 0
            or min(pulse[k] for k in ("rise_s", "fall_s", "width_s", "period_s")) <= 0
        ):
            raise ValueError("Invalid Pulse edge timing")
        if pulse["rise_s"] + pulse["width_s"] + pulse["fall_s"] > pulse["period_s"]:
            raise ValueError("Pulse edges and width exceed period")
    # Provenance remains in the manifest, outside the physical response key.
    return {
        key: (dict(protocol[key]) if key in {"gate", "drain"} else protocol[key])
        for key in ("protocol", "time_reference", "tstart_s", "tstop_s", "tstep_s", "gate", "drain")
    }


def voltage_at(time, pulse):
    elapsed = time - pulse["delay_s"]
    low, high = pulse["initial_v"], pulse["pulse_v"]
    if elapsed <= 0:
        return low
    elapsed %= pulse["period_s"]
    rise, width, fall = (pulse[k] for k in ("rise_s", "width_s", "fall_s"))
    if elapsed < rise:
        return low + (high - low) * elapsed / rise
    if elapsed <= rise + width:
        return high
    if elapsed < rise + width + fall:
        return high + (low - high) * (elapsed - rise - width) / fall
    return low


def time_grid(protocol):
    p = validate_protocol(protocol)
    count = round((p["tstop_s"] - p["tstart_s"]) / p["tstep_s"]) + 1
    values = [p["tstart_s"] + i * p["tstep_s"] for i in range(count)]
    values[-1] = p["tstop_s"]
    return values


def waveform_id(protocol):
    canonical = validate_protocol(protocol)
    return (
        "wave_"
        + hashlib.sha256(
            json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()[:20]
    )


def waveform_points(protocol, temperature_k):
    p = validate_protocol(protocol)
    if not math.isfinite(temperature_k) or temperature_k <= 0:
        raise ValueError("Invalid absolute Pulse temperature")
    return [
        dict(
            pulse_id=waveform_id(p),
            pulse_protocol=PROTOCOL,
            time=t,
            vgs=voltage_at(t, p["gate"]),
            vds=voltage_at(t, p["drain"]),
            temperature=temperature_k,
        )
        for t in time_grid(p)
    ]
