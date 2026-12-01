"""Frequency and bias evidence for RF structure hypotheses, without selecting a circuit.

This is a read-only diagnostic. Algebraic Z trends are not an ASM subcircuit
simulation and never update a card, a score, or a topology.
"""
from __future__ import annotations

from collections.abc import Mapping
import math

import numpy as np

from case2_diagnostics import _context, _rf_matrix, _z_samples


def _fit_trends(frequency: np.ndarray, imaginary_z: np.ndarray) -> dict:
    """Compare inverse-frequency and inverse-plus-linear-frequency trends."""
    order = np.argsort(frequency)
    frequency, imaginary_z = frequency[order], imaginary_z[order]
    # Repeated rows must not leak the same frequency into train and validation.
    unique, inverse = np.unique(frequency, return_inverse=True)
    values = np.bincount(inverse, weights=imaginary_z) / np.bincount(inverse)
    if len(unique) < 6:
        return {"status": "insufficient_frequency_points", "distinct_frequencies": len(unique)}
    omega = 2.0 * np.pi * unique
    omega0 = float(np.exp(np.mean(np.log(omega))))
    x = omega / omega0
    design = np.column_stack((1.0 / x, x))
    heldout = max(2, math.ceil(len(unique) / 4))
    split = len(unique) - heldout
    train = design[:split]
    condition = float(np.linalg.cond(train))
    if not math.isfinite(condition) or condition > 1e6:
        return {"status": "ill_conditioned_frequency_basis", "basis_condition": (
            condition if math.isfinite(condition) else None
        )}
    capacitive = np.linalg.lstsq(train[:, :1], values[:split], rcond=None)[0]
    mixed = np.linalg.lstsq(train, values[:split], rcond=None)[0]
    cap_error = float(np.sqrt(np.mean((design[split:, :1] @ capacitive
                                       - values[split:]) ** 2)))
    mixed_error = float(np.sqrt(np.mean((design[split:] @ mixed - values[split:]) ** 2)))
    all_coefficients = np.linalg.lstsq(design, values, rcond=None)[0]
    scale = float(np.sqrt(np.mean(values ** 2)))
    floor = max(1e-9, scale * 1e-8)
    improvement = (cap_error - mixed_error) / max(cap_error, floor)
    inductance = float(all_coefficients[1] / omega0)
    train_inductance = float(mixed[1] / omega0)
    # These are descriptive evidence gates, not a noise model or circuit decision.
    supported = bool(
        cap_error > floor
        and improvement >= 0.25
        and mixed_error <= max(0.10 * scale, floor)
        and inductance > 0.0
        and train_inductance > 0.0
        and abs(all_coefficients[1]) > floor
    )
    return {
        "status": "positive_omega_trend" if supported else "not_supported",
        "distinct_frequencies": len(unique),
        "frequency_Hz": [float(unique[0]), float(unique[-1])],
        "heldout_high_frequency_points": heldout,
        "heldout_frequency_Hz": [float(unique[split]), float(unique[-1])],
        "basis_condition": condition,
        "A_ohm_per_second": float(all_coefficients[0] * omega0),
        "omega_coefficient_H": inductance,
        "train_omega_coefficient_H": train_inductance,
        "heldout_capacitive_rmse_ohm": cap_error,
        "heldout_mixed_rmse_ohm": mixed_error,
        "heldout_relative_improvement": float(improvement),
    }


def _convert(view: dict, rows: np.ndarray, impedance: float,
             condition_limit: float) -> tuple[np.ndarray, np.ndarray, dict]:
    s = _rf_matrix(view, rows)
    finite = np.isfinite(s).all(axis=(1, 2))
    z = np.zeros(s.shape, dtype=complex)
    valid = np.zeros(len(s), dtype=bool)
    conditions: list[float | None] = []
    if finite.any():
        values, conditions, accepted = _z_samples(s[finite], impedance, condition_limit)
        z[finite], valid[finite] = values, accepted
    finite_conditions = [value for value in conditions if value is not None]
    excluded = int(len(s) - valid.sum())
    return z, valid, {
        "accepted_points": int(valid.sum()),
        "excluded_points": excluded,
        "nonfinite_S_points": int((~finite).sum()),
        "max_condition_I_minus_S": max(finite_conditions, default=None),
        "condition_limit": condition_limit,
        "warning": (
            "Invalid or ill-conditioned S-to-Z points were excluded; trends use the rest."
            if excluded else None
        ),
    }


def _trends(frequency: np.ndarray, z: np.ndarray, valid: np.ndarray,
            ports: list[str]) -> dict:
    frequency, z = frequency[valid], z[valid]
    result = {
        "matrix": {
            f"z{row + 1}{column + 1}": _fit_trends(frequency, z[:, row, column].imag)
            for row in range(2) for column in range(2)
        },
        "approximate_branches": {},
    }
    if set(ports) == {"g", "d"}:
        gate, drain = ports.index("g"), ports.index("d")
        shared = (z[:, gate, drain] + z[:, drain, gate]) / 2.0
        branches = {
            "Lg": z[:, gate, gate] - shared,
            "Ld": z[:, drain, drain] - shared,
            "Ls": shared,
        }
        result["approximate_branches"] = {
            name: _fit_trends(frequency, value.imag) for name, value in branches.items()
        }
        result["offdiagonal_nonreciprocity_rms_ohm"] = (
            float(np.sqrt(np.mean(np.abs(z[:, gate, drain] - z[:, drain, gate]) ** 2)))
            if len(z) else None
        )
    return result


def _fit_summary(fits: list[dict], distinct_biases: int) -> dict:
    estimates = [fit["omega_coefficient_H"] for fit in fits if "omega_coefficient_H" in fit]
    if not estimates:
        return {"status": "insufficient_frequency_evidence", "fitted_bias_views": 0}
    median = float(np.median(estimates))
    relative_spread = float(
        np.median(np.abs(np.asarray(estimates) - median)) / max(abs(median), 1e-30)
    )
    supported = sum(fit.get("status") == "positive_omega_trend" for fit in fits)
    positive = sum(value > 0.0 for value in estimates)
    if distinct_biases < 2 or len(estimates) < 2:
        status = "insufficient_bias_comparison"
    elif (
        supported / len(fits) >= 0.75
        and positive / len(estimates) >= 0.75
        and median > 0.0
        and relative_spread <= 0.5
    ):
        status = "consistent_positive_omega_trend"
    elif supported == 0:
        status = "not_supported"
    else:
        status = "inconsistent_across_bias"
    return {
        "status": status,
        "fitted_bias_views": len(estimates),
        "positive_heldout_supported_views": supported,
        "median_omega_coefficient_H": median,
        "range_omega_coefficient_H": [float(min(estimates)), float(max(estimates))],
        "relative_median_absolute_deviation": relative_spread,
    }


def _cross_bias(views: list[dict], source: str) -> list[dict]:
    import json

    groups: dict[str, list[dict]] = {}
    for view in views:
        if source not in view:
            continue
        # Geometry, flags, port order and bandwidth are not bias comparisons.
        key = json.dumps({
            "device": view["device"], "model_flags": view["model_flags"],
            "impedance_ohm": view["reference_impedance_ohm"],
            "ports": view["port_order"], "frequency_Hz": view["frequency_Hz"],
        }, sort_keys=True)
        groups.setdefault(key, []).append(view)
    comparisons = []
    for key, members in groups.items():
        context = json.loads(key)
        comparisons.append(("all_biases", context, members))
        # Drain bias changes gain and nonreciprocity, so also compare gate-bias
        # sweeps at each fixed operating regime. Keep every regime, not just
        # favorable fits, and retain the all-bias counterevidence above.
        regimes: dict[str, list[dict]] = {}
        for view in members:
            if "vds" not in view["conditions"]:
                continue
            fixed = {key: value for key, value in view["conditions"].items() if key != "vgs"}
            regimes.setdefault(json.dumps(fixed, sort_keys=True), []).append(view)
        if len(regimes) > 1:
            for fixed, regime_members in regimes.items():
                comparisons.append((
                    "fixed_drain_bias",
                    {**context, "fixed_conditions": json.loads(fixed)},
                    regime_members,
                ))
    result = []
    for comparison, context, members in comparisons:
        biases = {json.dumps(view["conditions"], sort_keys=True) for view in members}
        summary = {
            "comparison": comparison,
            "context": context,
            "view_ids": [view["view_id"] for view in members],
            "distinct_biases": len(biases),
        }
        for field, names in (
            ("matrix", ("z11", "z12", "z21", "z22")),
            ("approximate_branches", ("Lg", "Ld", "Ls")),
        ):
            summary[field] = {
                name: _fit_summary(
                    [view[source][field].get(name, {}) for view in members], len(biases)
                )
                for name in names
                if any(name in view[source][field] for view in members)
            }
        nonreciprocity = [
            view[source]["offdiagonal_nonreciprocity_rms_ohm"] for view in members
            if view[source].get("offdiagonal_nonreciprocity_rms_ohm") is not None
        ]
        summary["range_offdiagonal_nonreciprocity_rms_ohm"] = (
            [min(nonreciprocity), max(nonreciprocity)] if nonreciprocity else None
        )
        result.append(summary)
    return result


def _three_port_template(report: dict) -> dict:
    """Make a test seed, not an extraction verdict, for the full port network.

    The off-diagonal approximation is confounded by the intrinsic active device
    and its external bulk connection. An unsupported isolated Ls estimate cannot
    exclude source inductance from a jointly tested three-terminal topology.
    """
    supported = []
    source = "reference"
    for candidate in ("reference_minus_prediction", "reference"):
        fits = [
            (view, field, name, fit)
            for view in report["views"] if candidate in view
            for field in ("approximate_branches", "matrix")
            for name, fit in view[candidate][field].items()
            if fit.get("status") == "positive_omega_trend"
            and fit.get("omega_coefficient_H", 0.0) > 0.0
        ]
        if fits:
            source, supported = candidate, fits
            break
    if not supported:
        return {
            "available": False, "inductances_H": {},
            "reason": "No heldout-supported positive omega trend in the current data; obtain a discriminating circuit or frequency observation first.",
        }
    branch_fits = [item for item in supported if item[1] == "approximate_branches"]
    scale = float(np.median([item[3]["omega_coefficient_H"] for item in branch_fits or supported]))
    low = min(view["frequency_Hz"][0] for view, _, _, _ in supported)
    high = max(view["frequency_Hz"][1] for view, _, _, _ in supported)
    # An unidentifiable branch starts weakly: at the highest measured frequency
    # its reactance equals the supported scale at the lowest frequency. This
    # uses this dataset's bandwidth and scale, not a historical fitted value.
    weak_seed = scale * low / high
    values, basis, counterevidence = {}, {}, {}
    for name in ("Lg", "Ld", "Ls"):
        fits = [view[source]["approximate_branches"].get(name, {})
                for view in report["views"] if source in view]
        positive = [fit["omega_coefficient_H"] for fit in fits
                    if fit.get("status") == "positive_omega_trend"]
        values[name] = float(np.median(positive)) if positive else weak_seed
        basis[name] = {
            "method": "median_supported_current_trend" if positive else "weak_bandwidth_scaled_test_seed",
            "independent_extraction": "supported_trend" if positive else "unresolved_requires_joint_test",
            "positive_trend_views": len(positive),
        }
        counterevidence[name] = [fit.get("status") for fit in fits
                                 if fit.get("status") != "positive_omega_trend"]
    return {
        "available": True, "topology": "shared_gate_drain_source_series_inductance",
        "inductances_H": values, "seed_basis": basis,
        "evidence_source": source, "supported_scale_H": scale,
        "frequency_ratio": low / high, "counterevidence": counterevidence,
        "evidence": [{"view_id": view["view_id"], "field": field, "component": name}
                     for view, field, name, _ in supported],
        "interpretation": "This is a full three-port circuit-test seed. An unresolved isolated branch estimate is not evidence to remove that port's inductance. Test and jointly optimize all three on the same core and full formal views.",
    }


def complete_series_inductances(report: dict, proposed: Mapping[str, float], *,
                                current: Mapping[str, float] | None = None) -> dict:
    """Complete an authorized three-port test while preserving explicit inputs."""
    names = ("Lg", "Ld", "Ls")
    if not isinstance(proposed, Mapping) or not set(proposed) <= set(names):
        raise ValueError("inductances_H may only contain Lg, Ld, Ls")
    template = report.get("three_port_template") or _three_port_template(report)
    if not template.get("available"):
        raise ValueError(template["reason"])
    current = current or {}
    values, preserved, completed = {}, [], []
    for name in names:
        if name in proposed:
            value = proposed[name]
        elif name in current:
            value = current[name]
            preserved.append(name)
        else:
            value = template["inductances_H"][name]
            completed.append(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and strictly positive in H")
        values[name] = float(value)
    return {
        "inductances_H": values,
        "completion": {
            "provided": list(proposed), "preserved": preserved, "completed": completed,
            "seed_basis": {name: template["seed_basis"][name] for name in completed},
            "evidence_source": template["evidence_source"],
        },
    }


def analyze_structure(
    manifest: dict,
    predictions: Mapping[str, np.ndarray] | None = None,
    *,
    condition_limit: float = 1e12,
) -> dict:
    """Return finite JSON evidence, using reference data even without a useful card.

    Predictions, when supplied, must contain every non-auxiliary RF view with
    exactly the reference row shape and frequency grid. Invalid S samples are
    excluded and counted; invalid units, grids or protocol metadata raise ValueError.
    The optional residual is reference minus prediction, so positive coefficients
    indicate a possible missing contribution in the predicted response.
    """
    if not math.isfinite(condition_limit) or condition_limit <= 1:
        raise ValueError("condition_limit must be finite and greater than one")
    protocol = manifest.get("task", {}).get("protocol", {})
    views = []
    for view in manifest["views"]:
        if view.get("auxiliary", False) or view["family"] != "sparameters":
            continue
        simulation = view.get("simulation", {})
        settings = simulation.get("sparameters", {})
        impedance = settings.get("task_reference_impedance_ohm", settings.get(
            "reference_impedance_ohm", protocol.get("rf_reference_impedance_ohm")
        ))
        if impedance is None or not math.isfinite(float(impedance)) or float(impedance) <= 0:
            raise ValueError(f"{view['id']}: finite positive RF reference impedance required")
        impedance = float(impedance)
        raw_ports = settings.get("task_port_order", protocol.get("rf_port_order"))
        if (
            not isinstance(raw_ports, (list, tuple)) or len(raw_ports) != 2
            or not all(isinstance(port, str) for port in raw_ports)
            or raw_ports[0] == raw_ports[1]
        ):
            raise ValueError(f"{view['id']}: explicit two-port order required")
        ports = [port.lower() for port in raw_ports]
        if simulation.get("axis", {}).get("unit") != "Hz":
            raise ValueError(f"{view['id']}: RF frequency axis must explicitly use Hz")
        reference = np.asarray(view["rows"], dtype=float)
        if reference.ndim != 2 or reference.shape[0] == 0 or reference.shape[1] < 2:
            raise ValueError(f"{view['id']}: nonempty RF row matrix required")
        frequency = reference[:, 0]
        if not np.isfinite(frequency).all() or np.any(frequency <= 0):
            raise ValueError(f"{view['id']}: finite positive frequencies required")
        rz, rv, conversion = _convert(view, reference, impedance, condition_limit)
        item = {
            **_context(view),
            "reference_impedance_ohm": impedance,
            "port_order": ports,
            "frequency_Hz": [float(frequency.min()), float(frequency.max())],
            "reference_conversion": conversion,
            "reference": _trends(frequency, rz, rv, ports),
        }
        if predictions is not None:
            if view["id"] not in predictions:
                raise ValueError(f"{view['id']}: missing predicted RF response")
            predicted = np.asarray(predictions[view["id"]], dtype=float)
            if predicted.shape != reference.shape or not np.array_equal(
                predicted[:, 0], frequency
            ):
                raise ValueError(f"{view['id']}: predicted rows/frequency grid differ")
            pz, pv, predicted_conversion = _convert(
                view, predicted, impedance, condition_limit
            )
            item["prediction_conversion"] = predicted_conversion
            item["reference_minus_prediction"] = _trends(
                frequency, rz - pz, rv & pv, ports
            )
        views.append(item)
    result = {
        "schema_version": 1,
        "status": "ok" if views else "no_rf_views",
        "mode": "reference_only" if predictions is None else "reference_and_residual",
        "method": {
            "transform": "Z = Z0 (I + S) (I - S)^-1; full complex two-port matrix",
            "frequency_unit": "Hz",
            "models": ["Im(Z) = A/omega", "Im(Z) = A/omega + omega*L"],
            "fit": "Unconstrained least squares on x=omega/geometric_mean(omega).",
            "validation": "Fit lower frequencies; hold out the highest quarter (at least two).",
            "residual_sign": "reference_minus_prediction",
            "bias_comparisons": (
                "All biases and every fixed drain-bias regime; no views selected by fit."
            ),
            "evidence_thresholds": {
                "min_distinct_frequencies": 6,
                "min_heldout_relative_improvement": 0.25,
                "max_heldout_mixed_rmse_fraction_of_signal_rms": 0.10,
                "min_cross_bias_supported_fraction": 0.75,
                "max_cross_bias_relative_median_absolute_deviation": 0.5,
            },
        },
        "views": views,
        "cross_bias": {"reference": _cross_bias(views, "reference")},
        "limitations": [
            "A positive omega coefficient is a frequency-shape clue, not proof of an inductor. "
            "A diagonal matrix coefficient is an effective port trend, not an extracted Lg or Ld.",
            "Intrinsic charge, access impedance, non-quasistatic behavior and de-embedding "
            "errors can mimic this trend; the two trend models are not exhaustive.",
            "Three-terminal estimates use Ls~mean(L12,L21), Lg~Lgg-Ls, Ld~Ldd-Ls. "
            "The actual ASM device has a fourth bulk terminal held at its specified external "
            "connection; adding source inductance does not move bulk with source. "
            "Therefore this matrix interpretation is approximate, not an exact ASM transform.",
            "Candidate error may dominate reference-minus-prediction; reference evidence "
            "remains separately available at startup.",
            "Heldout validation and bias consistency are descriptive checks, not statistical "
            "confidence intervals or formal task scores.",
            "No circuit is selected. An unresolved isolated Ls trend does not exclude "
            "source inductance in the joint network. When the task calls for a full "
            "three-port parasitic test, use three_port_template and compare the actual "
            "circuit against the same intrinsic card on all formal views.",
        ],
    }
    if predictions is not None:
        result["cross_bias"]["reference_minus_prediction"] = _cross_bias(
            views, "reference_minus_prediction"
        )
    result["three_port_template"] = _three_port_template(result)
    return result
