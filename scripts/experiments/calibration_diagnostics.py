"""Offline source-equation and progress diagnostics for GaN calibration.

Equation and progress diagnostics guide the next calibration action. Capacity
uses a simplified expression with internal overdrive and self-heating omitted.
Resistance intervals include their temperature, bias and access assumptions.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math

import numpy as np

from metrics import LOG_FLOOR_A, SCORING_PROFILE, transform_values

Q = 1.602176462e-19  # asmhemt_101_0/constants.h default P_Q_NIST1998.
LOW_CURRENT_PEAK_RATIO = 1e-3
SMALL_RELATIVE_RESPONSE = 1e-8
_MODEL = "nano31/models/asmhemt_101_0/asmhemt.va"


def _matched_arrays(view: dict, prediction: Sequence) -> tuple[np.ndarray, np.ndarray, list[int]]:
    reference = np.asarray(view["rows"], dtype=float)
    predicted = np.asarray(prediction, dtype=float)
    if predicted.ndim != 2 or predicted.shape[1] != reference.shape[1] or not len(predicted):
        raise ValueError(f"Response shape mismatch for {view['id']}")
    if not np.isfinite(predicted).all() or not np.isfinite(reference).all():
        raise ValueError(f"Nonfinite response for {view['id']}")
    by_axis = {x: i for i, x in enumerate(reference[:, 0])}
    try:
        reference = reference[[by_axis[x] for x in predicted[:, 0]]]
    except KeyError as error:
        raise ValueError(f"Unknown response axis for {view['id']}: {error.args[0]}") from error
    columns = [c["column_index"] for c in view["curves"] if c["role"] == "response"]
    return reference, predicted, columns


def _ns_at_temperature(p: Mapping[str, float], side: str, ratio: float) -> float:
    raw = p[f"NS0ACC{side}"] * (1.0 - p["KNS0"] * (ratio - 1.0))
    # Same hypmax(raw, 1, 1e-3) as the access model.
    return 0.5 * (raw + 1.0 + math.sqrt((raw - 1.0) ** 2 + 1e-3))


def access_capacity(views: Sequence[dict], p: Mapping[str, float],
                    predictions: Mapping[str, Sequence], *, limit: int = 12) -> dict:
    if p["RDSMOD"] != 1:
        return {"status": "inactive", "reason": "RDSMOD != 1"}
    rows = []
    for view in views:
        if view["family"] not in ("id_vg", "id_vd") or view["id"] not in predictions:
            continue
        ref, pred, columns = _matched_arrays(view, predictions[view["id"]])
        d = view["simulation"]["device"]
        width = float(d["width_per_finger_m"]) * float(d["fingers"])
        temperature = float(d["temperature_K"])
        ratio = temperature / (p["TNOM"] + 273.15)
        if width <= 0 or ratio <= 0:
            raise ValueError("Capacity diagnostics require positive width and absolute temperature")
        velocity = p["VSATACCS"] * ratio ** p["ATS"]
        density = {side: Q * _ns_at_temperature(p, suffix, ratio) * velocity
                   for side, suffix in (("source", "S"), ("drain", "D"))}
        reference_peak = float(np.max(np.abs(ref[:, columns]))) / width
        prediction_peak = float(np.max(np.abs(pred[:, columns]))) / width
        minimum = min(density.values())
        if not math.isfinite(minimum) or minimum <= 0:
            raise ValueError("Nonpositive or nonfinite access capacity")
        rows.append({
            "view_id": view["id"], "auxiliary": view["auxiliary"],
            "total_width_m": width, "temperature_K": temperature,
            "SHMOD": view["simulation"]["model_flags"]["SHMOD"],
            "reference_peak_A_per_m": reference_peak,
            "prediction_peak_A_per_m": prediction_peak,
            "source_base_capacity_A_per_m": density["source"],
            "drain_base_capacity_A_per_m": density["drain"],
            "reference_over_base_capacity": reference_peak / minimum,
            "prediction_over_base_capacity": prediction_peak / minimum,
            "required_NS_times_VSAT_at_temperature": reference_peak / Q,
        })
    rows.sort(key=lambda row: row["reference_over_base_capacity"], reverse=True)
    return {
        "status": "computed", "source": _MODEL + ": Access Region Non-linear Resistance Model",
        "formula": "q*hypmax(NS0ACC*(1-KNS0*(T/Tnom-1)),1,1e-3)*VSATACCS*(T/Tnom)^ATS",
        "K0ACCS": p["K0ACCS"], "K0ACCD": p["K0ACCD"],
        "base_is_lower_capacity_for_nonnegative_overdrive":
            p["K0ACCS"] >= 0 and p["K0ACCD"] >= 0,
        "scope": "Ambient-temperature, zero-overdrive intrinsic-current capacity per total width. "
                 "Positive K0*vgop raises capacity; SHMOD=1 does not fix Tdev to ambient. "
                 "Terminal Id also contains other branches. A low baseline alone is not a bottleneck proof.",
        "matched_views": len(rows), "views": rows[:limit],
    }


def _bias_corners(views: Sequence[dict]) -> list[dict]:
    points = []
    for view in views:
        family = view["family"]
        sim = view["simulation"]
        if family in ("id_vg", "ig_vg"):
            gates = [float(row[0]) for row in view["rows"]]
            drains = [float(c["parameter_value_raw"]) for c in view["curves"]
                      if c["role"] == "response"]
        elif family == "id_vd":
            gates = [float(c["parameter_value_raw"]) for c in view["curves"]
                     if c["role"] == "response"]
            drains = [float(row[0]) for row in view["rows"]]
        elif family.startswith("cv_"):
            gates = [float(sim["cv"]["Vgs_V"])]
            drains = [float(row[0]) for row in view["rows"]]
        else:
            continue
        d = sim["device"]
        for gate in sorted({min(gates), max(gates)}):
            for drain in sorted({min(drains), max(drains)}):
                points.append({
                    "view_id": view["id"], "auxiliary": view["auxiliary"],
                    "Vgs_V": gate, "Vds_V": drain,
                    "total_width_m": float(d["width_per_finger_m"]) * float(d["fingers"]),
                    "temperature_K": float(d["temperature_K"]),
                    "TRAPMOD": sim["model_flags"]["TRAPMOD"],
                    "SHMOD": sim["model_flags"]["SHMOD"],
                })
    return points


def _lexp(x: float) -> float:
    # asmhemt.va's clamped exponential, not an unbounded math.exp probe.
    if x > 80.0:
        return 5.540622384e34 * (1.0 + x - 80.0)
    if x < -80.0:
        return 1.804851387e-35
    return math.exp(x)


def access_resistance_intervals(
    views: Sequence[dict], p: Mapping[str, float], *, vgop_V: float = 0.0,
    temperature_offsets_K: Sequence[float] = (0.0,), margin_ohm: float = 0.0,
) -> dict:
    """Conditional RONTR1 upper/RONTR3 lower limits at actual bias corners.

    With positive source/access domains, dropping access resistance gives a
    sufficient contact-only test at each checked temperature. Including access
    at Ids=0 and the supplied vgop is a diagnostic approximation, not a guard.
    Neither version is a native operating-point or transient acceptance test.
    """
    if p["RDSMOD"] != 1 or any(p[f"FP{i}MOD"] != 0 for i in range(1, 5)):
        return {"status": "unsupported", "reason": "Requires RDSMOD=1 and FP1..4MOD=0"}
    if not math.isfinite(vgop_V) or vgop_V < 0 or not math.isfinite(margin_ohm) or margin_ohm < 0:
        raise ValueError("vgop_V and margin_ohm must be finite and nonnegative")
    if not temperature_offsets_K or any(not math.isfinite(x) for x in temperature_offsets_K):
        raise ValueError("Supply finite temperature offsets")
    if p["RTRAP1"] <= 0 or p["RTRAP2"] <= 0:
        return {"status": "unsupported", "reason": "DC trap states require positive RTRAP1/2"}
    points = _bias_corners(views)
    if not points:
        return {"status": "unavailable", "reason": "No DC/Ig/CV bias corners"}
    summaries = {}
    for include_access in (False, True):
        upper, lower = math.inf, -math.inf
        upper_point = lower_point = worst_point = None
        min_rs = min_rd = math.inf
        independent_valid = True
        for point in points:
            if point["TRAPMOD"] not in (0, 2):
                return {"status": "unsupported", "reason": "Only TRAPMOD=0/2 is covered"}
            for offset in temperature_offsets_K:
                width = point["total_width_m"]
                temperature = point["temperature_K"] + offset
                ratio = temperature / (p["TNOM"] + 273.15)
                if width <= 0 or ratio <= 0:
                    raise ValueError("Resistance diagnostics require positive width/temperature")
                rs = p["RSC"] * (1 + p["KRSC"] * (ratio - 1)) / width
                rd = p["RDC"] * (1 + p["KRDC"] * (ratio - 1)) / width
                if include_access:
                    for suffix, length, exponent in (("S", "LSG", "UTES"), ("D", "LDG", "UTED")):
                        charge = Q * _ns_at_temperature(p, suffix, ratio) * (1 + p[f"K0ACC{suffix}"] * vgop_V)
                        mobility = p[f"U0ACC{suffix}"] * ratio ** p[exponent]
                        if charge <= 0 or mobility <= 0:
                            return {"status": "unsupported", "reason": "Nonpositive access charge/mobility"}
                        resistance = p[length] / (width * charge * mobility)
                        if suffix == "S":
                            rs += resistance
                        else:
                            rd += resistance
                detail = {**point, "temperature_K": temperature, "source_ohm": rs,
                          "drain_before_trap_ohm": rd}
                if point["TRAPMOD"] == 2:
                    trap1 = p["RTRAP1"] * _lexp(-p["A1"] * point["Vgs_V"])
                    trap2 = p["RTRAP2"] * point["Vds_V"]
                    r1_upper = (rd + p["RONTR2"] * trap2 + p["RONTR3"] - margin_ohm) / trap1
                    r3_lower = margin_ohm - (rd - p["RONTR1"] * trap1 + p["RONTR2"] * trap2)
                    if r1_upper < upper:
                        upper, upper_point = r1_upper, detail
                    if r3_lower > lower:
                        lower, lower_point = r3_lower, detail
                    rd += -p["RONTR1"] * trap1 + p["RONTR2"] * trap2 + p["RONTR3"]
                else:
                    independent_valid &= rd > 0 and rd >= margin_ohm
                independent_valid &= rs > 0 and rs >= margin_ohm
                if min(rs, rd) < min(min_rs, min_rd):
                    worst_point = {**detail, "drain_ohm": rd}
                min_rs, min_rd = min(min_rs, rs), min(min_rd, rd)
        key = "zero_current_at_supplied_vgop" if include_access else "contact_only_sufficient"
        summaries[key] = {
            "RONTR1_upper": upper if math.isfinite(upper) else None,
            "RONTR1_limiting_point": upper_point,
            "RONTR3_lower_ohm": lower if math.isfinite(lower) else None,
            "RONTR3_limiting_point": lower_point,
            "boundary_is_open": margin_ohm == 0,
            "independent_source_and_trap0_constraints_satisfied": bool(independent_valid),
            "current_card_passes_checked_conditions": bool(
                min_rs > 0 and min_rd > 0 and min_rs >= margin_ohm and min_rd >= margin_ohm),
            "min_source_ohm": min_rs, "min_drain_ohm": min_rd, "worst_point": worst_point,
        }
    return {
        "status": "computed", "source": _MODEL + ": Trap Models; Access Region Non-linear Resistance Model",
        "formula": "Rdrain=RDC(T)/Wtot+Raccess-RONTR1*RTRAP1*lexp(-A1*Vgs)+RONTR2*RTRAP2*Vds+RONTR3",
        "bias_corner_count": len(points), "temperature_offsets_K": list(temperature_offsets_K),
        "vgop_V": vgop_V, "Ids_A_for_access": 0.0, "margin_ohm": margin_ohm,
        "scope": "DC-state bounds at listed temperatures/bias corners, FP disabled; "
                 "positive access-current domain assumed. Ambient is not self-heated Tdev. "
                 "A failed sufficient test is not proof of an invalid card. "
                 "Changing another parameter changes these intervals; native validation is required.",
        **summaries,
    }


def mechanism_activation(views: Sequence[dict], p: Mapping[str, float]) -> dict:
    modes = sorted({int(v["simulation"]["model_flags"]["TRAPMOD"]) for v in views})
    rows = []
    for name, amplitudes, shapes in (
        ("quantum_charge", ("ADOSI",), ("BDOSI", "QM0I")),
        ("depletion_charge", ("CJ0",), ("VBI", "MZ", "AJ", "DJ", "KTVBI")),
        ("drain_overlap_shape", ("CGDL",), ("VDSATCV",)),
        ("drain_fringe_charge", ("CFGD0", "CFGD", "KTCFGD"), ("CFGDSM",)),
        ("substrate_charge", ("CSUBSCALEI",), ()),
        ("source_access_gate_modulation", ("K0ACCS",), ()),
        ("drain_access_gate_modulation", ("K0ACCD",), ()),
        ("trap_network_1_output", ("RONTR1",), ("A1", "RTRAP1", "CTRAP1")),
        ("trap_network_2_output", ("VOFFTR", "RONTR2", "CDSCDTR", "ETA0TR"), ("RTRAP2", "CTRAP2")),
    ):
        values = {key: p[key] for key in amplitudes}
        mode_active = not name.startswith("trap_") or 2 in modes
        zero = all(value == 0 for value in values.values())
        rows.append({
            "mechanism": name, "amplitudes": values,
            "status": "mode_absent" if not mode_active else "zero_amplitude" if zero else "nonzero_response_unproven",
            "shape_parameters_screened_when_zero": list(shapes),
        })
    trap_scales = {name: 0.0 for name in ("RONTR1_ohm", "RONTR2_ohm", "VOFFTR_V", "CDSCDTR", "ETA0TR")}
    for point in _bias_corners(views):
        if point["TRAPMOD"] != 2:
            continue
        first = p["RTRAP1"] * _lexp(-p["A1"] * point["Vgs_V"])
        second = p["RTRAP2"] * point["Vds_V"]
        for name, value in (
            ("RONTR1_ohm", p["RONTR1"] * first), ("RONTR2_ohm", p["RONTR2"] * second),
            ("VOFFTR_V", p["VOFFTR"] * second), ("CDSCDTR", p["CDSCDTR"] * second),
            ("ETA0TR", p["ETA0TR"] * second),
        ):
            trap_scales[name] = max(trap_scales[name], abs(value))
    return {
        "source": _MODEL, "TRAPMOD_present": modes, "mechanisms": rows,
        "trap2_max_absolute_DC_couplings_at_bias_corners": trap_scales,
        "ADOSI_over_TBAR": p["ADOSI"] / p["TBAR"],
        "IMIN": p["IMIN"],
        "interpretation": "Zero amplitude can screen shape/time parameters. Nonzero is not evidence "
                          "of a measurable response; use the actual Jacobian or a finite candidate. "
                          "ADOSI is added to TBAR after division by 1+T0^BDOSI; derive its coordinate "
                          "scale from that equation, not the catalog's broad 0..10 window.",
    }


def low_current_errors(views: Sequence[dict], predictions: Mapping[str, Sequence],
                       *, limit: int = 12) -> dict:
    rows, clamped_views, clamped_points = [], [], []
    formal_view_count = sum(1 + (v["family"] == "id_vg") for v in views if not v["auxiliary"])
    for view in views:
        if view["family"] != "id_vg" or view["id"] not in predictions:
            continue
        ref, pred, columns = _matched_arrays(view, predictions[view["id"]])
        r, y = ref[:, columns], pred[:, columns]
        peak = float(np.max(np.abs(r)))
        mask = (r > LOG_FLOOR_A) & (r <= peak * LOW_CURRENT_PEAK_RATIO)
        log_r = np.asarray(transform_values(r.ravel().tolist(), "log10_floor")).reshape(r.shape)
        log_y = np.asarray(transform_values(y.ravel().tolist(), "log10_floor")).reshape(y.shape)
        delta = log_y - log_r
        # This diagnostic identifies the current card's clamped points. It
        # never removes points from either formal scoring view.
        clamped = (r > LOG_FLOOR_A) & (y <= LOG_FLOOR_A)
        if not view["auxiliary"] and clamped.any():
            full_reference = np.asarray(view["rows"], dtype=float)[:, columns]
            full_log = np.asarray(transform_values(full_reference.ravel().tolist(), "log10_floor"))
            scale = float(np.max(np.abs(full_log)))
            if scale == 0:
                raise ValueError(f"Zero log reference scale for {view['id']}")
            count = int(full_reference.size)
            clamped_sse = float(np.sum(delta[clamped] ** 2))
            observed_sse = float(np.sum(delta ** 2))
            bound = math.sqrt(clamped_sse / count) / scale
            clamped_views.append({
                "source_view_id": view["id"], "view_id": view["id"] + "::log10",
                "reference_point_count": count, "observed_point_count": int(r.size),
                "reference_log_max_abs": scale, "clamped_point_count": int(clamped.sum()),
                "log_view_rms_lower_bound_if_points_remain_clamped": bound,
                "fraction_of_observed_log_sse": clamped_sse / observed_sse,
            })
            for i, j in np.argwhere(clamped):
                gap = float(-delta[i, j])
                clamped_points.append({
                    "source_view_id": view["id"], "x": float(ref[i, 0]),
                    "response_column": columns[j], "reference_A": float(r[i, j]),
                    "prediction_A": float(y[i, j]), "floor_gap_decades": gap,
                    "fraction_of_observed_log_sse": gap ** 2 / observed_sse,
                    "single_point_log_view_rms_lower_bound": gap / (scale * math.sqrt(count)),
                })
        row = {
            "view_id": view["id"], "auxiliary": view["auxiliary"],
            "reference_low_current_points": int(mask.sum()), "response_points": int(r.size),
            "reference_nonpositive_points": int(np.count_nonzero(r <= 0)),
            "prediction_nonpositive_on_positive_reference": int(np.count_nonzero((r > 0) & (y <= 0))),
            "reference_peak_A": peak, "low_current_upper_A": peak * LOW_CURRENT_PEAK_RATIO,
            "log_RMSE_decades": float(np.sqrt(np.mean(delta[mask] ** 2))) if mask.any() else None,
            "signed_log_bias_decades": float(np.mean(delta[mask])) if mask.any() else None,
            "max_abs_log_error_decades": float(np.max(np.abs(delta[mask]))) if mask.any() else None,
        }
        rows.append(row)
    rows.sort(key=lambda row: (row["log_RMSE_decades"] is None, -(row["log_RMSE_decades"] or 0)))
    clamped_points.sort(key=lambda point: point["single_point_log_view_rms_lower_bound"], reverse=True)
    conditional_bound = (sum(v["log_view_rms_lower_bound_if_points_remain_clamped"]
                             for v in clamped_views) / formal_view_count if formal_view_count else None)
    return {
        "scope": "Diagnostic region only; does not redefine formal view scores.",
        "reference_mask": f"{LOG_FLOOR_A:g} < reference <= {LOW_CURRENT_PEAK_RATIO:g} * view MAXABS(reference)",
        "log_floor_A": LOG_FLOOR_A,
        "mask_depends_on_prediction": False, "matched_views": len(rows), "views": rows[:limit],
        "floor_clamping": {
            "scoring_profile": {"id": SCORING_PROFILE, "officially_verified": False,
                                "log_floor_A": LOG_FLOOR_A},
            "identified_points": "reference > log_floor_A and current prediction <= log_floor_A",
            "formal_scoring_view_count": formal_view_count,
            "formal_clamped_point_count": len(clamped_points),
            "formal_mean_lower_bound_if_points_remain_clamped": conditional_bound,
            "formal_mean_lower_bound_percent": conditional_bound * 100 if conditional_bound is not None else None,
            "condition": "Only if these identified predictions remain at/below the fixed floor; "
                         "all other errors, including linear-view errors and unobserved points, "
                         "are allowed to be zero. Not a model accuracy limit. The clamped log "
                         "term is flat but the corresponding linear residual can still vary.",
            "normalization": "Per-log-view full-reference sample count and MAXABS(log reference), "
                             "then divide the sum of view bounds by all formal scoring views.",
            "views": clamped_views, "points": clamped_points[:limit],
            "points_omitted": max(0, len(clamped_points) - limit),
        },
    }


def fit_progress(result: dict, *, limit: int = 8) -> dict:
    """Describe actual movement and finite differences, never a global optimum."""
    d = result.get("solver_diagnostics", {})
    if not d:
        return {"status": "unavailable", "reason": "No saved solver diagnostics"}
    changes = d.get("normalized_parameter_changes", {})
    moved = {name: float(value) for name, value in changes.items() if value != 0}
    columns = d.get("jacobian", {}).get("last_columns", {})
    norm = math.sqrt(d["initial_loss"]) if d.get("initial_loss", 0) > 0 else None
    ranked = [{"parameter": name, **values,
               "relative_to_initial_residual": values["residual_change_norm"] / norm if norm else None}
              for name, values in columns.items()]
    ranked.sort(key=lambda row: row["residual_change_norm"])
    role = d.get("best_evaluation_role")
    steps = {name: abs(float(columns[name]["signed_step"])) for name in changes
             if name in columns and math.isfinite(columns[name]["signed_step"])
             and columns[name]["signed_step"] != 0}
    movement_steps = {name: abs(float(changes[name])) / step for name, step in steps.items()}
    within_step = bool(moved) and all(
        name in movement_steps and movement_steps[name] <= 1 + 1e-6 for name in moved)
    all_changes_within_step = (all(value <= 1 + 1e-6 for value in movement_steps.values())
                               if changes and len(steps) == len(changes) else None)
    if d.get("derivative_failure"):
        status = "finite_difference_unavailable"
    elif not moved and role == "initial":
        status = "initial_preserved"
    elif role == "jacobian_probe":
        status = "best_is_jacobian_probe"
    elif d.get("best_loss_reduction", 0) > 0:
        status = "optimizer_improvement"
    else:
        status = "no_recorded_improvement"
    moved = dict(sorted(moved.items(), key=lambda item: abs(item[1]), reverse=True)[:limit])
    return {
        "status": status, "stop": result.get("stop"), "elapsed_s": result.get("elapsed_s"),
        "optimizer": d.get("optimizer"), "best_evaluation_role": role,
        "best_loss_reduction": d.get("best_loss_reduction"),
        "changed_parameter_count": sum(value != 0 for value in changes.values()),
        "unchanged_parameter_count": sum(value == 0 for value in changes.values()),
        "largest_normalized_parameter_changes": moved,
        "all_movement_within_one_last_difference_step": within_step,
        "max_movement_in_last_difference_steps": max(movement_steps.values(), default=None),
        "all_changes_within_last_difference_step": all_changes_within_step,
        "last_difference_step_coverage": {
            "parameters_with_recorded_change": len(changes),
            "parameters_with_valid_step": len(steps),
            "changed_parameters": sum(value != 0 for value in changes.values()),
            "changed_parameters_with_valid_step": sum(changes[name] != 0 for name in steps),
        },
        "parameters_without_last_difference_step": sorted(changes.keys() - steps.keys()),
        "strongest_columns": list(reversed(ranked[-min(4, limit):])),
        "weakest_columns": ranked[:min(4, limit)],
        "exact_zero_columns": [row["parameter"] for row in ranked if row["derivative_norm"] == 0],
        "small_relative_response_threshold": SMALL_RELATIVE_RESPONSE,
        "small_relative_response_columns": [
            row["parameter"] for row in ranked
            if row["relative_to_initial_residual"] is not None
            and row["relative_to_initial_residual"] < SMALL_RELATIVE_RESPONSE],
        "jacobian_counts": {k: v for k, v in d.get("jacobian", {}).items() if k != "last_columns"},
        "candidate_evaluations": d.get("candidate_evaluations"),
        "interpretation": "A small relative response is a scale diagnostic, not a measured noise floor. "
                          "Movement ratios cover parameters with finite nonzero saved steps; "
                          "an optimizer best can still move less than one difference step. "
                          "A probe best does not establish how far optimizer iterations progressed, "
                          "and xtol does not establish a model accuracy limit.",
    }


def calibration_diagnostics(
    manifest: dict, parameters: Mapping[str, float], predictions: Mapping[str, Sequence],
    *, fit_result: dict | None = None, limit: int = 12,
) -> dict:
    """Return offline mechanism/capacity/progress evidence for a complete card."""
    if not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer")
    views = manifest["views"]
    result = {
        "access_capacity": access_capacity(views, parameters, predictions, limit=limit),
        "access_resistance": access_resistance_intervals(views, parameters),
        "mechanism_activation": mechanism_activation(views, parameters),
        "low_current": low_current_errors(views, predictions, limit=limit),
    }
    if fit_result is not None:
        result["fit_progress"] = fit_progress(fit_result)
    return result
