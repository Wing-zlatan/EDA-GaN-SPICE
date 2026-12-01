"""Derive local charge-shape hypotheses from current CV data and saved responses.

This reads no historical card, generates no experiment initial card and runs no
simulator. Outputs are partial overrides for explicitly chosen current parents.
They require a real same-core test and a coupled full-objective fit to accept.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
import math
from pathlib import Path

import numpy as np


def _curve_data(view: dict, predictions: Mapping[str, np.ndarray] | None):
    reference = np.asarray(view["rows"], dtype=float)
    if reference.ndim != 2 or len(reference) < 5 or not np.isfinite(reference).all():
        raise ValueError(f"{view['id']}: at least five finite CV rows are required")
    predicted = None
    if predictions is not None:
        if view["id"] not in predictions:
            raise ValueError(f"{view['id']}: missing saved CV response")
        predicted = np.asarray(predictions[view["id"]], dtype=float)
        if (predicted.shape != reference.shape or not np.isfinite(predicted).all()
                or not np.array_equal(reference[:, 0], predicted[:, 0])):
            raise ValueError(f"{view['id']}: saved CV shape or bias grid differs")
    x, inverse = np.unique(reference[:, 0], return_inverse=True)
    if len(x) < 5:
        raise ValueError(f"{view['id']}: at least five distinct biases are required")
    count = np.bincount(inverse)
    for curve in view["curves"]:
        if curve.get("role") != "response":
            continue
        column = curve["column_index"]
        if curve.get("unit_inferred") != "F":
            raise ValueError(f"{view['id']}: charge hypotheses require capacitance in F")
        y = np.bincount(inverse, weights=reference[:, column]) / count
        p = (np.bincount(inverse, weights=predicted[:, column]) / count
             if predicted is not None else None)
        yield curve, x, y, p


def _shape(x: np.ndarray, values: np.ndarray, reference: np.ndarray) -> dict:
    variation = np.abs(np.diff(values))
    scale = max(float(np.max(np.abs(reference))), float(np.max(np.abs(values))))
    if float(variation.sum()) <= 32 * np.finfo(float).eps * scale:
        return {"status": "no_resolved_shape_variation"}
    positions = (x[:-1] + x[1:]) / 2.0
    cumulative = (np.cumsum(variation) - variation / 2.0) / variation.sum()
    lower, center, upper = np.interp([0.25, 0.5, 0.75], cumulative, positions)
    width = max(float(upper - lower), float(np.min(np.diff(x))))
    crossings = []
    for index in np.flatnonzero(values[:-1] * values[1:] < 0):
        crossings.append(float(x[index] - values[index] * (x[index + 1] - x[index]) /
                               (values[index + 1] - values[index])))
    return {
        "status": "resolved_shape_variation",
        "variation_quartiles_V": [float(lower), float(center), float(upper)],
        "variation_width_V": width, "measured_span_V": float(x[-1] - x[0]),
        "signed_zero_crossings_V": crossings,
        "capacitance_span_F": float(np.quantile(values, 0.9) - np.quantile(values, 0.1)),
    }


def analyze_charge_hypotheses(manifest: dict, parameters: Mapping[str, float],
                              predictions: Mapping[str, np.ndarray] | None = None) -> dict:
    """Return data-derived partial hypotheses, their scope and counterevidence."""
    views, hypotheses = [], []
    for view in manifest["views"]:
        if view.get("auxiliary", False) or view["family"] not in {"cv_cgs", "cv_cds"}:
            continue
        axis = view.get("simulation", {}).get("axis", {})
        if str(axis.get("name", "")).lower() != "vds":
            continue
        if axis.get("unit") != "V":
            raise ValueError(f"{view['id']}: drain-bias axis must use V")
        for curve, x, reference, predicted in _curve_data(view, predictions):
            values = reference - predicted if predicted is not None else reference
            feature = _shape(x, values, reference)
            evidence = {
                "view_id": view["id"], "curve_id": curve.get("id", curve["name"]),
                "family": view["family"],
                "source": "reference_minus_prediction" if predicted is not None else "reference",
                "features": feature,
            }
            views.append(evidence)
            if feature["status"] != "resolved_shape_variation":
                continue
            if view["family"] == "cv_cgs":
                required = {"CFGD", "CFGD0", "CFGDSM"}
                if not required <= parameters.keys():
                    evidence["mapping_status"] = "fringe_parameters_not_in_current_model"
                    continue
                amplitude = float(parameters["CFGD"])
                if not math.isfinite(amplitude) or amplitude < 0:
                    raise ValueError("Current CFGD must be finite and nonnegative")
                activated = amplitude == 0.0
                if activated:
                    amplitude = feature["capacitance_span_F"]
                if amplitude <= 0:
                    continue
                width = feature["variation_width_V"]
                lower, center, upper = feature["variation_quartiles_V"]
                locations = [(center, width, "variation_median")]
                if feature["signed_zero_crossings_V"]:
                    crossing = min(feature["signed_zero_crossings_V"], key=lambda value: abs(value - center))
                    locations.append((crossing, width, "residual_zero_crossing"))
                locations.extend((value, feature["measured_span_V"], label)
                                 for value, label in ((lower, "lower_variation_quartile"),
                                                      (upper, "upper_variation_quartile")))
                seen = set()
                for knee, transition_width, basis in locations:
                    if knee <= 0 or (knee, transition_width) in seen:
                        continue
                    seen.add((knee, transition_width))
                    hypotheses.append({
                        "method": "fringe_shape", "view_id": view["id"],
                        "curve_id": evidence["curve_id"], "feature_basis": basis,
                        "knee_V": knee, "width_V": transition_width,
                        "overrides": {"CFGD": amplitude, "CFGD0": amplitude * knee + 1e-25,
                                      "CFGDSM": (amplitude * transition_width) ** 2},
                        "amplitude_source": "current_CV_variation" if activated else "current_parent_CFGD",
                        "expected": "Move or broaden the drain-bias charge transition; compare Cgs, Cgd, Cds and complex S together.",
                        "refutation": "Actual response does not move the expected transition, or full formal cost rejects this working hypothesis.",
                    })
            else:
                cv = view["simulation"].get("cv", {})
                gate = cv.get("Vgs_V", curve.get("parameter_value_raw"))
                if (cv.get("task_definition") != "meqlab_pei_mosfet_terminal_cv_v1"
                        or gate is None or not math.isfinite(float(gate)) or float(gate) >= 0
                        or "VDSATCV" not in parameters):
                    evidence["mapping_status"] = "turnover_requires_declared_source_drive_and_negative_gate_bias"
                    continue
                index = int(np.argmin(reference))
                if index in {0, len(x) - 1} or x[index] <= 0:
                    evidence["mapping_status"] = "no_interior_positive_drain_bias_minimum"
                    continue
                evidence["reference_minimum_V"] = float(x[index])
                for position in (index - 1, index, index + 1):
                    bias = float(x[position])
                    if bias <= 0:
                        continue
                    knee = math.sqrt(2 * bias ** 2 - 3 * float(gate) * bias)
                    hypotheses.append({
                        "method": "drain_charge_turnover", "view_id": view["id"],
                        "curve_id": evidence["curve_id"], "reference_minimum_bracket_V": bias,
                        "overrides": {"VDSATCV": knee},
                        "expected": "Move the source-driven Cds overlap-charge turnover toward the observed interior minimum.",
                        "refutation": "Other charge branches dominate the minimum, or actual full-view response rejects the inferred scale; test coupled charge directions before rejecting the mechanism.",
                    })
    return {
        "schema_version": 1, "status": "ok" if views else "no_applicable_cv_views",
        "views": views, "hypotheses": hypotheses,
        "equations": {
            "fringe": "At nominal temperature: qfr=hypmax(CFGD0-CFGD*Vds,1e-25,CFGDSM); knee=(CFGD0-1e-25)/CFGD; width=sqrt(CFGDSM)/CFGD.",
            "drain_charge": "VdseffCV=Vds*a/sqrt(Vds^2+a^2), a=VDSATCV. Under source-driven CV, the isolated overlap-charge minimum satisfies a^2=2*Vds^2-3*Vgs*Vds.",
        },
        "limitations": [
            "These partial overrides are local working hypotheses, not an initial card, fitted solution or candidate score.",
            "Intrinsic charge, temperature, traps and the external bulk connection can shift the observed feature; validate the full circuit.",
            "Fringe mappings use the nominal CFGD coefficient. Temperature-dependent KTCFGD and self-heating require actual response validation.",
            "A single-coordinate failure does not refute a coupled charge explanation. Preserve formal best and choose an evidence-supported joint group and bounds.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--card", type=Path, required=True, help="Current task candidate, not a historical answer")
    parser.add_argument("--responses", type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    card = json.loads(args.card.read_text())
    predictions = None
    if args.responses:
        with np.load(args.responses, allow_pickle=False) as saved:
            predictions = {name: saved[name].copy() for name in saved.files}
    report = analyze_charge_hypotheses(manifest, card.get("parameters", card), predictions)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
