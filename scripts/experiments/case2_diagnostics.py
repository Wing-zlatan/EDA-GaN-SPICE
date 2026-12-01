"""Read saved responses without simulation or changes to the formal objective.

The public ``analyze(manifest, predictions, card=None)`` entry point accepts the
same view-ID mapping as metrics. ``load_responses`` also reads native or
ngspice archives through their saved index/request, never current manifest order.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
import math
from pathlib import Path
import re

import numpy as np

_MODEL_SOURCE = Path(__file__).resolve().parents[2] / "nano31/models/asmhemt_101_0/asmhemt.va"


def load_responses(manifest: dict, path: Path, index_path: Path | None = None) -> dict:
    """Bind an archive using source view IDs; missing/ambiguous identities fail."""
    ids = [view["id"] for view in manifest["views"]]
    with np.load(path, allow_pickle=False) as archive:
        if index_path is None and all(name in archive.files for name in ids):
            return {name: archive[name].copy() for name in ids}
        if index_path is None:
            index_path = next((candidate for candidate in (
                path.parent / "response-index.json", path.parent / "request.json"
            ) if candidate.is_file()), None)
        if index_path is None:
            raise ValueError("Anonymous NPZ arrays require their saved response-index or request")
        index = json.loads(index_path.read_text(encoding="utf-8"))
        if isinstance(index, list):
            pairs = [(entry["view_id"], entry["key"]) for entry in index]
        elif isinstance(index, dict) and isinstance(index.get("views"), list):
            pairs = [(entry["id"], f"view{number}")
                     for number, entry in enumerate(index["views"])]
        else:
            raise ValueError("Unsupported saved response index")
        names, keys = [pair[0] for pair in pairs], [pair[1] for pair in pairs]
        if len(set(names)) != len(names) or len(set(keys)) != len(keys):
            raise ValueError("Duplicate source view ID or array key in response index")
        mapping = dict(pairs)
        if set(ids) - mapping.keys() or any(mapping[name] not in archive.files for name in ids):
            raise ValueError("Saved response index does not cover the requested views")
        return {name: archive[mapping[name]].copy() for name in ids}


def _context(view: dict) -> dict:
    simulation = view.get("simulation", {})
    return {"view_id": view["id"], "family": view["family"],
            "device": simulation.get("device", {}),
            "conditions": simulation.get("conditions_raw_numeric", {}),
            "model_flags": simulation.get("model_flags", {})}


def _rf_matrix(view: dict, rows: np.ndarray) -> np.ndarray:
    pairs = view.get("simulation", {}).get("sparameters", {}).get("complex_column_pairs")
    if pairs is None:
        columns = {curve["name"].lower(): curve["column_index"]
                   for curve in view["curves"] if curve["role"] == "response"}
        try:
            pairs = {name: [columns[name + "r"], columns[name + "i"]]
                     for name in ("s11", "s12", "s21", "s22")}
        except KeyError as error:
            raise ValueError(
                f"{view['id']}: explicit S real/imaginary columns are required"
            ) from error
    if set(pairs) != {"s11", "s12", "s21", "s22"}:
        raise ValueError(f"{view['id']}: incomplete complex S-column mapping")
    used = [column for pair in pairs.values() for column in pair]
    responses = {curve["column_index"] for curve in view["curves"]
                 if curve["role"] == "response"}
    if len(used) != 8 or len(set(used)) != 8 or set(used) != responses:
        raise ValueError(f"{view['id']}: S-column mapping must identify eight response columns")
    result = np.empty((len(rows), 2, 2), dtype=complex)
    for name, (real, imag) in pairs.items():
        result[:, int(name[1]) - 1, int(name[2]) - 1] = rows[:, real] + 1j * rows[:, imag]
    return result


def _z_samples(s: np.ndarray, impedance: float, condition_limit: float) -> tuple:
    values, conditions, valid = [], [], []
    identity = np.eye(2)
    for matrix in s:
        denominator = identity - matrix
        condition = float(np.linalg.cond(denominator))
        conditions.append(condition if math.isfinite(condition) else None)
        accepted = math.isfinite(condition) and condition <= condition_limit
        value = None
        if accepted:
            try:
                value = impedance * np.linalg.solve(denominator.T, (identity + matrix).T).T
                accepted = bool(np.isfinite(value).all())
            except np.linalg.LinAlgError:
                accepted = False
        values.append(value if accepted else np.zeros((2, 2), dtype=complex))
        valid.append(accepted)
    return np.asarray(values), conditions, np.asarray(valid)


def rf_residuals(manifest: dict, predictions: Mapping, *, condition_limit: float = 1e12) -> dict:
    """Report Z residual trends; these diagnostics do not identify unique circuit elements."""
    if not math.isfinite(condition_limit) or condition_limit <= 1:
        raise ValueError("condition_limit must be finite and greater than one")
    entries, groups = [], {}
    protocol = manifest.get("task", {}).get("protocol", {})
    for view in manifest["views"]:
        if view["auxiliary"] or view["family"] != "sparameters":
            continue
        settings = view["simulation"].get("sparameters", {})
        impedance = settings.get("task_reference_impedance_ohm",
                                 settings.get("reference_impedance_ohm",
                                              protocol.get("rf_reference_impedance_ohm")))
        if impedance is None or not math.isfinite(float(impedance)) or float(impedance) <= 0:
            raise ValueError(f"{view['id']}: a positive real reference impedance is required")
        impedance = float(impedance)
        ports = settings.get("task_port_order", protocol.get("rf_port_order"))
        reference = np.asarray(view["rows"], float)
        predicted = np.asarray(predictions[view["id"]], float)
        frequency = reference[:, 0]
        unit = view["simulation"].get("axis", {}).get("unit")
        if unit is not None and unit != "Hz":
            raise ValueError(f"{view['id']}: RF frequency unit must be Hz")
        if np.any(frequency <= 0):
            raise ValueError(f"{view['id']}: RF diagnostic requires positive frequencies in Hz")
        rz, rc, rv = _z_samples(_rf_matrix(view, reference), impedance, condition_limit)
        pz, pc, pv = _z_samples(_rf_matrix(view, predicted), impedance, condition_limit)
        valid = rv & pv
        delta, omega = (pz - rz)[valid], 2 * np.pi * frequency[valid]
        components = {}
        for row in range(2):
            for column in range(2):
                name = f"z{row + 1}{column + 1}"
                if not len(delta):
                    components[name] = None
                    continue
                real, imag = delta[:, row, column].real, delta[:, row, column].imag
                samples = np.unique(np.linspace(0, len(omega) - 1, min(5, len(omega))).astype(int))
                fit = None
                if len(omega) > 1 and np.ptp(omega) > 0:
                    centered = omega - omega.mean()
                    slope = float(centered @ (imag - imag.mean()) / (centered @ centered))
                    intercept = float(imag.mean() - slope * omega.mean())
                    fit_error = imag - slope * omega - intercept
                    fit = {"slope_H": slope, "intercept_ohm": intercept,
                           "rmse_ohm": float(np.sqrt(np.mean(fit_error ** 2)))}
                components[name] = {
                    "real_delta_mean_ohm": float(real.mean()),
                    "real_delta_rms_ohm": float(np.sqrt(np.mean(real ** 2))),
                    "imag_delta_rms_ohm": float(np.sqrt(np.mean(imag ** 2))),
                    "imag_delta_over_omega_median_H": float(np.median(imag / omega)),
                    "imag_delta_vs_omega_fit": fit,
                    "trace_samples": [{"frequency_Hz": float(frequency[valid][i]),
                                       "real_delta_ohm": float(real[i]),
                                       "imag_delta_ohm": float(imag[i])} for i in samples],
                }
        context = _context(view)
        entry = {**context, "reference_impedance_ohm": impedance, "port_order": ports,
                 "sample_count": len(frequency), "usable_z_samples": int(valid.sum()),
                 "unusable_z_samples": [{"row_index": int(i), "frequency_Hz": float(frequency[i]),
                                          "reference_condition": rc[i],
                                          "prediction_condition": pc[i]}
                                         for i in np.flatnonzero(~valid)],
                 "components": components}
        entries.append(entry)
        group_key = json.dumps({"device": context["device"], "flags": context["model_flags"],
                                "ports": ports, "impedance": impedance}, sort_keys=True)
        groups.setdefault(group_key, []).append(entry)
    across_bias = []
    for compatible in groups.values():
        if len(compatible) < 2:
            continue
        comparisons = {}
        for name in ("z11", "z12", "z21", "z22"):
            slopes = [(entry["view_id"], entry["components"][name]["imag_delta_vs_omega_fit"])
                      for entry in compatible if entry["components"][name] is not None]
            slopes = [(name_, fit["slope_H"]) for name_, fit in slopes if fit is not None]
            comparisons[name] = {"slopes_H_by_view": dict(slopes),
                                  "same_nonzero_sign": (len(slopes) > 1 and (
                                      all(value > 0 for _, value in slopes)
                                      or all(value < 0 for _, value in slopes)))}
        across_bias.append({"view_ids": [entry["view_id"] for entry in compatible],
                            "components": comparisons})
    return {"formula": "Z = Z0 * (I + S) * inverse(I - S); delta = prediction - reference",
            "condition_limit": condition_limit, "views": entries, "across_bias": across_bias,
            "interpretation": (
                "Frequency-linear imaginary residuals are mechanism evidence, not fitted Lg/Ld/Ls. "
                "Different biases may span different frequency ranges; inspect per-view samples. "
                "Fits use all usable samples; traces show up to five original rows. "
                "Unusable Z samples are explicitly listed; "
                "all original S samples remain in formal scoring.")}


def _bias_samples(view: dict) -> list[float]:
    simulation = view.get("simulation", {})
    axis = simulation.get("axis", {}).get("name", view.get("raw", {}).get("axis_name", "")).lower()
    if axis == "vds":
        return [-float(row[0]) for row in view["rows"]]
    values = [float(curve["parameter_value_raw"]) for curve in view["curves"]
              if curve["role"] == "response" and curve["parameter_name_raw"].lower() == "vds"]
    if values:
        return [-value for value in values]
    conditions = {key.lower(): value for key, value in
                  simulation.get("conditions_raw_numeric", {}).items()}
    if "vds" in conditions:
        return [-float(conditions["vds"])]
    if "vd" in conditions and "vs" in conditions:
        return [float(conditions["vs"]) - float(conditions["vd"])]
    return []


def junction_conditioning(
    manifest: dict, card: dict | None, *, source_path: Path | None = None,
) -> dict:
    """Inspect actual depletion-charge equations at ambient-temperature bias proxies.

    This is an algebra/conditioning check, not a replacement for the model's
    solved internal temperature or a prediction of its complete capacitance.
    """
    if card is None:
        return {"status": "unavailable", "reason": "No current card supplied"}
    values = card.get("parameters", card)
    required = {"CJ0", "VBI", "KTVBI", "MZ", "AJ", "DJ", "TNOM"}
    if required - values.keys():
        return {"status": "unavailable", "missing_parameters": sorted(required - values.keys())}
    values = {name: float(values[name]) for name in required}
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError("Junction diagnostic parameters must be finite")
    source_path = Path(source_path) if source_path is not None else _MODEL_SOURCE
    lines = source_path.read_text(encoding="utf-8").splitlines()
    anchors = ["t0 = (vbi - (Tdev/Tnom - 1.0)*ktvbi)*(1.0-lexp(-ln(aj)/mz));",
               "t1 = (t0-V(s,d))/Vth;", "t2 = sqrt(dj*t1*t1+ 1.92);",
               "t3 = (t1+t2)*0.5;", "t4 = t0-Vth*t3;", "t6 = ln(1.0-t4/vbi);",
               "t8 = cj0*(vbi - (Tdev/Tnom - 1.0)*ktvbi)*(1.0-lexp(t6*(1.0-mz)))/(1.0-mz);",
               "Qdep = t8+aj*cj0*(V(s,d)-t4);", "Tdev = $temperature + Temp(rth);",
               "lexp = `MAX_EXPL * (1.0+(x)-`EXPL_THRESHOLD);", "lexp = `MIN_EXPL;"]
    evidence = [{"line": i, "text": line.strip()} for i, line in enumerate(lines, 1)
                if any(anchor in line for anchor in anchors)]
    if any(not any(anchor in line for line in lines) for anchor in anchors):
        raise ValueError(
            "Model source differs from the depletion equations supported by this diagnostic")
    constants = {}
    for name in ("EXPL_THRESHOLD", "MAX_EXPL", "MIN_EXPL", "KboQ"):
        match = re.search(r"`define\s+" + name + r"\s+([0-9.eE+-]+)", "\n".join(lines))
        if match is None:
            raise ValueError("Missing model constant: " + name)
        constants[name] = float(match.group(1))

    def lexp(value):
        if value > constants["EXPL_THRESHOLD"]:
            return constants["MAX_EXPL"] * (1 + value - constants["EXPL_THRESHOLD"])
        if value < -constants["EXPL_THRESHOLD"]:
            return constants["MIN_EXPL"]
        return math.exp(value)
    hazards = []
    if values["AJ"] <= 0:
        hazards.append("ln(AJ) is undefined at AJ <= 0 in the source intermediate")
    if values["VBI"] <= 0 or not 0 < values["MZ"] < 1 or values["DJ"] < 0:
        hazards.append("VBI, MZ or DJ is outside the supported equation domain")
    if values["TNOM"] + 273.15 <= 0:
        hazards.append("Nominal absolute temperature must be positive")
    result = {"source_path": str(source_path), "source_evidence": evidence, "parameters": values,
              "amplitude_active": values["CJ0"] != 0, "hazards": hazards,
              "interpretation": (
                  "Ambient-temperature algebra only: Tdev includes solved self heating in the model. "
                  "Cancellation is a numerical warning, "
                  "not proof that it caused the saved residual. "
                  "CJ0=0 does not remove the source's earlier ln/division intermediates.")}
    if hazards:
        return {**result, "status": "invalid_intermediate_domain", "bias_proxies": []}
    proxies, skipped, seen = [], [], set()
    for view in manifest["views"]:
        if view["auxiliary"]:
            continue
        device = view.get("simulation", {}).get("device", {})
        temperature = device.get("temperature_K")
        if temperature is None and device.get("temperature_C") is not None:
            temperature = float(device["temperature_C"]) + 273.15
        biases = _bias_samples(view)
        if temperature is None or not biases:
            skipped.append(view["id"])
            continue
        for vsd in biases:
            key = float(temperature), vsd
            if key in seen:
                continue
            seen.add(key)
            vth = constants["KboQ"] * key[0]
            if vth <= 0:
                raise ValueError("Device absolute temperature must be positive")
            temperature_ratio = key[0] / (values["TNOM"] + 273.15)
            effective_vbi = values["VBI"] - (temperature_ratio - 1) * values["KTVBI"]
            t0 = effective_vbi * (1 - lexp(-math.log(values["AJ"]) / values["MZ"]))
            t1 = (t0 - vsd) / vth
            t2 = math.sqrt(values["DJ"] * t1 * t1 + 1.92)
            t3 = (t1 + t2) * .5
            stable = (((values["DJ"] - 1) * t1 * t1 + 1.92) / (2 * (t2 - t1))
                      if t1 < 0 else t3)
            cancellation = ((abs(t1) + abs(t2)) / abs(t1 + t2) if t1 + t2 else None)
            log_argument = 1 - (t0 - vth * t3) / values["VBI"]
            proxy = {"view_id": view["id"], "ambient_temperature_K": key[0], "Vsd_V": vsd,
                     "effective_vbi_V": effective_vbi, "t0_V": t0,
                     "t3_direct": t3, "t3_rationalized": stable,
                     "t3_cancellation_condition": cancellation,
                     "t3_sum_rounded_to_zero": t1 + t2 == 0,
                     "t3_relative_disagreement": abs(t3 - stable) / abs(stable) if stable else 0.,
                     "log_argument": log_argument, "log_domain_valid": log_argument > 0}
            nonfinite = [name for name, value in proxy.items()
                         if isinstance(value, float) and not math.isfinite(value)]
            for name in nonfinite:
                proxy[name] = None
            proxy["nonfinite_intermediates"] = nonfinite
            proxies.append(proxy)
    proxies.sort(key=lambda row: (bool(row["nonfinite_intermediates"]),
                                  row["t3_sum_rounded_to_zero"],
                                  row["t3_cancellation_condition"] or 0), reverse=True)
    return {**result, "status": "evaluated", "bias_proxy_count": len(proxies),
            "bias_proxies": proxies[:8], "unresolved_bias_views": skipped,
            "rationalization": (
                "For t1<0, (t1+t2)/2 = ((DJ-1)*t1^2+1.92)/(2*(t2-t1)); diagnostic only")}


def score_diagnostics(report: dict, *, limit: int = 8) -> dict:
    """Summarize an existing formal score; curve-normalized errors remain diagnostic."""
    if limit < 1:
        raise ValueError("limit must be positive")
    formal = [view for view in report["per_view"] if not view["auxiliary"]]
    if not formal:
        raise ValueError("Diagnostics require at least one formal scoring view")
    mean = report["scored"]["mean_rms_maxy"]
    domains = []
    for name in sorted({view["domain"] for view in formal}):
        selected = [view for view in formal if view["domain"] == name]
        contribution = math.fsum(view["rms_maxy"] for view in selected) / len(formal)
        domains.append({"domain": name, "view_count": len(selected),
                        "mean_rms_maxy":
                        math.fsum(view["rms_maxy"] for view in selected) / len(selected),
                        "contribution_to_mean": contribution,
                        "fraction_of_total_mean": contribution / mean if mean else 0.})
    domains.sort(key=lambda row: row["contribution_to_mean"], reverse=True)
    by_id = {view["view_id"]: view for view in formal}
    curves = [{**curve, "reference_peak_fraction_of_view":
               curve["reference_max_abs"] / by_id[curve["view_id"]]["reference_max_abs"]}
              for curve in report["per_curve"]
              if not curve["auxiliary"] and curve["transform"] == "linear"]
    weak = sorted(curves, key=lambda curve: (
        curve["reference_peak_fraction_of_view"], curve["curve_id"]))
    worst = sorted((curve for curve in curves if curve["rms_maxy"] is not None),
                   key=lambda curve: curve["rms_maxy"], reverse=True)
    return {"domain_contributions": domains,
            "curve_diagnostics": {"not_formal_objective": True,
                                  "weakest_reference_curves": weak[:limit],
                                  "worst_defined_curve_rms": worst[:limit]}}


def analyze(manifest: dict, predictions: Mapping, card: dict | None = None, *,
            limit: int = 8, condition_limit: float = 1e12, source_path: Path | None = None) -> dict:
    """Return formal mean contributions and separate curve/RF/source diagnostics."""
    from metrics import score
    report = score(manifest, predictions)
    summaries = score_diagnostics(report, limit=limit)
    by_id = {view["view_id"]: view for view in report["per_view"] if not view["auxiliary"]}
    cv = []
    for view in manifest["views"]:
        if view["auxiliary"] or not view["family"].startswith("cv_"):
            continue
        columns = [curve["column_index"] for curve in view["curves"] if curve["role"] == "response"]
        ref = np.asarray(view["rows"], float)[:, columns]
        pred = np.asarray(predictions[view["id"]], float)[:, columns]
        scale = by_id[view["id"]]["reference_max_abs"]
        cv.append({**_context(view), "rms_maxy": by_id[view["id"]]["rms_maxy"],
                   "max_abs_residual_over_view_peak": float(np.max(np.abs(pred - ref)) / scale),
                   "reference_total_variation_over_view_peak":
                   float(np.sum(np.abs(np.diff(ref, axis=0))) / scale),
                   "prediction_total_variation_over_view_peak":
                   float(np.sum(np.abs(np.diff(pred, axis=0))) / scale),
                   "max_adjacent_residual_change_over_view_peak":
                   (float(np.max(np.abs(np.diff(pred - ref, axis=0))) / scale)
                    if len(ref) > 1 else 0.)})
    return {"metric_version": report["metric_version"], "formal_score": report["scored"],
            "max_view": report["max_view"], "max_point": report["max_point"],
            **summaries,
            "rf": rf_residuals(manifest, predictions, condition_limit=condition_limit),
            "cv_response_diagnostics": cv,
            "junction_conditioning": junction_conditioning(manifest, card, source_path=source_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--response-index", type=Path)
    parser.add_argument("--card", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--condition-limit", type=float, default=1e12)
    args = parser.parse_args()
    from task_profile import resolve_task
    manifest = resolve_task(json.loads(args.manifest.read_text(encoding="utf-8")))
    card = json.loads(args.card.read_text(encoding="utf-8")) if args.card else None
    predictions = load_responses(manifest, args.responses, args.response_index)
    result = analyze(manifest, predictions, card, limit=args.limit,
                     condition_limit=args.condition_limit)
    result["inputs"] = {"manifest": str(args.manifest), "responses": str(args.responses),
                        "card": str(args.card) if args.card else None}
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
