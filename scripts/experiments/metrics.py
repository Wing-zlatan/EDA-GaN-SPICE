"""Task-selected graph-level RMS-MAXY and the matching least-squares residual.

Each PMS header supplies a linear view. The Case1 and opt-in Case2 log profiles
add one independent log10-current view for each Id-Vg header, pooling the same
response samples after applying
a fixed current floor to both reference and prediction. Average view scores
equally; formal and auxiliary views are separate groups. The task scoring profile
selects the log views. Pulse scoring uses response columns; source voltages define
the excitation. Per-curve diagnostic errors are undefined for an all-zero
reference curve.
The source-header profile adds no derived views and pools all RF response columns
under the same header denominator, like every other multi-response header.

Predictions map view IDs to full matrices, including the x and excitation
columns. Scoring validates matrix shapes, finite values, matching axes and
a defined reference scale, then evaluates the original sample grid.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
import math
from numbers import Real
from typing import NotRequired, TypedDict

__all__ = [
    "score", "residuals", "residual_size", "pooled_view_rms", "transform_values",
    "scoring_view_metadata", "scoring_profile",
    "SCORING_PROFILE", "SOURCE_HEADERS_PROFILE", "SOURCE_HEADERS_IDVG_LOG_PROFILE", "LOG_FLOOR_A",
]

AGGREGATION = "equal_view_pooled_rms"
SCORING_PROFILE = "case1_linear_idvg_log_floor_1e-12_v1"
SOURCE_HEADERS_PROFILE = "source_headers_rms_maxy_v1"
SOURCE_HEADERS_IDVG_LOG_PROFILE = "source_headers_idvg_log_floor_1e-12_v1"
LOG_FLOOR_A = 1e-12
DEFINITION = (
    "mean_over_views(sqrt(sum_over_response_samples((prediction-reference)^2)"
    "/response_sample_count)/max_over_response_samples(abs(reference)))"
)
AXIS_RTOL = 5e-7
AXIS_ATOL = 1e-12


class Curve(TypedDict):
    id: str
    column_index: int
    name: str
    parameter_name_raw: str
    parameter_value_raw: float
    role: str


class View(TypedDict):
    id: str
    family: str
    auxiliary: bool
    curves: list[Curve]
    rows: Sequence[Sequence[float]]
    source_view_id: NotRequired[str]
    source_family: NotRequired[str]
    transform: NotRequired[str]
    floor_counts: NotRequired[dict[str, int]]


class TaskScoring(TypedDict):
    scoring_profile: str


class Manifest(TypedDict):
    views: list[View]
    task: NotRequired[TaskScoring]


class ScoringViewMetadata(TypedDict):
    id: str
    family: str
    auxiliary: bool
    source_view_id: str
    source_family: str
    transform: str


Predictions = Mapping[str, Sequence[Sequence[float]]]
ViewSelection = Manifest | Sequence[View]
CurveValues = tuple[Curve, list[float], list[float]]


def scoring_profile(source: ViewSelection, profile: str | None = None) -> str:
    """Resolve a declared task profile; unannotated inputs retain the Case1 contract."""
    task = source.get("task", {}) if isinstance(source, Mapping) else {}
    if not isinstance(task, Mapping):
        raise ValueError("manifest.task must be an object")
    declared = task.get("scoring_profile")
    if declared is not None and profile is not None and declared != profile:
        raise ValueError("Explicit scoring profile conflicts with manifest.task.scoring_profile")
    resolved = declared if declared is not None else profile
    if resolved is None:
        resolved = SCORING_PROFILE
    if resolved not in (SCORING_PROFILE, SOURCE_HEADERS_PROFILE, SOURCE_HEADERS_IDVG_LOG_PROFILE):
        raise ValueError(f"Unknown scoring profile: {resolved!r}")
    return resolved


def _selected_views(source: ViewSelection) -> list[View]:
    views = list(source["views"] if isinstance(source, Mapping) else source)
    if not views:
        raise ValueError("No views selected")
    ids = [view["id"] for view in views]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate selected view IDs would double-weight views")
    return views


def transform_values(values: Sequence[float], transform: str = "linear") -> list[float]:
    """Transform response values using the same fixed policy as score/residuals."""
    numeric = [float(value) for value in values]
    if not all(math.isfinite(value) for value in numeric):
        raise ValueError("Response values must be finite before transformation")
    if transform == "linear":
        return numeric
    if transform == "log10_floor":
        return [math.log10(max(value, LOG_FLOOR_A)) for value in numeric]
    raise ValueError(f"Unknown response transform: {transform}")


def _scoring_view_metadata(view: View, profile: str) -> list[ScoringViewMetadata]:
    linear: ScoringViewMetadata = {
        "id": view["id"], "family": view["family"], "auxiliary": view["auxiliary"],
        "source_view_id": view["id"], "source_family": view["family"],
        "transform": "linear",
    }
    variants = [linear]
    if profile in (SCORING_PROFILE, SOURCE_HEADERS_IDVG_LOG_PROFILE) and view["family"] == "id_vg":
        variants.append({**linear, "id": view["id"] + "::log10",
                         "family": "id_vg_log", "transform": "log10_floor"})
    return variants


def scoring_view_metadata(
    views: ViewSelection, *, profile: str | None = None,
) -> list[ScoringViewMetadata]:
    """Describe actual scoring views without transforming rows or evaluating a card."""
    profile = scoring_profile(views, profile)
    return [variant for view in _selected_views(views)
            for variant in _scoring_view_metadata(view, profile)]


def residual_size(views: ViewSelection, *, profile: str | None = None) -> int:
    """Count scalar residuals before evaluation under the selected task profile."""
    profile = scoring_profile(views, profile)
    selected = _selected_views(views)
    sizes = {view["id"]: len(view["rows"]) * sum(
        c["role"] == "response" for c in view["curves"]) for view in selected}
    return sum(sizes[variant["source_view_id"]] for variant in scoring_view_metadata(selected, profile=profile))


def _matrix(rows: Sequence[Sequence[float]], label: str) -> list[list[float]]:
    if len(rows) == 0 or len(rows[0]) < 2:
        raise ValueError(f"{label}: expected a nonempty matrix with x and response columns")
    width = len(rows[0])
    result = []
    for i, row in enumerate(rows):
        if len(row) != width:
            raise ValueError(f"{label}: ragged row {i}, expected {width} columns")
        numeric_row = []
        for j, value in enumerate(row):
            if not isinstance(value, Real) or isinstance(value, bool):
                raise ValueError(f"{label}: non-real numeric value at row {i}, column {j}")
            number = float(value)
            if not math.isfinite(number):
                raise ValueError(f"{label}: nonfinite value at row {i}, column {j}")
            numeric_row.append(number)
        result.append(numeric_row)
    return result


def _pooled_errors(
    reference_curves: Sequence[Sequence[float]],
    prediction_curves: Sequence[Sequence[float]],
) -> tuple[float, list[float]]:
    if not reference_curves or len(reference_curves) != len(prediction_curves):
        raise ValueError("A view requires matching, nonempty response curve collections")
    reference, predicted = [], []
    for ref, pred in zip(reference_curves, prediction_curves):
        if not len(ref) or len(ref) != len(pred):
            raise ValueError("Each response curve requires matching, nonempty samples")
        reference.extend(float(value) for value in ref)
        predicted.extend(float(value) for value in pred)
    if not all(math.isfinite(value) for value in reference + predicted):
        raise ValueError("View response samples must be finite")
    scale = max(abs(value) for value in reference)
    if scale == 0:
        raise ValueError("All-zero reference view has undefined RMS-MAXY")
    errors = [(p - r) / scale for r, p in zip(reference, predicted)]
    if not all(math.isfinite(error) for error in errors):
        raise ValueError("Normalized view error is nonfinite")
    return scale, errors


def pooled_view_rms(
    reference_curves: Sequence[Sequence[float]],
    prediction_curves: Sequence[Sequence[float]],
) -> float:
    """Compute one RMS-MAXY from every response point, allowing unequal lengths."""
    _, errors = _pooled_errors(reference_curves, prediction_curves)
    return math.hypot(*errors) / math.sqrt(len(errors))


def _view_data(
    views: list[View], predictions: Predictions, axis_rtol: float, axis_atol: float,
    profile: str,
) -> Iterator[tuple[View, list[CurveValues], float, list[float]]]:
    for name, value in (("axis_rtol", axis_rtol), ("axis_atol", axis_atol)):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    for view in views:
        view_id = view["id"]
        if view_id not in predictions:
            raise ValueError(f"Missing prediction for selected view {view_id}")
        reference = _matrix(view["rows"], f"{view_id} reference")
        prediction = _matrix(predictions[view_id], f"{view_id} prediction")
        expected = (len(reference), len(reference[0]))
        actual = (len(prediction), len(prediction[0]))
        if actual != expected:
            raise ValueError(f"{view_id}: prediction shape {actual}, expected {expected}")
        for i, (ref, pred) in enumerate(zip(reference, prediction)):
            if not math.isclose(ref[0], pred[0], rel_tol=axis_rtol, abs_tol=axis_atol):
                raise ValueError(f"{view_id}: x mismatch at row {i}; no implicit interpolation")
        responses = [curve for curve in view["curves"] if curve["role"] == "response"]
        columns = [curve["column_index"] for curve in responses]
        if not columns or len(set(columns)) != len(columns):
            raise ValueError(f"{view_id}: missing or duplicate response columns")
        values = []
        for curve in responses:
            column = curve["column_index"]
            if not isinstance(column, int) or not 0 < column < expected[1]:
                raise ValueError(f"{view_id}: invalid response column {column!r}")
            values.append((curve, [row[column] for row in reference],
                           [row[column] for row in prediction]))
        scale, errors = _pooled_errors([ref for _, ref, _ in values],
                                      [pred for _, _, pred in values])
        variants = _scoring_view_metadata(view, profile)
        linear: View = {**view, **variants[0]}
        yield linear, values, scale, errors
        if len(variants) > 1:
            log_values = [
                (curve, transform_values(ref, "log10_floor"),
                 transform_values(pred, "log10_floor"))
                for curve, ref, pred in values
            ]
            # Never drop a sample because a candidate predicts zero/negative current.
            # The fixed floor keeps support and residual dimension identical for all cards.
            log_view: View = {
                **view, **variants[1],
                "floor_counts": {
                    "reference_at_or_below_floor": sum(
                        value <= LOG_FLOOR_A for _, ref, _ in values for value in ref),
                    "prediction_at_or_below_floor": sum(
                        value <= LOG_FLOOR_A for _, _, pred in values for value in pred),
                    "reference_nonpositive": sum(
                        value <= 0 for _, ref, _ in values for value in ref),
                    "prediction_nonpositive": sum(
                        value <= 0 for _, _, pred in values for value in pred),
                },
            }
            try:
                log_scale, log_errors = _pooled_errors(
                    [ref for _, ref, _ in log_values],
                    [pred for _, _, pred in log_values],
                )
            except ValueError as exc:
                raise ValueError(f"{log_view['id']}: {exc}") from exc
            yield log_view, log_values, log_scale, log_errors


def _view_summary(views: list[dict]) -> dict:
    errors = [view["rms_maxy"] for view in views]
    return {
        "view_count": len(views),
        "curve_count": sum(view["curve_count"] for view in views),
        "point_count": sum(view["point_count"] for view in views),
        "mean_rms_maxy": math.fsum(errors) / len(errors) if errors else None,
        "max_rms_maxy": max(errors) if errors else None,
    }


def _view_context(view: View) -> dict:
    simulation = view.get("simulation", {})
    raw = view.get("raw", {})
    axis = simulation.get("axis", {})
    return {
        "temperature_C": simulation.get("device", {}).get("temperature_C"),
        "geometry": dict(simulation.get("device", {})),
        "conditions": simulation.get("conditions_raw_numeric", {}),
        "parameter_name_raw": raw.get("parameter_name"),
        "parameter_values_raw": raw.get("parameter_values", []),
        "axis_name": axis.get("name", raw.get("axis_name")),
        "axis_unit": axis.get("unit"),
    }


def score(
    manifest_or_views: ViewSelection, predictions: Predictions, *,
    profile: str | None = None,
    axis_rtol: float = AXIS_RTOL, axis_atol: float = AXIS_ATOL,
) -> dict[str, object]:
    """Return graph-level primary scores and explicitly separate curve diagnostics."""
    profile = scoring_profile(manifest_or_views, profile)
    per_view, per_curve = [], []
    max_view, max_point = None, None
    for view, curves, scale, errors in _view_data(
        _selected_views(manifest_or_views), predictions, axis_rtol, axis_atol, profile,
    ):
        family = view["family"]
        domain = "cv" if family.startswith("cv_") else family
        error = math.hypot(*errors) / math.sqrt(len(errors))
        per_view.append({
            "view_id": view["id"], "source_view_id": view["source_view_id"],
            "family": family, "source_family": view["source_family"], "domain": domain,
            "transform": view["transform"],
            "auxiliary": view["auxiliary"], "curve_count": len(curves),
            "point_count": len(errors), "reference_max_abs": scale,
            "rmse": error * scale, "rms_maxy": error,
            "log_floor_A": LOG_FLOOR_A if view["transform"] == "log10_floor" else None,
            "floor_counts": view.get("floor_counts"),
        })
        if not view["auxiliary"]:
            context = _view_context(view)
            identity = {
                "view_id": view["id"], "source_view_id": view["source_view_id"],
                "family": family, "source_family": view["source_family"],
                "transform": view["transform"], **context,
            }
            if max_view is None or error > max_view["rms_maxy"]:
                max_view = {**identity, "rms_maxy": error, "reference_max_abs": scale,
                            "curve_count": len(curves), "point_count": len(errors)}
            offset = 0
            for curve, reference, prediction in curves:
                for row_index, (reference_value, prediction_value) in enumerate(
                    zip(reference, prediction)
                ):
                    signed_error = errors[offset + row_index]
                    point_error = abs(signed_error)
                    if max_point is None or point_error > max_point["absolute_error_maxy"]:
                        max_point = {
                            **identity, "absolute_error_maxy": point_error,
                            "signed_error_maxy": signed_error,
                            "reference_max_abs": scale, "row_index": row_index,
                            "x": float(view["rows"][row_index][0]),
                            "column_index": curve["column_index"], "column_name": curve["name"],
                            "curve_id": curve["id"],
                            "parameter_name_raw": curve["parameter_name_raw"],
                            "parameter_value_raw": curve["parameter_value_raw"],
                            "reference": reference_value, "prediction": prediction_value,
                        }
                offset += len(reference)
        for curve, reference, prediction in curves:
            curve_scale = max(abs(value) for value in reference)
            rmse = math.hypot(*(p - r for r, p in zip(reference, prediction))) / math.sqrt(len(reference))
            curve_error = rmse / curve_scale if curve_scale else None
            per_curve.append({
                "curve_id": curve["id"] + ("::log10" if view["transform"] == "log10_floor" else ""),
                "source_curve_id": curve["id"], "view_id": view["id"],
                "source_view_id": view["source_view_id"], "family": family,
                "source_family": view["source_family"], "transform": view["transform"],
                "domain": domain, "auxiliary": view["auxiliary"], "name": curve["name"],
                "parameter_name_raw": curve["parameter_name_raw"],
                "parameter_value_raw": curve["parameter_value_raw"],
                "column_index": curve["column_index"], "point_count": len(reference),
                "reference_max_abs": curve_scale, "rmse": rmse, "rms_maxy": curve_error,
                "normalization_defined": bool(curve_scale),
                "pass_3pct": curve_error <= 0.03 if curve_error is not None else None,
                "pass_1pct": curve_error <= 0.01 if curve_error is not None else None,
                "prediction_all_zero": all(
                    row[curve["column_index"]] == 0
                    for row in predictions[view["source_view_id"]]),
            })
    result: dict[str, object] = {
        "metric": "view_RMS-MAXY", "aggregation": AGGREGATION, "definition": DEFINITION,
        "metric_version": profile,
        "scoring_profile": {
            "id": profile, "officially_verified": False,
            "current_unit": "A", "log_floor_A": LOG_FLOOR_A,
            "log_transform": "log10(max(Id/A, 1e-12))",
            "support_policy": "all response samples; no prediction-dependent masking",
            "nonpositive_policy": "fixed floor for log; signed values retained in linear views",
            "idvg_log_views_include_auxiliary": True,
        },
        "axis_tolerance": {"rtol": axis_rtol, "atol": axis_atol},
        "per_view": per_view, "per_curve": per_curve,
        "max_view": max_view, "max_point": max_point,
        "objective": {
            "aggregation": AGGREGATION, "definition": DEFINITION,
            "graph_definition": ("one linear view per PMS header plus one log10 view per Id-Vg header"
                                 if profile in (SCORING_PROFILE, SOURCE_HEADERS_IDVG_LOG_PROFILE)
                                 else "one linear view per PMS header"),
            "scoring_profile_id": profile,
            "qa_multiplier": 1.0, "qa_evaluated": False,
        },
        "curve_diagnostics": {"not_the_optimization_objective": True},
    }
    if profile == SOURCE_HEADERS_PROFILE:
        result["scoring_profile"] = {
            "id": profile, "officially_verified": False,
            "support_policy": "all response samples; no prediction-dependent masking",
            "normalization": "one max(abs(reference)) over all response samples in each header",
            "rf_policy": "all eight real-valued S-parameter columns pooled as one header",
            "derived_views": False,
        }
    for auxiliary, key in ((False, "scored"), (True, "auxiliary")):
        selected = [view for view in per_view if view["auxiliary"] == auxiliary]
        summary = {
            **_view_summary(selected),
            "domains": {
                domain: _view_summary([view for view in selected if view["domain"] == domain])
                for domain in sorted({view["domain"] for view in selected})
            },
        }
        result[key] = summary
        result["objective"][key] = summary
        result["legacy_linear_" + key] = _view_summary(
            [view for view in selected if view["transform"] == "linear"])
        curves = [curve for curve in per_curve if curve["auxiliary"] == auxiliary]
        defined = [curve["rms_maxy"] for curve in curves if curve["rms_maxy"] is not None]
        result["curve_diagnostics"][key] = {
            "curve_count": len(curves), "undefined_curve_count": len(curves) - len(defined),
            "mean_defined_curve_rms_maxy": math.fsum(defined) / len(defined) if defined else None,
            "max_defined_curve_rms_maxy": max(defined) if defined else None,
        }
    result["joint"] = {**_view_summary(per_view),
                       "definition": "equal-view mean over the supplied formal and auxiliary views"}
    result["objective"]["joint"] = result["joint"]
    return result


def residuals(
    views: ViewSelection, predictions: Predictions, *,
    profile: str | None = None,
    axis_rtol: float = AXIS_RTOL, axis_atol: float = AXIS_ATOL,
) -> list[float]:
    """Return residuals whose squared norm equals the equal-view mean RMS.

    For view g, normalized delta d and e_g=||d||/sqrt(N_g), use
    r=d/sqrt(G*N_g*e_g). This includes the changing denominator in the
    finite-difference objective. An exact fit contributes a zero block.
    """
    selected = _selected_views(views)
    profile = scoring_profile(views, profile)
    view_count = len(scoring_view_metadata(selected, profile=profile))
    result = []
    for _, _, _, errors in _view_data(selected, predictions, axis_rtol, axis_atol, profile):
        error = math.hypot(*errors) / math.sqrt(len(errors))
        if error == 0:
            result.extend(0.0 for _ in errors)
        else:
            factor = math.sqrt(view_count * len(errors) * error)
            result.extend(value / factor for value in errors)
    return result
