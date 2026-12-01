"""Bounded, response-validated IRLS for equal-view RMS calibration.

Each iteration freezes view weights computed from the current residuals,
scales Jacobian columns and evaluates damped bounded steps. Acceptance uses
the caller's search objective evaluated on simulated responses.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
import math

import numpy as np
from scipy.optimize import lsq_linear


class ProgressWindow:
    def __init__(self, seconds: float, relative_gain: float, absolute_gain: float):
        self.seconds = seconds
        self.relative_gain = relative_gain
        self.absolute_gain = absolute_gain
        self.anchor_loss = math.inf
        self.anchor_time = 0.0

    def material(self, before: float, after: float) -> bool:
        return before - after > max(self.absolute_gain, abs(before) * self.relative_gain)

    def observe(self, loss: float, elapsed: float) -> None:
        # 累计微小改善可构成实质进展，单个浮点级改善不能重置窗口。
        if math.isinf(self.anchor_loss) or self.material(self.anchor_loss, loss):
            self.anchor_loss, self.anchor_time = loss, elapsed

    def expired(self, elapsed: float) -> bool:
        return math.isfinite(self.anchor_loss) and elapsed - self.anchor_time >= self.seconds


class ViewRMSLayout:
    """Recover normalized physical errors from the exact mean-RMS residual.

For a view, r=d/sqrt(G*N*e), so e=G*dot(r,r). This inverse uses the
authoritative scoring residual, including declared log views and sample
support. Optional least-squares auxiliary residuals remain unchanged
after the view blocks.
    """

    def __init__(self, sizes: Sequence[int]):
        if not sizes or any(size <= 0 for size in sizes):
            raise ValueError("IRLS requires nonempty scoring-view blocks")
        self.sizes = tuple(int(size) for size in sizes)
        self.base_size = sum(self.sizes)

    def physical(self, residual: np.ndarray) -> np.ndarray:
        result = np.array(residual, dtype=float, copy=True)
        start, count = 0, len(self.sizes)
        for size in self.sizes:
            block = result[start:start + size]
            rms = count * float(np.dot(block, block))
            block *= math.sqrt(count * size * rms)
            start += size
        return result

    def weights(self, physical: np.ndarray) -> np.ndarray:
        weights = np.ones_like(physical)
        start, count = 0, len(self.sizes)
        for size in self.sizes:
            block = physical[start:start + size]
            rms = float(np.linalg.norm(block)) / math.sqrt(size)
            # Smooth only the proposal weights at exact fit. The saved and
            # accepted score remains the unsmoothed formal mean RMS.
            weights[start:start + size] = 1 / math.sqrt(count * size * math.hypot(rms, 1e-12))
            start += size
        return weights


def bounded_irls(
    objective: Callable[..., np.ndarray],
    jacobian: Callable[..., np.ndarray],
    best_point: Callable[[], tuple[np.ndarray, float]],
    layout: ViewRMSLayout,
    *,
    max_iterations: int,
    record: Callable[[dict], None],
    relative_gain: float = 1e-3,
    absolute_gain: float = 1e-8,
) -> dict:
    """Try scaled bounded linear steps and retain only measured improvements.

The caller owns evaluation caching, failure rejection, all best candidates,
and the common phase deadline. Jacobian probes may also improve best_point.
No time budget or worker pool is created here.
    """
    radius, difference_scale = 0.25, 1.0
    no_progress = 0
    last_gradient = None
    total_proposals = 0
    stop = "irls_iteration_limit"
    for iteration in range(max_iterations):
        x, source_loss = best_point()
        residual = objective(x, role="irls_base")
        physical = layout.physical(residual)
        weights = layout.weights(physical)
        derivative = jacobian(x, transform=layout.physical, step_scale=difference_scale)
        matrix = derivative * weights[:, None]
        target = -physical * weights
        column_norm = np.linalg.norm(matrix, axis=0)
        positive = column_norm[column_norm > 0]
        floor = max(float(np.median(positive)) * 1e-6 if len(positive) else 0.0, 1e-12)
        scale = np.maximum(column_norm, floor)
        normalized = matrix / scale
        last_gradient = float(np.max(np.abs(matrix.T @ target)))
        lower = np.maximum(-x, -radius) * scale
        upper = np.minimum(1 - x, radius) * scale
        proposals = []
        seen = set()
        for damping in (0.001, 0.03, 0.15, 0.7, 3.0):
            system = np.vstack((normalized, damping * np.eye(len(x))))
            rhs = np.concatenate((target, np.zeros(len(x))))
            solution = lsq_linear(system, rhs, bounds=(lower, upper), method="bvls",
                                  tol=1e-10, max_iter=250)
            step = solution.x / scale
            for fraction in (1.0, 0.2, 0.02):
                trial = np.clip(x + fraction * step, 0.0, 1.0)
                key = tuple(float(value) for value in trial)
                if key in seen or np.array_equal(trial, x):
                    continue
                seen.add(key)
                result = objective(trial, role="irls_trial")
                proposals.append({
                    "damping": damping, "fraction": fraction,
                    "linear_status": int(solution.status),
                    "normalized_step_norm": float(np.linalg.norm(trial - x)),
                    "predicted_weighted_loss": float(np.linalg.norm(matrix @ (trial - x) - target) ** 2),
                    "evaluated_search_loss": float(np.dot(result, result)),
                })
        total_proposals += len(proposals)
        next_x, next_loss = best_point()
        gain = source_loss - next_loss
        material = gain > max(absolute_gain, abs(source_loss) * relative_gain)
        record({"iteration": iteration + 1, "source_search_loss": source_loss,
                "best_search_loss": next_loss, "actual_gain": gain,
                "material_progress": material,
                "required_gain": max(absolute_gain, abs(source_loss) * relative_gain),
                "step_radius": radius, "difference_scale": difference_scale,
                "linearization_gradient_max": last_gradient,
                "active_derivative_columns": int(np.count_nonzero(column_norm)),
                "accepted_normalized_step_norm": float(np.linalg.norm(next_x - x)),
                "proposals": proposals})
        if material:
            no_progress = 0
            if np.linalg.norm(next_x - x, ord=np.inf) >= radius * 0.8:
                radius = min(0.5, radius * 1.5)
        else:
            no_progress += 1
            if not np.any(column_norm):
                stop = "irls_no_observable_response_at_probe_scale"
                break
            if no_progress >= 3:
                stop = "irls_no_accepted_progress"
                break
            # A failed linearization is a reason to obtain a smaller local
            # difference and bounded step, not to declare a model limit.
            difference_scale *= 0.25
            radius *= 0.25
    return {"status": 0, "success": False, "message": stop,
            "iterations": iteration + 1, "trial_proposals": total_proposals,
            "optimality": last_gradient, "optimality_scope": "last_irls_linearization",
            "max_iterations": max_iterations,
            "acceptance": "measured search loss; formal best retained independently"}
