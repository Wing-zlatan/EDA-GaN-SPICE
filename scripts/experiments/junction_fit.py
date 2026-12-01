"""Local junction-capacitance coordinates; the physical ASM equation is unchanged.

The scale comes only from the supplied card. Every mapped trial is checked
against the caller's physical bounds and still runs through the real evaluator.
"""
from __future__ import annotations

from decimal import Decimal, localcontext
import json
import math

from fitting import read, run_fit, write
from ngspice_backend import CandidateSimulationFailure

TOTAL = "JUNCTION_C_TOTAL"
SHARE = "JUNCTION_FRACTION"
_SHAPE = ("VBI", "MZ", "AJ", "DJ", "KTVBI", "TNOM")


def _lexp(value):
    if value > 80:
        return Decimal("5.540622384e34") * (1 + value - 80)
    if value < -80:
        return Decimal("1.804851387e-35")
    return value.exp()


def _dlexp(value):
    if value > 80:
        return Decimal("5.540622384e34")
    if value < -80:
        return Decimal(0)
    return value.exp()


def junction_charge_capacitance(card, vsd, temperature_C):
    """Evaluate ASM101's Qdep branch and dQdep/dVsd, in coulombs and farads.

    This is a local coordinate scale, not a substitute for the circuit solver.
    Decimal arithmetic avoids cancellation when the junction is nearly constant.
    """
    with localcontext() as context:
        context.prec = 80
        def decimal(value):
            return Decimal(str(value))
        cj, vbi, mz, aj, dj = (decimal(card[name]) for name in ("CJ0", "VBI", "MZ", "AJ", "DJ"))
        if cj == 0:
            return {"charge_C": 0.0, "capacitance_F": 0.0}
        if vbi <= 0 or not 0 < mz < 1 or aj <= 0 or dj < 0:
            raise ValueError("Junction coordinates require VBI>0, 0<MZ<1, AJ>0, DJ>=0")
        temp = decimal(temperature_C) + decimal("273.15")
        tnom = decimal(card["TNOM"]) + decimal("273.15")
        if temp <= 0 or tnom <= 0:
            raise ValueError("Junction temperatures must be above absolute zero")
        vbi_t = vbi - (temp / tnom - 1) * decimal(card.get("KTVBI", 0.0))
        if vbi_t <= 0:
            raise ValueError("Nonpositive temperature-adjusted junction potential")
        vth = decimal("8.617087e-5") * temp
        t0 = vbi_t * (1 - _lexp(-aj.ln() / mz))
        t1 = (t0 - decimal(vsd)) / vth
        t2 = (dj * t1 * t1 + decimal("1.92")).sqrt()
        t4 = t0 - vth * (t1 + t2) / 2
        u = 1 - t4 / vbi
        if u <= 0:
            raise ValueError("Junction logarithm is outside its real domain")
        x = u.ln() * (1 - mz)
        charge = cj * vbi_t * (1 - _lexp(x)) / (1 - mz) + aj * cj * (decimal(vsd) - t4)
        dt4 = (1 + dj * t1 / t2) / 2
        cap = cj * vbi_t / vbi * _dlexp(x) / u * dt4 + aj * cj * (1 - dt4)
        result = {"charge_C": float(charge), "capacitance_F": float(cap)}
        if not all(math.isfinite(value) for value in result.values()):
            raise ValueError("Nonfinite junction coordinate scale")
        return result


def _unit_capacitance(card):
    unit = junction_charge_capacitance({**card, "CJ0": 1.0}, 0.0, card["TNOM"])["capacitance_F"]
    if not math.isfinite(unit) or unit <= 0:
        raise ValueError("Junction anchor requires a positive finite capacitance coefficient")
    return unit


def validate_junction_parameterization(plan, params):
    """Validate optional plan coordinates without simulation or mutation."""
    destination = plan.get("junction_parameterization")
    if destination is None:
        return
    if destination not in {"CFD", "CDSO"}:
        raise ValueError("junction_parameterization must be CFD or CDSO")
    names = plan.get("parameters", [])
    if "CJ0" not in names or destination not in names:
        raise ValueError("Junction parameterization requires both CJ0 and its constant parameter")
    if TOTAL in params or SHARE in params:
        raise ValueError("A physical card cannot contain virtual junction coordinates")
    for name in ("CJ0", destination):
        bounds = plan.get("bounds", {}).get(name)
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            raise ValueError("Junction parameterization requires physical bounds for " + name)
        lo, hi = map(float, bounds)
        if not all(math.isfinite(value) for value in (lo, hi)) or not 0 <= lo < hi:
            raise ValueError("Junction coordinate bounds must be finite, ordered and nonnegative: " + name)
        if not lo <= params[name] <= hi:
            raise ValueError("Junction physical seed is outside bounds: " + name)
    _unit_capacitance(params)


class JunctionCoordinates:
    def __init__(self, card, plan):
        validate_junction_parameterization(plan, card)
        self.base = dict(card)
        self.destination = plan["junction_parameterization"]
        self.bounds = {name: tuple(map(float, limits)) for name, limits in plan["bounds"].items()}
        self.unit = _unit_capacitance(card)
        self.total = card[self.destination] + card["CJ0"] * self.unit
        self.fraction = card["CJ0"] * self.unit / self.total if self.total else 0.0
        self.virtual = {name: value for name, value in card.items()
                        if name not in {"CJ0", self.destination}}
        self.virtual.update({TOTAL: self.total, SHARE: self.fraction})

    def physical(self, virtual):
        physical = {name: value for name, value in virtual.items() if name not in {TOTAL, SHARE}}
        total, fraction = float(virtual[TOTAL]), float(virtual[SHARE])
        if not math.isfinite(total) or total < 0 or not math.isfinite(fraction) or not 0 <= fraction <= 1:
            raise ValueError("Junction coordinates are outside their nonnegative domain")
        if (total == self.total and fraction == self.fraction
                and all(physical.get(name) == self.base.get(name) for name in _SHAPE)):
            physical["CJ0"] = self.base["CJ0"]
            physical[self.destination] = self.base[self.destination]
        else:
            unit = _unit_capacitance(physical)
            physical["CJ0"] = total * fraction / unit
            physical[self.destination] = total * (1 - fraction)
        for name, (lo, hi) in self.bounds.items():
            if not math.isfinite(physical[name]) or not lo <= physical[name] <= hi:
                raise ValueError("Mapped candidate violates declared physical bounds: " + name)
        return physical

    def fit_plan(self, plan):
        destination = self.destination
        renamed = {"CJ0": SHARE, destination: TOTAL}
        low = self.bounds[destination][0] + self.bounds["CJ0"][0] * self.unit
        high = self.bounds[destination][1] + self.bounds["CJ0"][1] * self.unit
        if not math.isfinite(high) or not low < high:
            raise ValueError("Junction coordinate envelope is not finite and ordered")
        mapped = {key: value for key, value in plan.items() if key != "junction_parameterization"}
        mapped["parameters"] = [renamed.get(name, name) for name in plan["parameters"]]
        mapped["bounds"] = {name: limits for name, limits in plan["bounds"].items() if name not in renamed}
        mapped["bounds"].update({TOTAL: [low, high], SHARE: [0.0, 1.0]})
        mapped["log_parameters"] = [name for name in plan.get("log_parameters", []) if name not in renamed]
        mapped["linear_parameters"] = [name for name in plan.get("linear_parameters", []) if name not in renamed]
        mapped["linear_parameters"].extend([TOTAL, SHARE])
        mapped["diff_steps"] = {renamed.get(name, name): value for name, value in plan.get("diff_steps", {}).items()}
        return mapped


class _MappedEvaluator:
    def __init__(self, evaluator, mapping, path):
        self.evaluator, self.mapping, self.path = evaluator, mapping, path
        self.last_evaluation_dir = None

    def evaluate(self, card, views):
        try:
            physical = self.mapping.physical(card)
        except (ValueError, ArithmeticError) as error:
            raise CandidateSimulationFailure(str(error)) from error
        predictions = self.evaluator.evaluate(physical, views)
        self.last_evaluation_dir = getattr(self.evaluator, "last_evaluation_dir", None)
        with self.path.open("a") as stream:
            stream.write(json.dumps({"total_F": card[TOTAL], "junction_fraction": card[SHARE],
                                     "CJ0": physical["CJ0"],
                                     self.mapping.destination: physical[self.mapping.destination],
                                     "raw_evaluation_dir": str(self.last_evaluation_dir)}) + "\n")
        return predictions


def run_conditioned_fit(root, phase, card, evaluator):
    """Use the shared optimizer while keeping the accepted card physical."""
    mapping = JunctionCoordinates(card, phase)
    folder = root / "phases" / phase["name"]
    mapped_plan = mapping.fit_plan(phase)
    mapped_evaluator = _MappedEvaluator(evaluator, mapping, folder / "junction-trials.jsonl")
    virtual_best = run_fit(root, mapped_plan, mapping.virtual, mapped_evaluator)
    physical_best = mapping.physical(virtual_best)
    receipt = {
        "kind": "junction_total_fraction", "constant_parameter": mapping.destination,
        "parameter_space": "derived_junction_coordinates",
        "equation_source": "nano31/models/asmhemt_101_0/asmhemt.va: Qdep branch",
        "anchor": {"Vsd_V": 0.0, "temperature_C": card["TNOM"],
                   "capacitance_per_CJ0": mapping.unit},
        "seed": {"total_F": mapping.total, "junction_fraction": mapping.fraction},
        "seed_roundtrip_exact": mapping.physical(mapping.virtual) == card,
        "physical_bounds": phase["bounds"], "requested_plan": phase,
        "virtual_bounds": {name: mapped_plan["bounds"][name] for name in (TOTAL, SHARE)},
        "bounds_contract": "Local coordinate envelope; each mapped trial must also satisfy every original physical bound",
        "physical_best_parameters": physical_best,
        "trials_path": str(folder / "junction-trials.jsonl"),
        "scope": "Coordinate change only; no junction removal or response-equivalence claim",
    }
    write(folder / "junction-parameterization.json", receipt)
    result = read(folder / "result.json")
    result["best"]["optimizer_parameters"] = result["best"]["parameters"]
    result["best"]["parameters"] = physical_best
    for key in ("formal_best", "joint_best"):
        if result.get(key):
            retained = result[key]
            retained["optimizer_parameters"] = retained["parameters"]
            retained["parameters"] = mapping.physical(retained["parameters"])
            write(folder / (key.replace("_", "-") + ".json"), retained)
    result["junction_parameterization"] = str(folder / "junction-parameterization.json")
    result["solver_diagnostics"]["parameter_space"] = "derived_junction_coordinates"
    result["solver_diagnostics"]["coordinate_space"] = "junction total/fraction plus the remaining physical coordinates"
    result["solver_diagnostics"]["jacobian_value_semantics"] = (
        "For JUNCTION_C_TOTAL and JUNCTION_FRACTION, physical_before/after/delta "
        "are decoded derived-coordinate values, not CJ0 or the constant capacitance. "
        "Actual mapped physical parameters are recorded at physical_trials_path."
    )
    result["solver_diagnostics"]["physical_trials_path"] = str(folder / "junction-trials.jsonl")
    write(folder / "result.json", result)
    best = read(folder / "best.json")
    best["optimizer_parameters"], best["parameters"] = best["parameters"], physical_best
    write(folder / "best.json", best)
    write(root / "current.json", {"phase": phase["name"], "parameters": physical_best})
    return physical_best
