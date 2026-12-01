"""Real shared series-L circuits for the existing search and native evaluators.

The flat optimizer card contains the original ASM parameters plus Lg/Ld/Ls in H.
Every view uses the same three elements. Bulk stays on the external fourth port.
"""
from __future__ import annotations

import json
from pathlib import Path

from native_backend import NativeBackend
from finalize_native import native_card_text
from ngspice_backend import NgspiceBackend
from task_model import SERIES_MODEL, model_contract, split_parameters
from task_profile import fixed_parameters
from gan_agent.runtime_config import RuntimeConfig


_SUBCKT = "ASM101SeriesL"
_CORE_MODEL = "ASM101SeriesCore"
_CATALOG = Path(__file__).resolve().parents[2] / "shared/gan_config/data/model_parameters.json"


def _require_series(manifest: dict) -> dict:
    model = model_contract(manifest)
    if model["kind"] != SERIES_MODEL:
        raise ValueError("The series-L evaluator requires task.model.kind=asm101_series_l")
    return model


def _extended_views(views: list[dict], inductances: dict[str, float], model: dict) -> list[dict]:
    # Existing request identity and seed matching already include simulation metadata.
    return [dict(view, simulation=dict(view["simulation"], circuit_extension={
        "kind": model["kind"], "inductances_H": dict(inductances),
        "bulk_connection": model["bulk_connection"],
    })) for view in views]


def _inductor_lines(inductances: dict[str, float], label: str, drain: str,
                    gate: str, source: str, inner_drain: str,
                    inner_gate: str, inner_source: str) -> list[str]:
    return [f"Lseries_{terminal}{label} {outer} {inner} {inductances[name]:.17g}"
            for name, terminal, outer, inner in (
                ("Ld", "d", drain, inner_drain), ("Lg", "g", gate, inner_gate),
                ("Ls", "s", source, inner_source)) if name in inductances]


def _complete_model_text(flat: dict[str, float], manifest: dict, catalog: list[dict]) -> str:
    model = _require_series(manifest)
    core, inductances = split_parameters(flat, model)
    names = {row["name"] for row in catalog}
    if core.keys() != names:
        raise ValueError("Complete circuit export requires the full ASM catalog snapshot plus Lg/Ld/Ls")
    conflicts = [name for name, value in fixed_parameters(manifest).items() if core.get(name) != value]
    if conflicts:
        raise ValueError(f"Frozen circuit card conflicts with task fixed parameters: {sorted(conflicts)}")
    instance = [row["name"] for row in catalog if row["scope"] == "instance"]
    extras = sorted(set(instance) - {"W", "L", "NF"})
    geometry = " ".join(f"{name.lower()}={core[name]:.17g}" for name in ["W", "L", "NF", *extras])
    forward = " ".join(f"{name.lower()}={name.lower()}" for name in ["W", "L", "NF", *extras])
    inner = {terminal: terminal + "i" if name in inductances else terminal
             for terminal, name in (("d", "Ld"), ("g", "Lg"), ("s", "Ls"))}
    return "\n".join([
        "* Explicit ASM101 plus selected shared positive series inductors (henry).",
        "* Four external ports d g s b; bulk is not tied to internal source.",
        native_card_text(core, catalog, _CORE_MODEL),
        f".SUBCKT {_SUBCKT} d g s b {geometry}",
        *_inductor_lines(inductances, "", "d", "g", "s", "di", "gi", "si"),
        f"Mcore {inner['d']} {inner['g']} {inner['s']} b {_CORE_MODEL} {forward}",
        f".ENDS {_SUBCKT}", "",
    ])


def export_complete_model(path: Path, flat: dict[str, float], manifest: dict,
                          catalog: list[dict]) -> Path:
    """Freeze the complete includable circuit; W/L/NF remain instance parameters."""
    path = Path(path).resolve()
    text = _complete_model_text(flat, manifest, catalog)
    path.write_text(text, encoding="utf-8")
    return path


class SeriesInductanceNgspice(NgspiceBackend):
    def __init__(self, run_root: Path, workers: int = 4, timeout: float = 60, *, manifest: dict,
                 runtime_config: RuntimeConfig | None = None):
        self.model = _require_series(manifest)
        self._inductances_H: dict[str, float] | None = None
        super().__init__(run_root, workers=workers, timeout=timeout, manifest=manifest,
                         runtime_config=runtime_config)
        path = self.work / "provenance.json"
        provenance = json.loads(path.read_text())
        provenance["model"] = self.model
        path.write_text(json.dumps(provenance, indent=2) + "\n")

    def _request(self, parameters: dict[str, float], views: list[dict]):
        core, self._inductances_H = split_parameters(parameters, self.model)
        return super()._request(core, _extended_views(views, self._inductances_H, self.model))

    def _instance(self, index, device, effective, drain, gate, source="0"):
        if self._inductances_H is None:
            raise RuntimeError("A complete extended card must be selected before generating instances")
        label = f"_{index}"
        inner_drain, inner_gate, inner_source = (
            f"series_{terminal}{label}" if name in self._inductances_H else outer
            for name, terminal, outer in (("Ld", "d", drain), ("Lg", "g", gate), ("Ls", "s", source)))
        core = super()._instance(index, device, effective, inner_drain, inner_gate, inner_source)
        return "\n".join([
            *_inductor_lines(self._inductances_H, label, drain, gate, source,
                             inner_drain, inner_gate, inner_source), core,
        ])


class SeriesInductanceBackend(NativeBackend):
    """Native evaluation includes the exact delivered full-circuit file."""

    def __init__(self, run_root: Path, gui_port: int = 19881, engine_port: int = 26500, *,
                 manifest: dict, model_path: Path, runtime_config: RuntimeConfig | None = None,
                 reference_root: Path | None = None):
        self.model = _require_series(manifest)
        self.manifest = manifest
        self.model_path = Path(model_path).resolve()
        if any(char in str(self.model_path) for char in ('"', "\n", "\r")):
            raise ValueError("Unsupported SPICE include path")
        self.catalog = json.loads(_CATALOG.read_text())["parameters"]
        self._expected_model_text: str | None = None
        self._frozen_core: dict[str, float] | None = None
        super().__init__(run_root, gui_port=gui_port, engine_port=engine_port, manifest=manifest,
                         runtime_config=runtime_config, reference_root=reference_root)

    def _header(self, card: dict[str, float], device: dict) -> tuple[list[str], str]:
        if self._expected_model_text is None or self._frozen_core is None:
            raise RuntimeError("Native extended evaluation requires a frozen complete card")
        if self.model_path.read_text(encoding="utf-8") != self._expected_model_text:
            raise ValueError("Delivered complete circuit differs from the requested frozen card")
        mismatched = [name for name, value in card.items()
                      if name not in self.instance_names and value != self._frozen_core[name]]
        if mismatched:
            raise ValueError(f"Native view model flags differ from the frozen complete circuit: {mismatched}")
        lines, geometry = super()._header(card, device)
        forward = " ".join(f"{item.split('=', 1)[0]}={item.split('=', 1)[0]}"
                           for item in geometry.split())
        lines[0] = "* ASM101 plus shared Lg/Ld/Ls; include the frozen complete circuit"
        lines[1] = "\n".join([
            f'.include "{self.model_path}"',
            f".SUBCKT gan_nested d g s b {geometry}",
            f"Xcomplete d g s b {_SUBCKT} {forward}",
            ".ENDS gan_nested", "",
        ])
        return lines, geometry

    def evaluate(self, parameters: dict[str, float], views: list[dict]):
        core, inductances = split_parameters(parameters, self.model)
        self._expected_model_text = _complete_model_text(parameters, self.manifest, self.catalog)
        if self.model_path.read_text(encoding="utf-8") != self._expected_model_text:
            raise ValueError("Delivered complete circuit differs from the requested frozen card")
        self._frozen_core = core
        return super().evaluate(core, _extended_views(views, inductances, self.model))
