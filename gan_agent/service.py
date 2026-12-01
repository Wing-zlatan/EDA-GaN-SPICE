"""Shared task facts and tools; numerical actions return through the parent graph."""
from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from typing import Any
import uuid

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = CODE_ROOT / "scripts/experiments"
if str(EXPERIMENTS) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS))

from metrics import SCORING_PROFILE as METRIC
from task_profile import candidate_policy as task_candidate_policy, fixed_parameters, resolve_task, scoring_profile
from task_model import (INDUCTANCE_NAMES, SERIES_MODEL, manifest_with_model, model_contract,
                        model_parameter_definitions, serialize_card)

PROTOCOL = "meqlab_pei_mosfet_terminal_cv_v1"
TERMINAL = {"completed", "stopped_budget", "user_stopped", "stopped_error"}
VIEW_MANAGED_NAMES = {"W", "L", "NF", "SHMOD", "TRAPMOD"}
GUIDES = {
    "protocol_execution": "同卡复现、初值与首评差异、测量或评分疑点",
    "data_contrasts": "温度、几何、模式、偏置造成的系统残差",
    "coupling": "停滞、跨域牵制、人为边界和局部响应",
    "candidates": "由证据构造拟合、多起点和可比较的完整候选",
    "evaluation": "完整图级评分、工作卡与best、下一步及结束提议",
    "mechanisms": "本题 ASM101 电流容量、热陷阱、电荷与 RF 的机制和区分证据",
    "cases": "按当前残差选择可检验的策略与反证条件",
    "precision": "坐标差分、数值噪声、耦合与近收敛诊断",
}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def parameters(path: Path) -> dict[str, float]:
    data = read_json(path)
    values = data.get("parameters", data)
    result = {name: float(value) for name, value in values.items()}
    for name, value in data.get("inductances_H", {}).items():
        if name in result and result[name] != float(value):
            raise ValueError(f"Conflicting complete-model parameter: {name}")
        result[name] = float(value)
    return result


def catalog(manifest: dict | None = None) -> dict[str, dict[str, Any]]:
    rows = read_json(CODE_ROOT / "shared/gan_config/data/model_parameters.json")["parameters"]
    return {**{row["name"]: row for row in rows}, **model_parameter_definitions(manifest)}


def validate_card(card: dict[str, float], definitions: dict[str, dict]) -> None:
    if set(card) != set(definitions):
        raise ValueError("A complete model card is required; missing=" + str(sorted(set(definitions)-set(card)))
                         + ", unknown=" + str(sorted(set(card)-set(definitions))))
    for name, value in card.items():
        if not math.isfinite(value):
            raise ValueError(f"Nonfinite parameter: {name}")
        row = definitions[name]
        lower, upper = row.get("lower"), row.get("upper")
        if lower is not None and (value < lower or value == lower and not row.get("lower_closed", True)):
            raise ValueError(f"{name} violates model lower domain {lower}")
        if upper is not None and (value > upper or value == upper and not row.get("upper_closed", True)):
            raise ValueError(f"{name} violates model upper domain {upper}")
        if row.get("kind") in {"integer", "selector", "switch"} and not float(value).is_integer():
            raise ValueError(f"{name} requires an integer value")


def candidate_scores(report: dict, manifest: dict) -> dict:
    from metrics import scoring_view_metadata

    expected = scoring_view_metadata(manifest)
    sources = {view["id"]: view for view in manifest["views"]}
    points = {item["id"]: len(sources[item["source_view_id"]]["rows"]) * sum(
        curve["role"] == "response" for curve in sources[item["source_view_id"]]["curves"])
        for item in expected}
    actual = {item["view_id"]: item["point_count"] for item in report["per_view"]}
    return {"score": report["scored"], "auxiliary_score": report["auxiliary"],
            "joint_score": report["joint"], "joint_complete": actual == points}


def prepare_task(root: Path, *, manifest: Path, initial_card: Path,
                 reuse_evaluation: Path | None = None, wall_seconds: float = 900,
                 numerical_seconds: float = 600, workers: int = 2,
                 model: str = "deepseek-flash", token_limit: int = 50_000_000,
                 finish_quota: str | None = None, task_note: str = "",
                 native_gui_port: int = 21881, native_engine_port: int = 28500,
                 final_backend: str = "ngspice",
                 acceptance_targets: dict[str, float] | None = None,
                 case: str | None = None,
                 acceptance_comparison: str | None = None,
                 model_kind: str | None = None,
                 evidence_scope: str = "task",
                 final_reserve_seconds: float | None = None,
                 runtime_config: Path | None = None,
                 provider: str | None = None, base_url: str | None = None,
                 candidate_policy: str | None = None) -> dict[str, Any]:
    """Prepare inputs; the task clock begins at activate(), not during file preparation."""
    root = root.resolve()
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"Use a fresh task directory: {root}")
    if wall_seconds <= 0 or numerical_seconds <= 0 or workers < 1 or token_limit < 1:
        raise ValueError("Budgets and workers must be positive")
    if finish_quota not in {None, "numerical_seconds", "tokens"}:
        raise ValueError("Unknown designated finish quota")
    if final_backend not in {"native", "ngspice"}:
        raise ValueError("Final backend must be native or ngspice")
    reserve = min(90.0, wall_seconds * .15) if final_reserve_seconds is None else float(final_reserve_seconds)
    if not math.isfinite(reserve) or not 0 < reserve < min(wall_seconds, numerical_seconds):
        raise ValueError("Final reserve must be positive and smaller than both task budgets")
    data = resolve_task(read_json(manifest), case=case)
    task = data["task"]
    if task.get("completion_policy", "legacy_quota") not in {"legacy_quota", "target_or_deadline"}:
        raise ValueError("Unknown task completion policy")
    if model_kind is not None:
        declared = task.get("model", {}).get("kind")
        if declared is not None and declared != model_kind:
            raise ValueError("Requested model kind conflicts with the manifest")
        task["model"] = {**task.get("model", {}), "kind": model_kind}
    complete_model = model_contract(data)
    if candidate_policy is not None:
        task["candidate_policy"] = candidate_policy
    task_candidate_policy(data)
    if task.get("structure_discovery", {}).get("enabled"):
        if task["case"] != "case2" or complete_model["kind"] != "asm101":
            raise ValueError("Structure discovery starts from a pure ASM101 Case2 card")
    if complete_model["kind"] != "asm101":
        task["model"] = complete_model
    if evidence_scope not in {"source", "task"}:
        raise ValueError("evidence_scope must be source or task")
    metric = scoring_profile(data)
    protocol = task["protocol"]["cv_definition"]
    targets = dict(task["acceptance_targets"] if acceptance_targets is None else acceptance_targets)
    comparison = acceptance_comparison or task["acceptance_comparison"]
    if comparison not in {"lt", "le"}:
        raise ValueError("Acceptance comparison must be lt or le")
    if set(targets) - {"mean_rms_maxy", "max_rms_maxy"}:
        raise ValueError("Acceptance targets must use mean_rms_maxy and/or max_rms_maxy")
    if any(not math.isfinite(value) or value <= 0 for value in targets.values()):
        raise ValueError("Acceptance targets must be finite positive fractions, not percentages")
    task.update(acceptance_targets=targets, acceptance_comparison=comparison)
    card = parameters(initial_card)
    validate_card(card, catalog(data))
    from ngspice_backend import _NUMERICAL
    from .runtime_config import load_runtime_config, snapshot_runtime, verify_saved_implementation
    fixed = fixed_parameters(data)
    if set(fixed) - set(card):
        raise ValueError(f"Unknown task fixed parameters: {sorted(set(fixed) - set(card))}")
    normalized_fixed = {}
    for name, value in fixed.items():
        if not math.isclose(card[name], value, rel_tol=1e-12, abs_tol=0.):
            raise ValueError(f"Initial card conflicts with the task's fixed value: {name}")
        if card[name] != value:
            normalized_fixed[name] = {"supplied": card[name], "effective": value}
            card[name] = float(value)
    root.mkdir(parents=True, exist_ok=True)
    runtime_snapshot = snapshot_runtime(root, runtime_config)
    write_json(root / "input/manifest.json", data)
    write_json(root / "input/initial-card.json", {**serialize_card(card, data),
                                                "source": str(initial_card.resolve()),
                                                "fixed_parameter_normalization": normalized_fixed})
    config = {
        "task_id": task["case"] + "-" + uuid.uuid4().hex[:12], "mode": task["case"],
        "task": task,
        "complete_model": complete_model,
        "model": model, "token_limit": token_limit, "request_output_tokens": 65536,
        "review_reserve_tokens": min(2_000_000, token_limit // 10),
        "wall_seconds": float(wall_seconds), "numerical_seconds": float(numerical_seconds),
        "final_reserve_seconds": reserve,
        "fit_validation_reserve_seconds": 30.0,
        "native_fit_validation_reserve_seconds": 300.0, "final_backend": final_backend,
        "workers": workers, "simulation_timeout": 60.0, "finish_quota": finish_quota,
        "native_gui_port": native_gui_port, "native_engine_port": native_engine_port,
        "metric": metric, "protocol": protocol, "qa_multiplier": 1,
        "acceptance_targets": targets, "acceptance_comparison": comparison,
        "task_note": task_note, "source_manifest": str(manifest.resolve()),
        "source_card": str(initial_card.resolve()),
        "evidence_scope": evidence_scope,
        "evidence_roots": ([str(manifest.resolve().parent.parent), str(initial_card.resolve().parent)]
                           if evidence_scope == "source" else []),
        "runtime_config": str(runtime_snapshot) if runtime_snapshot else None,
    }
    if provider:
        config["provider"] = provider
    if base_url:
        config["base_url"] = base_url
    write_json(root / "agent.json", config)
    state: dict[str, Any] = {
        "task_id": config["task_id"], "status": "prepared", "terminal": False,
        "started": None, "deadline": None, "event_id": "case1-event-000001",
        "review_count": 0, "pending": None, "numerical_used_seconds": 0.0,
        "candidates": {}, "best": None, "formal_best": None, "working": "initial", "decisions": [],
        "results": [], "successful_fits": 0, "last_result": None,
    }
    initial = {"id": "initial", "card_path": str(root / "input/initial-card.json"),
               "parent_card": None, "parameters": card, "backend": "ngspice",
               "model": complete_model,
               "protocol": protocol, "metric": metric, "full_evaluation": False, "source": str(initial_card.resolve())}
    if reuse_evaluation is not None:
        from metrics import score
        saved = reuse_evaluation.resolve()
        saved_card = saved / "card.json"
        if not saved_card.exists():
            saved_card = saved / "parameters.json"
        if parameters(saved_card) != card:
            raise ValueError("Saved responses belong to a different initial card")
        report_path = saved / "evaluation.json"
        if not report_path.exists():
            report_path = saved / "score.json"
        old_report = read_json(report_path)
        if old_report.get("backend") != "ngspice":
            raise ValueError("Saved baseline backend must explicitly be ngspice")
        saved_manifest = saved / "manifest.json"
        if not saved_manifest.is_file():
            raise ValueError("Saved response manifest is missing")
        saved_data = resolve_task(read_json(saved_manifest), case=task["case"])
        if (saved_data["views"] != data["views"]
                or fixed_parameters(saved_data) != fixed
                or model_contract(saved_data) != complete_model):
            raise ValueError("Saved response manifest differs from current view conditions or fixed parameters")
        provenance_path = saved / "ngspice/provenance.json"
        if not provenance_path.is_file():
            raise ValueError("Saved ngspice model and numerical provenance is required")
        provenance = read_json(provenance_path)
        if (provenance.get("model_version") != "101.0.0"
                or provenance.get("numeric_settings") != _NUMERICAL
                or provenance.get("cv_definition") != protocol):
            raise ValueError("Saved response model, numerical settings or protocol differs")
        verify_saved_implementation(provenance, provenance_path, load_runtime_config(runtime_snapshot))
        saved_fixed = provenance.get("fixed_parameters")
        if saved_fixed is None and task["case"] == "case1":
            saved_fixed = fixed_parameters()
        if saved_fixed != fixed:
            raise ValueError("Saved response fixed parameters differ or lack task provenance")
        if provenance.get("model", {"kind": "asm101"}) != complete_model:
            raise ValueError("Saved response complete model differs or lacks circuit provenance")
        conventions = old_report.get("conventions", {})
        if conventions.get("cv_definition") != protocol and old_report.get("protocol") != protocol:
            raise ValueError("Saved response CV protocol is not the current terminal protocol")
        source_arrays = saved / "predictions.npz"
        if not source_arrays.exists():
            source_arrays = saved / "responses.npz"
        with np.load(source_arrays, allow_pickle=False) as stored:
            predictions = {key: stored[key] for key in stored.files}
        # 正式全图响应可以不含辅助提参曲线；正式曲线缺失仍由评分器拒绝。
        available = [view for view in data["views"]
                     if not view.get("auxiliary") or view["id"] in predictions]
        result = score({**data, "views": available}, predictions)
        out = root / "candidates/initial"
        out.mkdir(parents=True)
        np.savez_compressed(out / "responses.npz", **predictions)
        result.update(protocol=protocol, metric_version=metric, backend="ngspice",
                      model=complete_model,
                      response_source=str(source_arrays), new_simulation_requests=0)
        write_json(out / "score.json", result)
        initial.update(responses_path=str(out / "responses.npz"), score_path=str(out / "score.json"),
                       **candidate_scores(result, data), full_evaluation=True)
        initial.update({key: result[key] for key in ("max_view", "max_point") if key in result})
        state["best"] = "initial"
        state["formal_best"] = "initial"
    state["candidates"]["initial"] = initial
    write_json(root / "state.json", state)
    return {"root": str(root), "task_id": config["task_id"], "status": "prepared",
            "reused_baseline": bool(reuse_evaluation), "baseline": initial.get("score")}


def _schema(properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": required or [],
            "additionalProperties": False}


def worker_environment(root: Path) -> dict[str, str]:
    env = os.environ.copy()
    env.pop("PYTHONHOME", None)
    env["PYTHONPATH"] = os.pathsep.join(map(str, [CODE_ROOT, CODE_ROOT / "src", CODE_ROOT / "shared",
                                                EXPERIMENTS, CODE_ROOT / "nano31/src"]))
    for key in ("DEEPSEEK_API_KEY", "DASHSCOPE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        env.pop(key, None)
    env["CASE1_TASK_ROOT"] = str(root)
    env["CASE1_CONTEXT_ROOT"] = str(root / "context")
    env["CASE1_INPUT_MANIFEST"] = str(root / "input/manifest.json")
    snapshot = root / "runtime-config.json"
    if snapshot.is_file():
        env["GAN_RUNTIME_CONFIG"] = str(snapshot)
    return env


class GanService:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.config = read_json(self.root / "agent.json")
        self.manifest = resolve_task(read_json(self.root / "input/manifest.json"))
        self.task = self.manifest["task"]
        self.complete_model = model_contract(self.manifest)
        self.metric = scoring_profile(self.manifest)
        self.protocol = self.task["protocol"]["cv_definition"]
        if self.config.get("metric") != self.metric:
            raise ValueError("Task scoring profile differs from its manifest; re-score saved responses in a new task")
        if self.config.get("task", self.task) != self.task:
            raise ValueError("Prepared task contract differs from its manifest; prepare a new task")
        self._state = read_json(self.root / "state.json")
        self.fixed = fixed_parameters(self.manifest)
        self.discovery_enabled = bool(self.task.get("structure_discovery", {}).get("enabled"))

    def _candidate_manifest(self, candidate: dict) -> dict:
        manifest = manifest_with_model(self.manifest, candidate.get("model", self.complete_model))
        if not self.discovery_enabled and model_contract(manifest) != self.complete_model:
            raise ValueError("Candidate complete model differs from the fixed task model")
        return manifest

    def _adjustable_names(self, definitions: dict) -> set[str]:
        return {name for name, row in definitions.items()
                if name not in VIEW_MANAGED_NAMES | self.fixed.keys()
                and row.get("scope") != "instance" and row.get("kind") == "continuous"}

    @property
    def definitions(self) -> dict:
        return catalog(self._candidate_manifest(self._candidate()))

    @property
    def adjustable(self) -> set[str]:
        return self._adjustable_names(self.definitions)

    def _save(self) -> None:
        write_json(self.root / "state.json", self._state)

    def activate(self) -> None:
        extension = self._state.pop("resume_pending", None)
        if extension is not None:
            now = time.time()
            self._state.update(status="running", clock_segment_started=now,
                elapsed_before_segment=extension["previous_elapsed_seconds"],
                extension_seconds=extension["additional_seconds"],
                deadline=now + extension["additional_seconds"])
            self._save()
        elif self._state["started"] is None:
            self._state.update(started=time.time(), status="running")
            self._state["deadline"] = self._state["started"] + self.config["wall_seconds"]
            self._save()

    def state(self) -> dict[str, Any]:
        return copy.deepcopy(self._state)

    def budget(self, model_budget: dict[str, Any] | None = None) -> dict[str, Any]:
        delivery = self.root / "delivery.json"
        if self._state["terminal"] and delivery.exists():
            frozen = read_json(delivery)["budget"]
            if model_budget is not None:
                frozen["model"] = model_budget
            return frozen
        now = time.time()
        if self._state.get("clock_segment_started") is not None:
            elapsed = self._state["elapsed_before_segment"] + max(0., now - self._state["clock_segment_started"])
        else:
            elapsed = max(0., now - self._state["started"]) if self._state["started"] else 0.
        wall_remaining = max(0., self._state["deadline"] - now) if self._state["deadline"] else self.config["wall_seconds"]
        used = float(self._state["numerical_used_seconds"])
        wall_fraction = elapsed / self.config["wall_seconds"]
        quota = self.config.get("finish_quota")
        quota_fraction = None
        if quota == "numerical_seconds":
            quota_fraction = used / self.config["numerical_seconds"]
        elif quota == "tokens":
            quota_fraction = (model_budget or {}).get("used_tokens", 0) / self.config["token_limit"]
        target_candidate = self._target_candidate()
        target_met = target_candidate is not None
        if self.task.get("completion_policy") == "target_or_deadline":
            finish_eligible = target_met or min(wall_remaining,
                self.config["numerical_seconds"] - used) <= self.config["final_reserve_seconds"]
        else:
            finish_eligible = target_met or wall_fraction >= .9 or quota_fraction is not None and quota_fraction >= .9
        return {"elapsed_seconds": elapsed, "wall_seconds": self.config["wall_seconds"],
                "wall_remaining_seconds": wall_remaining,
                "numerical_used_seconds": used, "numerical_limit_seconds": self.config["numerical_seconds"],
                "numerical_remaining_seconds": max(0., self.config["numerical_seconds"]-used),
                "fit_available_seconds": max(0., min(wall_remaining,
                    self.config["numerical_seconds"]-used) - self.config["final_reserve_seconds"]
                    - self.config.get("fit_validation_reserve_seconds", 30.)),
                "native_fit_available_seconds": max(0., min(wall_remaining,
                    self.config["numerical_seconds"]-used) - self.config["final_reserve_seconds"]
                    - self.config.get("native_fit_validation_reserve_seconds", 300.)),
                "wall_consumed_fraction": wall_fraction, "finish_quota": quota,
                "quota_consumed_fraction": quota_fraction,
                 "finish_eligible": finish_eligible,
                 "target_met": target_met, "target_candidate": target_candidate["id"] if target_met else None,
                 "acceptance_targets": self.config.get("acceptance_targets", {}),
                 "acceptance_comparison": self.config.get("acceptance_comparison", "le"),
                "model": model_budget or {}}

    def _candidate(self, identifier: str | None = None) -> dict[str, Any]:
        identifier = identifier or "working"
        if identifier in {"working", "best", "formal_best"}:
            identifier = self._state.get(identifier)
        if identifier not in self._state["candidates"]:
            raise ValueError(f"Unknown or unevaluated candidate: {identifier}")
        return self._state["candidates"][identifier]

    def _final_candidates(self, backend: str) -> tuple[list[dict], list[dict]]:
        """Validate saved delivery evidence before comparing scores from one profile."""
        from metrics import score
        from gan_agent.jobs import _native_view_validity

        eligible, rejected = [], []
        for candidate in self._state["candidates"].values():
            if candidate.get("backend") != backend or not candidate.get("full_evaluation"):
                continue
            try:
                candidate_manifest = self._candidate_manifest(candidate)
                candidate_model = model_contract(candidate_manifest)
                validate_card(candidate["parameters"], catalog(candidate_manifest))
                if candidate.get("protocol") != self.protocol:
                    raise ValueError("Protocol differs from the task")
                report = read_json(Path(candidate["score_path"]))
                if report.get("model", {"kind": "asm101"}) != candidate_model:
                    raise ValueError("Saved complete model differs from the candidate")
                if report.get("metric_version") != self.metric:
                    raise ValueError("Score belongs to a different scoring profile")
                if report.get("backend") != backend or report.get("protocol") != self.protocol:
                    raise ValueError("Saved report backend or protocol differs")
                if parameters(Path(candidate["card_path"])) != candidate["parameters"]:
                    raise ValueError("Saved response card differs from the candidate")
                saved_model = read_json(Path(candidate["card_path"])).get("model", {"kind": "asm101"})
                if saved_model != candidate_model:
                    raise ValueError("Saved card model differs from the candidate")
                with np.load(candidate["responses_path"], allow_pickle=False) as saved:
                    predictions = {name: saved[name] for name in saved.files}
                if backend == "native":
                    validity = _native_view_validity(Path(candidate["responses_path"]))
                    if any(validity.get(view["id"]) is False for view in self.manifest["views"]):
                        raise ValueError("Native response provenance records failed convergence")
                actual_report = score(self.manifest, predictions)
                actual = actual_report["scored"]
                if actual != report["scored"] or actual != candidate["score"]:
                    raise ValueError("Saved score does not match the complete saved responses")
            except (OSError, ValueError, KeyError) as error:
                rejected.append({"candidate": candidate["id"], "reason": str(error)})
                continue
            # Reconstruct new diagnostics for legacy candidates without mutating saved evidence.
            eligible.append({**candidate, **candidate_scores(actual_report, self.manifest),
                             "max_view": actual_report["max_view"],
                             "max_point": actual_report["max_point"]})
        return sorted(eligible, key=self._candidate_rank), rejected

    def _candidate_rank(self, candidate: dict) -> tuple[float, float]:
        formal = candidate.get("score", {}).get("mean_rms_maxy")
        formal = float(formal) if formal is not None else math.inf
        if task_candidate_policy(self.manifest) == "formal":
            return formal, formal
        joint = candidate.get("joint_score", {}).get("mean_rms_maxy")
        return (float(joint) if candidate.get("joint_complete") and joint is not None else math.inf, formal)

    def _record_candidate(self, identifier: str, parent: dict, result: dict) -> dict:
        candidate = {"id": identifier, "parameters": parameters(Path(result["card_path"])),
                     "model": result.get("model", {"kind": "asm101"}), "parent_card": parent["id"],
                     **{key: result[key] for key in (
                         "card_path", "responses_path", "score_path", "model_path", "backend",
                         "protocol", "metric", "full_evaluation") if key in result}}
        if candidate.get("score_path"):
            report = read_json(Path(candidate["score_path"]))
            candidate.update(candidate_scores(report, self.manifest))
            candidate.update({key: report[key] for key in ("max_view", "max_point") if key in report})
        self._state["candidates"][identifier] = candidate
        if candidate.get("full_evaluation") and candidate.get("backend") == "ngspice":
            best = self._state["candidates"].get(self._state["best"])
            if best is None or self._candidate_rank(candidate) < self._candidate_rank(best):
                self._state["best"] = identifier
            previous = self._state["candidates"].get(self._state.get("formal_best"))
            if previous is None or candidate["score"]["mean_rms_maxy"] < previous["score"]["mean_rms_maxy"]:
                self._state["formal_best"] = identifier
        return candidate

    def _meets_targets(self, candidate: dict | None) -> bool:
        targets = self.config.get("acceptance_targets", {})
        accepted = bool(targets and candidate
                    and candidate.get("backend") == self.config.get("final_backend", "ngspice")
                    and candidate.get("full_evaluation")
                    and all((candidate["score"][name] < value
                             if self.config.get("acceptance_comparison", "le") == "lt"
                             else candidate["score"][name] <= value)
                            for name, value in targets.items()))
        if accepted and task_candidate_policy(self.manifest) == "joint":
            if not candidate.get("joint_complete"):
                return False
            if "mean_rms_maxy" in targets:
                value = candidate["joint_score"]["mean_rms_maxy"]
                limit = targets["mean_rms_maxy"]
                accepted = value < limit if self.config.get("acceptance_comparison", "le") == "lt" else value <= limit
        return accepted

    def _preferred_final_candidate(self, candidates: list[dict]) -> dict | None:
        # Preserve mean-first search; delivery must satisfy every explicit target when possible.
        return next((item for item in candidates if self._meets_targets(item)),
                    candidates[0] if candidates else None)

    def _target_candidate(self) -> dict | None:
        if not self.config.get("acceptance_targets"):
            return None
        if not any(self._meets_targets(item) for item in self._state["candidates"].values()):
            return None
        candidates, _ = self._final_candidates(self.config.get("final_backend", "ngspice"))
        return next((item for item in candidates if self._meets_targets(item)), None)

    def needs_finalization(self, model_budget: dict | None = None) -> bool:
        if self._state["terminal"] or self._state["pending"] is not None:
            return False
        budget = self.budget(model_budget)
        method_contract = self.task.get("completion_policy") == "target_or_deadline"
        return bool(self._state["best"] and (method_contract or self._state["successful_fits"])
                    and budget["finish_eligible"]
                    and (budget["target_met"]
                         or 0 < budget["wall_remaining_seconds"] <= self.config["final_reserve_seconds"]
                         or method_contract and budget["numerical_remaining_seconds"] <= self.config["final_reserve_seconds"]))

    def queue_finalization(self, model_budget: dict | None = None) -> dict:
        if not self.needs_finalization(model_budget):
            raise ValueError("Finalization requires the existing finish gate and an eligible complete candidate")
        target_met = self.budget(model_budget)["target_met"]
        return self.call_tool("gan_finish", {
            "reason": (f"Complete {self.config.get('final_backend', 'ngspice')} evidence meets the explicit acceptance targets" if target_met
                       else "Search time has reached the reserved final evaluation and release window"),
            "finish_reason": "targets" if target_met else "budget", "initiated_by": "host",
        }, model_budget, host_initiated=True)

    def _brief(self, candidate: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in candidate.items() if k != "parameters"}

    def project_context(self) -> str:
        from metrics import scoring_view_metadata
        from ngspice_backend import NgspiceBackend

        raw_formal = sum(not view["auxiliary"] for view in self.manifest["views"])
        raw_auxiliary = len(self.manifest["views"]) - raw_formal
        scored = scoring_view_metadata(self.manifest)
        formal = sum(not view["auxiliary"] for view in scored)
        auxiliary = len(scored) - formal
        has_log = any(view["transform"] == "log10_floor" for view in scored)
        log_rule = ("Id–Vg 额外独立计算一张对数视图，变换为 log10(max(Id/A,1e-12))，"
                    "参考与预测使用同一下限，负电流不取绝对值，保留全部点；这是本任务显式评分合同。"
                    if has_log else "本档案只计原始 header 的线性响应，不自动增加对数视图。")
        families = sorted({view["family"] for view in self.manifest["views"]})
        cv_frequencies = sorted({NgspiceBackend._cv_frequency(view)
                                 for view in self.manifest["views"] if view["family"].startswith("cv_")})
        rf_summary = [{"impedance_ohm": NgspiceBackend._s_impedance(view),
                       "port_order": NgspiceBackend._s_ports(view)}
                      for view in self.manifest["views"] if view["family"] == "sparameters"]
        comparison = "<" if self.config.get("acceptance_comparison", "le") == "lt" else "<="
        joint_policy = task_candidate_policy(self.manifest) == "joint"
        final_backend = self.config.get("final_backend", "ngspice")
        objective_note = (
            "当前按正式与可信辅助全部视图逐图等权的联合误差维护 best；formal_best 独立保留正式最优。"
            "两类误差和联合误差分别报告。完整联合阶段及最后精修保留辅助约束，未知工况成绩不由训练误差替代。\n"
            if joint_policy else "当前按完整正式图级误差维护 best，辅助误差独立报告。\n")
        selection_note = ("拟合 selection 默认同时包含正式与辅助图；auxiliary=false 仅正式，true 仅辅助。"
                          if joint_policy else "拟合 selection 默认只含正式图；auxiliary=true 或 null 显式选择辅助图。")
        finish_rule = (
            "未达标时继续依据证据探索，直到宿主预留的最终评价窗口；局部停滞不能作为提前结束条件。"
            if self.task.get("completion_policy") == "target_or_deadline" else
            "未达标时按宿主提供的时间或指定额度消耗资格提出结束。")
        from .method_knowledge import METHOD_GUIDE_TITLES

        guides = {**GUIDES, **METHOD_GUIDE_TITLES}
        model_note = ""
        if self.task["case"] == "case2":
            guides["cases"] = "校准策略索引；按当前残差选择动作"
            guides["calibration_strategies"] = "共享寄生、核心耦合与数值条件的可选策略"
            model_note = (f"初始模型合同：{self.complete_model}。"
                          "模型参数查询包含实际可调电路变量；Lg/Ld/Ls 若启用，单位为 H，跨全部视图共享，必须为正。"
                          "gan_fit 可只选核心、只选电感或联合选择，范围与动作由当前响应决定。"
                          "完整评价和最终导出使用当前候选生成的完整电路。"
                          "按当前问题读取 /guides/calibration_strategies.md；它提供可选策略，不规定参数阶段。"
                          "只读取本任务允许的初卡、数据、模型定义与候选证据。"
                          "可用 case2_diagnostics 的离线函数分析本任务卡与保存响应。\n")
            if self.discovery_enabled:
                guides["structure_discovery"] = "根据频率与偏置残差提出可反证的结构假设，并做同核心电路对照"
                model_note += (
                    "本任务从纯 ASM 开始，没有任何预装电感。根据当前残差决定先校准核心还是检验结构。"
                    "考虑结构时读取 /guides/structure_discovery.md，调用 gan_query(kind=structure) "
                    "审查同一母卡的频率与偏置证据，再用 gan_structure 提交可反证的判断。" +
                    ("当前RF证据支持检验电感时，按任务约定将栅、漏、源作为绑定的完整串联结构一起考虑；"
                     "单支路暂未辨识不等于应删除该支路。"
                     if self.task["structure_discovery"].get("port_policy") == "all_three" else
                     "可检验栅、漏、源的任意非空串联电感子集；也可依据反证保留纯核心。") +
                    "由你决定是否检验或撤回扩展，并提出数值、证据与改判条件；"
                    "宿主按声明的结构策略补齐端子，固定核心做全量对照并披露实际输入。"
                    "候选各自携带实际电路；一次试验不支持假设时应读取反证、修正或撤回，不能把预期写成结论。\n")
        return (f"# {self.task['case'].title()} 任务合同\n\n"
                + model_note +
                f"任务 {self.config['task_id']}；{formal} 正式计分视图，{auxiliary} 辅助计分视图"
                f"（原始数据分别 {raw_formal}/{raw_auxiliary} 张）。\n"
                f"本题数据家族：{families}；只使用实际存在的家族、辅助配对和测量协议。\n"
                f"每个原始 PMS header 是一张线性视图。{log_rule}线性视图保留原始有符号电流。"
                "每张图内全部响应列共同计算 RMSE，除以变换后全部参考响应的最大绝对值，"
                "正式计分图等权平均。禁止逐曲线独立归一化后替代该目标。RF 每个 header 的八个实数响应列共同计算；"
                "Pulse 存在时只计 Id，QA 不扣分。最差视图 RMS 与最大点偏差分别报告，未配置 max 阈值时不参与通过判定。\n"
                f"计分档案 {self.metric}；CV 定义 {self.protocol}；实际 CV 频率 Hz：{cv_frequencies}；"
                f"实际 RF 端口和阻抗：{rf_summary}。逐视图完整协议保存在 manifest.simulation。\n"
                f"本题固定模型参数：{self.fixed}。\n"
                "目标、模型方程和固定项不能改；几何与 TRAPMOD/SHMOD 按视图定义。"
                "输入卡作为已有完整输入使用，候选来自本任务的真实行动。\n" + objective_note +
                f"本任务最终完整评价后端：{final_backend}。"
                "ngspice 直接调用 ASM101 OSDI，不需要 MeQLab 或许可；ngspice 完成不代表原生验收。\n"
                f"显式验收阈值（fraction，比较符 {comparison}）：{self.config.get('acceptance_targets', {})}。"
                f"完整{final_backend}评价同时达到全部显式阈值后可立即结束。" +
                ("联合策略还要求完整联合 mean 达到显式 mean 目标，避免辅助失配时提前结束。" if joint_policy else "") + finish_rule +
                "结束前由外层审查。局部收敛返回决策，不能空等或重复已有"
                f"有效评价凑预算。新最终核对失败仍交付已有有效{final_backend}最优卡，失败证据保留。\n\n"
                f"任务说明：{self.config.get('task_note', '')}\n\n"
                "## 数据与执行入口\n\n"
                f"目标清单：{self.root / 'input/manifest.json'}；顶层 views 是列表，每项含 id、family、rows、curves、simulation。\n"
                "rows 是二维数值表，第 0 列是横坐标；curves 中 role=response 的 column_index 是计分响应列。"
                "NPZ 的键是原始 view.id，值为含横坐标列的二维响应表；派生评分项的 source_view_id 指回原始响应，"
                "不要用 ::log10 派生 ID 索引 NPZ 或作为仿真选择 ID。\n"
                f"模型方程：{CODE_ROOT / 'nano31/models/asmhemt_101_0/asmhemt.va'}。\n"
                "parent_card 是 initial/working/best 或已返回的候选 ID，不能传模型卡路径。"
                "gan_fit 的参数、范围和目标由你按本次证据指定；完整调用格式见 /guides/candidates.md。\n"
                "seconds 是局部求解申请上限；宿主另为全图评价保留时间，回执给出实际分配。"
                "fit_available_seconds 为零且已满足结束资格时，提交 gan_finish。\n"
                + selection_note +
                "默认solver=least_squares、difference_mode=fixed；有尺度异常证据时选择response_scaled，"
                "有求解停滞证据时显式选择auto或bounded_irls。低收益窗口结束后依据全图反馈选择下一步。"
                "以实际 selected_view_ids 回执为准。分析脚本直接返回内层，数值动作返回外层执行。\n\n"
                "## 按需方法技能\n\n" + "\n".join(
                    f"- {name}：{description}；/guides/{name}.md" for name, description in guides.items())
                + "\n\n证据通过 gan_query、gan_knowledge、gan_evidence 读取。gan_query diagnostics 返回实际工作卡的"
                  "低电流、容量、条件电阻区间、机制激活和拟合停滞事实。短脚本只写 /analysis/。"
                  "当前值、最新结果、预算从宿主事件和工具回执获取，不改写本静态合同。\n")

    @staticmethod
    def _result_summary(result: dict[str, Any] | None) -> dict[str, Any] | None:
        summary = copy.deepcopy(result)
        if summary and isinstance(summary.get("score"), dict):
            summary["score"] = {key: summary["score"][key]
                                for key in ("aggregation", "scored", "auxiliary", "joint", "scoring_profile", "legacy_linear_scored",
                                            "max_view", "max_point")
                                if key in summary["score"]}
        if summary and summary.get("solver_diagnostics"):
            diagnostics = summary["solver_diagnostics"]
            from calibration_diagnostics import fit_progress

            progress = fit_progress(summary)
            diagnostics["progress_status"] = progress["status"]
            diagnostics["normalized_parameter_changes"] = progress["largest_normalized_parameter_changes"]
            diagnostics["changed_parameter_count"] = progress["changed_parameter_count"]
            diagnostics["unchanged_parameter_count"] = progress["unchanged_parameter_count"]
            diagnostics.update({key: progress[key] for key in (
                "max_movement_in_last_difference_steps", "all_changes_within_last_difference_step",
                "last_difference_step_coverage", "parameters_without_last_difference_step",
            )})
            jacobian = diagnostics.get("jacobian", {})
            columns = jacobian.get("last_columns", {})
            selected = dict.fromkeys(row["parameter"] for row in
                                     progress["weakest_columns"] + progress["strongest_columns"])
            jacobian["last_columns"] = {name: columns[name] for name in selected}
            jacobian["last_columns_selection"] = "four smallest and four largest actual residual changes"
            jacobian["last_column_count"] = len(columns)
            jacobian["last_zero_columns"] = progress["exact_zero_columns"]
        if summary and summary.get("actual_inputs", {}).get("phase"):
            phase = summary["actual_inputs"]["phase"]
            for key in ("initial_parameters", "actual_bounds", "decoded_initial"):
                phase.pop(key, None)
        return summary

    def _domain_contributions(self, candidate: dict, parent: dict | None = None) -> list[dict]:
        if not candidate.get("score_path"):
            return []
        summary = read_json(Path(candidate["score_path"]))["scored"]
        previous = {}
        if (parent and parent.get("score_path") and parent.get("full_evaluation")
                and candidate.get("full_evaluation")):
            previous = read_json(Path(parent["score_path"]))["scored"].get("domains", {})
        total = summary["view_count"]
        rows = []
        for domain, values in summary.get("domains", {}).items():
            mean = values["mean_rms_maxy"]
            before = previous.get(domain, {}).get("mean_rms_maxy")
            rows.append({"domain": domain, "view_count": values["view_count"],
                         "mean_rms_maxy": mean,
                         "mean_contribution": mean * values["view_count"] / total,
                         "delta_from_parent": mean - before if before is not None else None})
        return sorted(rows, key=lambda row: row["mean_contribution"], reverse=True)

    def _diagnostics(self, candidate: dict, args: dict) -> dict:
        from calibration_diagnostics import calibration_diagnostics
        from metrics import transform_values

        if not candidate.get("responses_path") or not candidate.get("score_path"):
            raise ValueError("Diagnostics require saved evaluated responses")
        report = read_json(Path(candidate["score_path"]))
        selected = set(args.get("view_ids", []))
        views = {view["id"]: view for view in self.manifest["views"]}
        known_ids = set(views) | {metric["view_id"] for metric in report["per_view"]}
        if selected - known_ids:
            raise ValueError(f"Unknown requested view IDs: {sorted(selected-known_ids)}")
        rows = []
        with np.load(candidate["responses_path"], allow_pickle=False) as saved:
            predictions = {name: saved[name] for name in saved.files}
        for metric in report["per_view"]:
            name = metric["view_id"]
            source = metric.get("source_view_id", name)
            if selected and name not in selected and source not in selected:
                continue
            view = views[source]
            prediction = predictions[source]
            original = np.asarray(view["rows"], dtype=float)
            by_axis = {value: index for index, value in enumerate(original[:, 0])}
            reference = original[[by_axis[value] for value in prediction[:, 0]]]
            columns = [curve["column_index"] for curve in view["curves"] if curve["role"] == "response"]
            transform = metric.get("transform", "linear")
            raw_reference, raw_prediction = reference[:, columns], prediction[:, columns]
            transformed_reference = np.asarray(transform_values(raw_reference.ravel(), transform)).reshape(raw_reference.shape)
            transformed_prediction = np.asarray(transform_values(raw_prediction.ravel(), transform)).reshape(raw_prediction.shape)
            scale = metric["reference_max_abs"]
            delta = (transformed_prediction - transformed_reference) / scale
            i, j = np.unravel_index(np.argmax(np.abs(delta)), delta.shape)
            column = columns[j]
            rows.append({"view_id": name, "source_view_id": source, "transform": transform,
                "domain": metric["domain"], "auxiliary": metric["auxiliary"], "rms_maxy": metric["rms_maxy"],
                "signed_bias_maxy": float(np.mean(delta)),
                "prediction_peak_ratio": float(np.max(np.abs(transformed_prediction)) / scale),
                "largest_error": {"x": float(reference[i, 0]), "column_index": column,
                    "reference": float(reference[i, column]), "prediction": float(prediction[i, column]),
                    "signed_error_maxy": float(delta[i, j])}})
        rows.sort(key=lambda row: (row["auxiliary"], -row["rms_maxy"]))
        limit = max(1, min(int(args.get("limit", 12)), len(report["per_view"])))
        receipt_path = self.root / "phases" / candidate["id"] / "result.json"
        receipt = read_json(receipt_path) if receipt_path.is_file() else None
        physical = calibration_diagnostics(self.manifest, candidate["parameters"], predictions,
                                           fit_result=receipt, limit=limit)
        return {"card": candidate["id"], "full_evaluation": candidate.get("full_evaluation", False),
                "formal_domain_contributions": self._domain_contributions(candidate),
                "views": rows[:limit], "matched_views": len(rows),
                "normalization": "all response columns share the stored per-view MAXABS(transformed reference)",
                "scoring_profile": report.get("scoring_profile"), "calibration": physical,
                "score_path": candidate["score_path"], "responses_path": candidate["responses_path"],
                "manifest": str(self.root / "input/manifest.json")}

    def packet(self, model_budget: dict[str, Any] | None = None) -> dict[str, Any]:
        best = self._candidate("best") if self._state["best"] else None
        working = self._candidate("working")
        native_candidates, rejected_native = self._final_candidates("native")
        best_native = self._preferred_final_candidate(native_candidates)
        native_brief = ({**self._brief(best_native), "verified": True, "scoring_profile_id": self.metric,
                         "selection": "explicit targets followed by the declared candidate policy"}
                        if best_native else None)
        view_errors = []
        auxiliary_errors = []
        working_errors = []
        if working.get("score_path"):
            working_errors = sorted((item for item in read_json(Path(working["score_path"])).get("per_view", [])
                                     if not item.get("auxiliary")),
                                    key=lambda item: item["rms_maxy"], reverse=True)
        if best and best.get("score_path"):
            view_errors = read_json(Path(best["score_path"])).get("per_view", [])
            auxiliary_errors = sorted((view for view in view_errors if view.get("auxiliary")),
                                      key=lambda view: view["rms_maxy"], reverse=True)
            view_errors = sorted((v for v in view_errors if not v.get("auxiliary")),
                                 key=lambda v: v["rms_maxy"], reverse=True)
        # Keep current facts inline; full diagnostics remain in the unchanged evidence files.
        latest = self._result_summary(self._state["last_result"])
        changes = []
        parent = self._state["candidates"].get(working.get("parent_card"))
        if working.get("score_path") and parent and parent.get("score_path"):
            previous = {row["view_id"]: row["rms_maxy"]
                        for row in read_json(Path(parent["score_path"])).get("per_view", [])}
            for row in read_json(Path(working["score_path"])).get("per_view", []):
                old = previous.get(row["view_id"])
                changes.append({"view_id": row["view_id"], "auxiliary": row["auxiliary"],
                                "rms_maxy": row["rms_maxy"],
                                "delta_from_parent": row["rms_maxy"] - old if old is not None else None})
        recent = []
        for decision in self._state["decisions"][-3:]:
            args = decision["arguments"]
            recent.append({"event_id": decision["event_id"], "job_id": decision["job_id"],
                           "tool": decision["tool"], "reason": decision["reason"],
                           "parent_card": args.get("parent_card"),
                           "parameters": args.get("plan", {}).get("parameters"),
                           "job_path": str(self.root / "jobs" / decision["job_id"] / "job.json")})
        return {"event_id": self._state["event_id"], "task_id": self.config["task_id"],
                "status": self._state["status"], "metric": self.metric, "protocol": self.protocol,
                "final_backend": self.config.get("final_backend", "ngspice"),
                "task_note": self.config.get("task_note", ""),
                "working": self._brief(working),
                "best": self._brief(best) if best else None,
                "candidate_policy": task_candidate_policy(self.manifest),
                "formal_best": self._brief(self._candidate("formal_best")) if self._state.get("formal_best") else None,
                "auxiliary_views_by_error": auxiliary_errors[:8],
                "best_native_candidate": native_brief,
                "rejected_native_candidate_count": len(rejected_native),
                "native_validation_attempts": self._state.get("native_validations", [])[-5:],
                "recent_method_trials": [item["method_evidence"] for item in self._state["results"][-8:]
                                         if "method_evidence" in item],
                "evidence_limits": "局部停止仅描述当前母卡、选图、坐标和求解器；不证明模型下限。关键耦合状态改变后，旧无收益证据需重审。",
                "formal_error_card": best["id"] if best else None, "formal_views_by_error": view_errors,
                "working_view_changes": changes, "latest_result": latest,
                "working_formal_views_by_error": working_errors[:8],
                "working_formal_view_count": len(working_errors),
                "best_domain_contributions": self._domain_contributions(best) if best else [],
                "working_domain_changes": self._domain_contributions(working, parent),
                "recent_decisions": recent, "successful_fits": self._state["successful_fits"],
                "pending": self._state["pending"], "budget": self.budget(model_budget),
                "evidence_manifest": str(self.root / "input/manifest.json"),
                "instruction": "依据当前证据选择下一项行动；已有证据足以构造拟合时执行拟合，接收完整评分后再决定。长诊断和完整请求按证据路径读取。"}

    def tool_schemas(self) -> list[dict[str, Any]]:
        final_backend = self.config.get("final_backend", "ngspice")
        backends = ["ngspice"] if final_backend == "ngspice" else ["ngspice", "native"]
        fit_backend_note = ("本任务仅使用ngspice；" if final_backend == "ngspice" else
                            "默认ngspice；backend=native仅支持Pulse选择并回交同模型完整原生评分；")
        string = {"type": "string"}
        strings = {"type": "array", "items": string}
        number = {"type": "number"}
        values = {"type": "object", "additionalProperties": number}
        common = {"reason": string, "evidence": strings, "expected": string}
        selection = _schema({"families": strings, "view_ids": strings,
                             "auxiliary": {"type": ["boolean", "null"]},
                             "stride": {"type": "integer", "minimum": 1}})
        plan = _schema({
            "parameters": {**strings, "minItems": 1, "uniqueItems": True},
            "bounds": {"type": "object", "additionalProperties": {
                "type": "array", "items": number, "minItems": 2, "maxItems": 2}},
            "selection": {**selection, "description": "默认按candidate_policy：joint包含正式与辅助，formal仅正式；true仅辅助，false仅正式，null两类。"},
            "solver": {"type": "string", "enum": ["least_squares", "bounded_irls", "auto"]},
            "difference_mode": {"type": "string", "enum": ["fixed", "response_scaled"]},
            "parallel_differences": {"type": "boolean"},
            "progress": _schema({
                "window_seconds": {"type": "number", "exclusiveMinimum": 0},
                "relative_gain": {"type": "number", "exclusiveMinimum": 0},
                "absolute_gain": {"type": "number", "exclusiveMinimum": 0}}),
            "seconds": {"type": "number", "exclusiveMinimum": 0},
            "residual": {
                "type": "object", "additionalProperties": False,
                "properties": {
                    "aggregation": {"type": "string", "enum": ["equal_view_pooled_rms"]},
                    "asinh": {
                        "type": "object", "additionalProperties": False, "required": ["id_vg"],
                        "properties": {"id_vg": {
                            "type": "object", "additionalProperties": False,
                            "required": ["weight", "floor_ratio"],
                            "properties": {
                                "weight": {"type": "number", "exclusiveMinimum": 0},
                                "floor_ratio": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
                            },
                        }},
                    },
                },
            },
            "log_parameters": strings, "linear_parameters": strings,
            "junction_parameterization": {
                "type": "string", "enum": ["CFD", "CDSO"],
                "description": "可选结电容总量/份额坐标；同时选择CJ0与该常量，bounds仍是原始物理参数边界。"},
            "diff_step": number, "diff_steps": values,
            "max_nfev": {"type": "integer", "minimum": 1},
            "ftol": number, "xtol": number, "gtol": number,
        }, ["parameters", "bounds"])
        definitions = [
            ("gan_query", "读取当前事实、卡、视图、参数或已有响应诊断；不启动仿真。", False,
             _schema({"kind": {"type": "string", "enum": ["overview", "views", "card", "parameters", "history", "compare", "residuals", "diagnostics", "structure", "charge_hypotheses"]},
                      "card": string, "other_card": string, "names": strings, "view_ids": strings,
                      "limit": {"type": "integer"}}, ["kind"])),
            ("gan_knowledge", "按自然语言检索 ASM 参数、方程机制与校准方法。names 精确查询参数，query 检索当前方法指南；返回当前母卡值、任务可调性与来源。搜索窗口由当前数据、硬域和探针决定，知识不提供历史答案数值。", False,
             _schema({"query": string, "names": strings, "card": string, "limit": {"type": "integer"}})),
            ("gan_evidence", "按绝对路径读取任务证据或本项目源码；只读，长文件按行分页。", False,
             _schema({"path": string, "offset": {"type": "integer"}, "limit": {"type": "integer"}}, ["path"])),
            ("gan_fit", "必须显式指定parent_card候选ID：initial/working/best/formal_best/action-xxxx；理由中的母卡描述不代替该字段，不接受文件路径。seconds是申请上限，由宿主按剩余额度分配并记录。提交一次真实数值拟合，默认solver=least_squares、difference_mode=fixed；有尺度或停滞证据时显式选择response_scaled、auto或bounded_irls。parallel_differences默认true，在现有workers内并行独立探针；progress默认window_seconds=300、relative_gain=0.001、absolute_gain=1e-8；大联合组按实测Jacobian耗时通常显式设600至1200秒以容纳多轮求解，按搜索loss的实测改善退出低收益窗口。实际算法序列见execution_contract与solver_diagnostics。" + fit_backend_note + "返回父图执行，结束后按当前任务全视图评分并交回同一会话。plan包含parameters,bounds,selection,seconds，可选log_parameters,linear_parameters,diff_steps,max_nfev；可显式设置residual.asinh.id_vg={weight:正数,floor_ratio:(0,1]}，按选中Id–Vg参考曲线尺度增加signed asinh搜索项，正式任务评分与验收不变，实际尺度和loss分项见phase回执。bounds是参数到[下界,上界]。selection可用families/view_ids/auxiliary/stride；拟合默认按candidate_policy选图，joint默认同时包含正式与辅助；false仅正式，true仅辅助，null两类；显式view_ids不能被其他筛选条件排除；ID从gan_query views读取，不猜测。", True,
             _schema({"parent_card": string, "plan": plan, "overrides": values,
                      "backend": {"type": "string", "enum": backends,
                                  "description": fit_backend_note},
                      **common}, ["parent_card", "plan", "reason"])),
            ("gan_evaluate", "评价一张完整母卡及显式参数覆盖，可指定selection做探针。省略selection为当前任务全部原始视图；" +
             ("本任务仅使用ngspice。" if final_backend == "ngspice" else "默认ngspice，native为独立原生核对。") + "已有同卡有效响应复用。", True,
             _schema({"parent_card": string, "overrides": values, "selection": selection,
                      "backend": {"type": "string", "enum": backends}, **common}, ["reason"])),
            ("gan_run_script", "script为先用write_file保存的/analysis/*.py路径，不是源码。离线分析直接返回当前内层会话，不提交业务动作。分析不启动仿真；需要新响应时用gan_fit/gan_evaluate。文件工具的/analysis、/conversation_history是虚拟路径；Python中用CASE1_CONTEXT_ROOT环境变量解析真实目录，目标清单用CASE1_INPUT_MANIFEST。", False,
             _schema({"script": string, "argv": strings, "seconds": number, **common}, ["script", "reason"])),
            ("gan_finish", f"按当前任务budget.finish_eligible提议结束。完整{final_backend}达到显式acceptance_targets可立即结束；未达标时遵守任务预算合同。接受后按final_backend完整评价；新核对失败仍交付已有有效{final_backend}最优卡并保留失败。局部收敛或ngspice达标不能冒称原生通过。", True,
             _schema({"reason": string, "unresolved": strings}, ["reason"])),
            ("gan_recover", "读取已保存任务/错误状态；retry只针对确定失败的同一动作，保持累计时间与费用。", True,
             _schema({"action": {"type": "string", "enum": ["inspect", "retry"]}, "reason": string}, ["action"])),
        ]
        if self.discovery_enabled:
            definitions.append((
                "gan_structure",
                "提交基于当前数据的结构判断。先 gan_query kind=structure。test_series_inductance 用 inductances_H 指定数据推导的电感正值（H）；port_policy=all_three时补齐Lg/Ld/Ls，未提供端子依据当前响应估计，三个端口都可联合优化。test_pure 移除全部外加电感。两者固定母卡全部 ASM 参数，用同一 ngspice 全视图作对照并返回实际结果。retain_core 记录当前不扩展的证据。必须给出 evidence、expected 和 refutation；不能从历史卡取得数值。",
                True, _schema({"parent_card": string,
                    "decision": {"type": "string", "enum": ["test_series_inductance", "test_pure", "retain_core"]},
                    "inductances_H": values, "refutation": string, **common},
                    ["parent_card", "decision", "reason", "evidence", "expected", "refutation"])))
        return [{"name": name, "description": description, "mutating": mutating, "parameters": schema}
                for name, description, mutating, schema in definitions]

    def decision(self, event_id: str) -> dict[str, Any] | None:
        return next((copy.deepcopy(x) for x in self._state["decisions"] if x["event_id"] == event_id), None)

    def _validate_changes(self, parent: dict, changes: dict[str, float]) -> dict[str, float]:
        definitions = catalog(self._candidate_manifest(parent))
        unknown = set(changes) - self._adjustable_names(definitions)
        if unknown:
            raise ValueError(f"Fixed, discrete, instance or unknown parameters: {sorted(unknown)}")
        card = {**parent["parameters"], **{name: float(value) for name, value in changes.items()}}
        validate_card(card, definitions)
        return card

    def _validate_plan(self, arguments: dict[str, Any], model_budget: dict) -> dict[str, Any]:
        args = copy.deepcopy(arguments)
        if not args.get("parent_card"):
            raise ValueError("gan_fit requires explicit parent_card: initial, working, best or a candidate ID; the reason text does not select a card")
        parent = self._candidate(args["parent_card"])
        definitions = catalog(self._candidate_manifest(parent))
        adjustable = self._adjustable_names(definitions)
        args["parent_card"] = parent["id"]
        card = self._validate_changes(parent, args.get("overrides", {}))
        plan = args["plan"]
        if "target_nrmse" in plan:
            raise ValueError("Do not reuse a historical pass threshold; choose a bounded real fit and review its full result")
        names = plan.get("parameters", [])
        if not names or len(set(names)) != len(names) or not set(names) <= adjustable:
            raise ValueError("Select a nonempty unique set of adjustable parameters")
        bounds = plan.get("bounds", {})
        if set(bounds) != set(names):
            raise ValueError("bounds must contain exactly the selected parameters")
        bound_errors = []
        for name in names:
            if name not in bounds or len(bounds[name]) != 2:
                bound_errors.append(f"Missing [lower, upper] bounds for {name}")
                continue
            lo, hi = map(float, bounds[name])
            if not math.isfinite(lo) or not math.isfinite(hi) or not lo < hi:
                bound_errors.append(f"Invalid finite bounds for {name}")
                continue
            for value in [lo, hi]:
                try:
                    validate_card({**card, name: value}, definitions)
                except ValueError as error:
                    bound_errors.append(str(error))
            if not lo <= card[name] <= hi:
                bound_errors.append(f"{name} actual start {card[name]} is outside requested bounds; use explicit overrides to change the seed")
        if bound_errors:
            raise ValueError("Invalid fit bounds: " + "; ".join(dict.fromkeys(bound_errors)))
        for name in plan.get("log_parameters", []):
            if name not in names or bounds[name][0] <= 0:
                raise ValueError(f"Log coordinate requires a selected positive interval: {name}")
        if set(plan.get("linear_parameters", [])) - set(names):
            raise ValueError("linear_parameters must be selected parameters")
        if set(plan.get("linear_parameters", [])) & set(plan.get("log_parameters", [])):
            raise ValueError("A parameter cannot use both linear and log coordinates")
        if set(plan.get("diff_steps", {})) - set(names):
            raise ValueError("diff_steps must refer to selected parameters")
        from fitting import (residual_definition, resolved_selection, validate_residual_options,
                               validate_solver_options)
        from junction_fit import validate_junction_parameterization

        validate_junction_parameterization(plan, card)
        residual = validate_residual_options(plan.get("residual"))
        plan["residual"] = residual
        backend = args.get("backend", "ngspice")
        if backend not in {"ngspice", "native"}:
            raise ValueError("Fit backend must be ngspice or native")
        default_auxiliary = None if task_candidate_policy(self.manifest) == "joint" else False
        plan["selection"] = {"auxiliary": default_auxiliary, **plan.get("selection", {})}
        plan.update(validate_solver_options(plan))
        selected = self._selected(plan["selection"])
        if backend == "native" and any(view["family"] != "pulse" for view in selected):
            raise ValueError("Native fitting currently requires a Pulse-only selection")
        budget = self.budget(model_budget)
        available = budget["native_fit_available_seconds" if backend == "native" else "fit_available_seconds"]
        requested = float(plan.get("seconds", min(120., available)))
        if not math.isfinite(requested) or requested <= 0 or available <= 0:
            raise ValueError(f"No positive fit budget: requested={requested:.1f}, available={max(0., available):.1f}")
        plan["requested_seconds"] = requested
        plan["seconds"] = min(requested, available)
        if "asinh" in residual:
            residual_definition(selected, residual, profile=scoring_profile(self.manifest))
        plan["resolved_selection"] = resolved_selection(self.manifest, selected)
        args["execution_contract"] = {
            "schema_version": 1, "parent_card": parent["id"], "backend": backend,
            "parameters": list(names), "solver": plan["solver"],
            "difference_mode": plan["difference_mode"],
            "parallel_differences": plan["parallel_differences"],
            "progress": copy.deepcopy(plan["progress"]),
            "junction_parameterization": plan.get("junction_parameterization"),
            "selection": copy.deepcopy(plan["selection"]),
            "resolved_selection": copy.deepcopy(plan["resolved_selection"]),
            "residual": copy.deepcopy(residual),
        }
        return args

    def _structure_diagnostics(self, candidate: dict) -> dict:
        if not self.discovery_enabled:
            raise ValueError("This task does not enable structure discovery")
        path = self.root / "diagnostics" / f"structure-{candidate['id']}.json"
        if not path.is_file():
            from case2_structure_diagnostics import analyze_structure
            predictions = None
            if candidate.get("responses_path"):
                with np.load(candidate["responses_path"], allow_pickle=False) as saved:
                    predictions = {name: saved[name] for name in saved.files}
            report = analyze_structure(self.manifest, predictions)
            report.update(card=candidate["id"], model=candidate.get("model", self.complete_model),
                          evidence_path=str(path), responses_path=candidate.get("responses_path"),
                          created_epoch=time.time())
            write_json(path, report)
        report = read_json(path)
        # Keep the decisive bias comparisons visible before tool-output eviction;
        # full matrix fits remain in the linked evidence file.
        per_bias = []
        fit_keys = ("status", "omega_coefficient_H", "train_omega_coefficient_H",
                    "heldout_capacitive_rmse_ohm", "heldout_mixed_rmse_ohm",
                    "heldout_relative_improvement")
        for view in report.get("views", []):
            index = view["port_order"].index("g") + 1
            component = f"z{index}{index}"
            row = {"view_id": view["view_id"], "conditions": view["conditions"],
                   "input_matrix_component": component,
                   "reference_conversion": view["reference_conversion"]}
            for source in ("reference", "reference_minus_prediction"):
                if source in view:
                    fit = view[source]["matrix"][component]
                    row[source] = {key: fit[key] for key in fit_keys if key in fit}
                    row[source]["offdiagonal_nonreciprocity_rms_ohm"] = view[source].get(
                        "offdiagonal_nonreciprocity_rms_ohm")
            per_bias.append(row)
        cross_bias = {}
        aggregate_keys = ("status", "positive_heldout_supported_views",
                          "median_omega_coefficient_H", "range_omega_coefficient_H")
        for source, groups in report.get("cross_bias", {}).items():
            cross_bias[source] = []
            for group in groups:
                item = {key: group[key] for key in (
                    "comparison", "context", "distinct_biases",
                    "range_offdiagonal_nonreciprocity_rms_ohm") if key in group}
                for section in ("matrix", "approximate_branches"):
                    item[section] = {name: {key: values[key] for key in aggregate_keys if key in values}
                                     for name, values in group.get(section, {}).items()}
                cross_bias[source].append(item)
        return {key: report[key] for key in (
                    "card", "model", "evidence_path", "responses_path", "created_epoch",
                    "schema_version", "status", "mode", "method", "limitations")
                if key in report} | {"cross_bias": cross_bias, "per_bias_input_trends": per_bias,
                                    "three_port_template": report.get("three_port_template"),
                                    "port_policy": self.task["structure_discovery"].get("port_policy", "evidence_subset"),
                                    "full_matrix_fits": str(path)}

    def _validate_structure(self, arguments: dict) -> dict:
        if not self.discovery_enabled:
            raise ValueError("The task does not permit structural proposals")
        args = copy.deepcopy(arguments)
        parent = self._candidate(args.get("parent_card"))
        if not args.get("parent_card"):
            raise ValueError("A structural decision requires explicit parent_card")
        args["parent_card"] = parent["id"]
        self._candidate_manifest(parent)
        if parent.get("backend") != "ngspice" or not parent.get("full_evaluation"):
            raise ValueError("First evaluate this parent on all ngspice views for a paired same-engine comparison")
        for field in ("reason", "expected", "refutation"):
            if not isinstance(args.get(field), str) or not args[field].strip():
                raise ValueError(f"A structural hypothesis requires a nonempty {field}")
        if (not isinstance(args.get("evidence"), list) or not args["evidence"]
                or not all(isinstance(item, str) and item.strip() for item in args["evidence"])):
            raise ValueError("A structural hypothesis requires current-data evidence references")
        diagnostic = self.root / "diagnostics" / f"structure-{parent['id']}.json"
        if not diagnostic.is_file():
            raise ValueError("Read gan_query kind=structure for the same parent before proposing a circuit")
        args["diagnostic_path"] = str(diagnostic)
        decision = args.get("decision")
        if decision not in {"test_series_inductance", "test_pure", "retain_core"}:
            raise ValueError("Unknown structural decision")
        supplied = args.get("inductances_H", {})
        if decision == "test_series_inductance":
            if not isinstance(supplied, dict) or not supplied or not set(supplied) <= set(INDUCTANCE_NAMES):
                raise ValueError("Supply a nonempty subset of Lg, Ld, Ls in inductances_H")
            values = {name: float(value) for name, value in supplied.items()}
            if any(not math.isfinite(value) or value <= 0 for value in values.values()):
                raise ValueError("Every proposed inductance must be finite and strictly positive in H")
            if self.task["structure_discovery"].get("port_policy") == "all_three":
                from case2_structure_diagnostics import complete_series_inductances
                completed = complete_series_inductances(
                    read_json(diagnostic), values,
                    current={name: value for name, value in parent["parameters"].items()
                             if name in INDUCTANCE_NAMES},
                )
                values = completed["inductances_H"]
                args["inductance_completion"] = completed["completion"]
            model = model_contract({"task": {"model": {
                "kind": SERIES_MODEL, "bulk_connection": "external",
                "active_inductances": list(values)}}})
            args["inductances_H"] = values
        else:
            if supplied:
                raise ValueError("A pure-core decision cannot contain inductance values")
            args["inductances_H"] = {}
            model = {"kind": "asm101"}
            if decision == "retain_core" and parent.get("model", self.complete_model)["kind"] != "asm101":
                raise ValueError("Use test_pure to test removing an existing external circuit")
        proposed = {name: value for name, value in parent["parameters"].items()
                    if name not in INDUCTANCE_NAMES}
        proposed.update(args["inductances_H"])
        validate_card(proposed, catalog(manifest_with_model(self.manifest, model)))
        if decision != "retain_core" and model == parent.get("model", self.complete_model) and proposed == parent["parameters"]:
            raise ValueError("This circuit has already been evaluated; use the saved evidence")
        args["proposed_model"] = model
        return args

    def _native_rejection(self, candidate: dict) -> dict | None:
        """Match a rejected full validation by its actual complete model, not action label."""
        for item in reversed(self._state.get("native_validations", [])):
            if item["status"] != "rejected":
                continue
            tested = self._state["candidates"][item["parent_card"]]
            if (tested["parameters"] == candidate["parameters"]
                    and tested.get("model", self.complete_model) == candidate.get("model", self.complete_model)):
                return item
        return None

    def _finish_parent(self) -> dict:
        native, _ = self._final_candidates(self.config.get("final_backend", "ngspice"))
        accepted = self._preferred_final_candidate(native)
        if accepted and self._meets_targets(accepted):
            return accepted
        attempted = set(self._state.get("finalization_attempts", []))
        available = [candidate for candidate in self._state["candidates"].values()
                     if candidate.get("backend") == "ngspice" and candidate.get("full_evaluation")
                     and candidate["id"] not in attempted and not self._native_rejection(candidate)]
        best = min(available, key=self._candidate_rank, default=None)
        if best and (accepted is None or self._candidate_rank(best) < self._candidate_rank(accepted)):
            return best
        if accepted:
            return accepted
        raise ValueError(f"No untried complete candidate remains for final {self.config.get('final_backend', 'ngspice')} validation")

    def _selected(self, selection: dict) -> list[dict]:
        from fitting import select_views
        views = select_views(self.manifest, selection)
        if not views:
            raise ValueError("The selection contains no views")
        return views

    def call_tool(self, name: str, arguments: dict, model_budget: dict | None = None, *,
                  host_initiated: bool = False) -> dict:
        from .tool_contract import validate_tool_arguments
        public_arguments = ({key: value for key, value in arguments.items()
                             if key not in {"initiated_by", "finish_reason"}}
                            if host_initiated else arguments)
        validate_tool_arguments(name, public_arguments, self.tool_schemas())
        args = copy.deepcopy(arguments)
        budget = model_budget or {}
        if name == "gan_query":
            return self._query(args, budget)
        if name == "gan_knowledge":
            return self._knowledge(args)
        if name == "gan_evidence":
            return self._evidence(args)
        if name == "gan_recover" and args["action"] == "inspect":
            return {"status": self._state["status"], "pending": self._state["pending"],
                    "last_result": self._state["last_result"], "budget": self.budget(budget)}
        if self._state["terminal"]:
            raise ValueError("This task is already terminal")
        if self._state["pending"]:
            raise ValueError("A submitted task is pending; inspect or reconcile it before another submission")
        if name == "gan_run_script":
            return self._run_analysis(args, budget)
        if name == "gan_fit":
            args = self._validate_plan(args, budget)
        elif name == "gan_structure":
            args = self._validate_structure(args)
        elif name == "gan_evaluate":
            parent = self._candidate(args.get("parent_card"))
            self._validate_changes(parent, args.get("overrides", {}))
            args["parent_card"] = parent["id"]
            if args.get("selection"):
                self._selected(args["selection"])
            current = self.budget(budget)
            if min(current["wall_remaining_seconds"], current["numerical_remaining_seconds"]) <= self.config["final_reserve_seconds"]:
                raise ValueError("Search time is exhausted; the remaining budget is reserved for final evaluation")
        elif name == "gan_finish":
            current = self.budget(budget)
            if not current["finish_eligible"]:
                reason = ("finish_requires_target_or_budget" if self.task.get("completion_policy") == "target_or_deadline"
                          else "normal_finish_requires_90_percent")
                return {"decision_committed": False, "accepted": False, "reason": reason,
                        "budget": current, "instruction": "继续选择有证据的行动；不要空等或重复仿真凑额度。"}
            if not self._state["best"]:
                raise ValueError("No complete formally evaluated candidate is available")
            if self.task.get("completion_policy") != "target_or_deadline" and self._state["successful_fits"] < 1:
                raise ValueError("This acceptance task requires a real model-selected fit before normal completion")
            args["parent_card"] = self._finish_parent()["id"]
        elif name == "gan_recover" and args["action"] == "retry":
            last = self._state["last_result"]
            if not last or last.get("status") != "failed":
                raise ValueError("Retry requires a known failed action")
            previous = read_json(Path(last["job_path"]))
            name, args = previous["tool"], previous["arguments"]
            if name == "gan_fit":
                args = self._validate_plan(args, budget)
        else:
            raise ValueError(f"Unknown tool {name}")
        self._state["review_count"] += 1
        job_id = f"action-{self._state['review_count']:04d}"
        committed = {"decision_committed": True, "event_id": self._state["event_id"],
                     "action": name, "tool": name, "arguments": copy.deepcopy(args),
                     "reason": args.get("reason", ""), "job_id": job_id, "submitted_epoch": time.time()}
        if name == "gan_fit":
            committed["resolved_selection"] = copy.deepcopy(args["plan"]["resolved_selection"])
        if args.get("initiated_by") == "host":
            committed["initiated_by"] = "host"
        self._state["pending"] = {"id": job_id, "tool": name, "arguments": args, "status": "queued"}
        self._state["decisions"].append(committed)
        self._save()
        return committed

    def _run_analysis(self, args: dict, model_budget: dict) -> dict:
        supplied = args.get("script")
        if not isinstance(supplied, str) or not supplied.strip():
            raise ValueError("gan_run_script requires script: the saved /analysis/*.py path, not source code")
        script = self.root / "context" / supplied.lstrip("/")
        if not script.resolve().is_relative_to((self.root / "context/analysis").resolve()) or script.suffix != ".py":
            raise ValueError("Analysis scripts must be .py files under /analysis/")
        if not script.is_file():
            raise ValueError("Write the analysis script before submitting it")
        seconds = float(args.get("seconds", 60.))
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("Analysis seconds must be finite and positive")
        seconds = min(seconds, self.budget(model_budget)["wall_remaining_seconds"] - self.config["final_reserve_seconds"])
        if seconds <= 0:
            raise ValueError("No task time remains for analysis")
        output = self.root / "analysis-runs" / uuid.uuid4().hex[:12]
        output.mkdir(parents=True)
        snapshot = output / "script.py"
        shutil.copyfile(script, snapshot)
        args = {**args, "script": str(script.resolve()), "executed_script": str(snapshot), "seconds": seconds}
        write_json(output / "request.json", args)
        started = time.monotonic()
        command = [sys.executable, str(snapshot), *args.get("argv", [])]
        if self.config.get("evidence_scope") == "task":
            command = [sys.executable, str(CODE_ROOT / "gan_agent/task_analysis.py"),
                       "--root", str(self.root), "--code", str(CODE_ROOT),
                       str(snapshot), *args.get("argv", [])]
        with (output / "console.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command,
                cwd=self.root, env=worker_environment(self.root), stdout=log,
                stderr=subprocess.STDOUT, start_new_session=True)
            while process.poll() is None:
                stopped = (self.root / "STOP").exists() or (self.root / "user-stop.json").exists()
                remaining = seconds - (time.monotonic() - started)
                if stopped or remaining <= 0:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                    break
                try:
                    process.wait(timeout=min(1., remaining))
                except subprocess.TimeoutExpired:
                    continue
        result = {"status": "completed" if process.returncode == 0 else "failed",
                  "decision_committed": False, "script": args["script"],
                  "executed_script": str(snapshot), "exit_code": process.returncode, "output": (output / "console.log").read_text()[-16000:],
                  "result_path": str(output / "result.json"), "log_path": str(output / "console.log"),
                  "usage": {"numeric_seconds": 0., "elapsed_seconds": time.monotonic() - started}}
        write_json(output / "result.json", result)
        return result

    def _query(self, args: dict, budget: dict) -> dict:
        kind = args["kind"]
        if kind == "overview":
            return self.packet(budget)
        if kind == "history":
            return {"decisions": self._state["decisions"],
                    "results": [self._result_summary(row) for row in self._state["results"]],
                    "candidates": [self._brief(x) for x in self._state["candidates"].values()]}
        if kind == "views":
            selected = set(args.get("view_ids", []))
            return {"views": [{"id": v["id"], "family": v["family"], "auxiliary": v["auxiliary"],
                               "simulation": v["simulation"], "columns": v["columns"], "quality": v["quality"]}
                              for v in self.manifest["views"] if not selected or v["id"] in selected]}
        candidate = self._candidate(args.get("card"))
        if kind == "parameters":
            return self._knowledge({"names": args.get("names", []), "card": candidate["id"], "limit": 300})
        if kind == "card":
            return copy.deepcopy(candidate)
        if kind == "diagnostics":
            result = self._diagnostics(candidate, args)
            if self.discovery_enabled:
                result["structure_evidence"] = {"query": "gan_query kind=structure",
                                                "guide": "/guides/structure_discovery.md"}
            return result
        if kind == "structure":
            return self._structure_diagnostics(candidate)
        if kind == "charge_hypotheses":
            from charge_hypotheses import analyze_charge_hypotheses
            path = self.root / "diagnostics" / f"charge-{candidate['id']}.json"
            if not path.is_file():
                predictions = None
                if candidate.get("responses_path"):
                    with np.load(candidate["responses_path"], allow_pickle=False) as stored:
                        predictions = {name: stored[name] for name in stored.files}
                result = analyze_charge_hypotheses(
                    self._candidate_manifest(candidate), candidate["parameters"], predictions)
                result.update(parent_card=candidate["id"], evidence_path=str(path))
                write_json(path, result)
            return read_json(path)
        if kind == "compare":
            other = self._candidate(args.get("other_card", "best"))
            return {"left": candidate["id"], "right": other["id"],
                    "differences": [{"parameter": k, "left": candidate["parameters"].get(k), "right": other["parameters"].get(k)}
                                    for k in sorted(candidate["parameters"].keys() | other["parameters"].keys())
                                    if candidate["parameters"].get(k) != other["parameters"].get(k)],
                    "left_model": candidate.get("model"), "right_model": other.get("model"),
                    "left_score": candidate.get("score"), "right_score": other.get("score")}
        if kind == "residuals":
            if not candidate.get("score_path"):
                raise ValueError("This candidate has not been evaluated")
            result = read_json(Path(candidate["score_path"]))
            return {"card": candidate["id"],
                    "score": {key: result[key] for key in ("aggregation", "scored", "auxiliary", "joint", "per_view")},
                    "score_path": candidate["score_path"], "responses_path": candidate["responses_path"],
                    "manifest": str(self.root / "input/manifest.json")}
        raise ValueError(f"Unknown query kind {kind}")

    def _knowledge(self, args: dict) -> dict:
        from .method_knowledge import search_knowledge

        current = self._candidate(args.get("card"))
        definitions = catalog(self._candidate_manifest(current))
        return search_knowledge(
            args.get("query", ""), definitions=definitions, parameters=current["parameters"],
            adjustable_names=self._adjustable_names(definitions), names=args.get("names"),
            limit=int(args.get("limit", 8)), case=self.task["case"],
        )

    def _evidence(self, args: dict) -> dict:
        path = Path(args["path"]).expanduser().resolve()
        allowed = [self.root, CODE_ROOT, *map(Path, self.config.get("evidence_roots", []))]
        if not any(path.is_relative_to(p.resolve()) for p in allowed):
            raise ValueError("Evidence path is outside this task, its source evidence and project code")
        from .task_evidence import excluded_from_task

        if self.config.get("evidence_scope") == "task" and excluded_from_task(path, CODE_ROOT):
            raise ValueError("Legacy experiment records are outside this task's evidence scope")
        if path.suffix.lower() not in {".json", ".jsonl", ".py", ".md", ".txt", ".log", ".sp", ".va", ".xml", ".csv", ".toml"}:
            raise ValueError("Read numeric arrays using a task analysis script; this tool reads text evidence")
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        offset = max(0, int(args.get("offset", 0)))
        limit = max(1, min(int(args.get("limit", 240)), 1000))
        return {"path": str(path), "offset": offset, "total_lines": len(lines),
                "text": "\n".join(lines[offset:offset+limit])}

    def review_finish(self, review: dict) -> None:
        if not self._state["pending"] or self._state["pending"]["tool"] != "gan_finish":
            raise ValueError("No finish proposal is pending")
        self._state["pending"]["outer_review"] = review
        self._save()

    def _next_event(self, result: dict) -> None:
        if self._state["status"] == "awaiting_recovery":
            self._state["status"] = "running"
        self._state["last_result"] = result
        self._state["results"].append(result)
        self._state["pending"] = None
        self._state["event_id"] = f"case1-event-{len(self._state['results'])+1:06d}"
        self._save()

    def execute_pending(self, model_budget: dict | None = None) -> dict:
        if (self.root / "STOP").exists() or (self.root / "user-stop.json").exists():
            return self.stop("Explicit user stop", status="user_stopped")
        pending = self._state["pending"]
        if not pending:
            return self.inspect()
        job_id, tool, args = pending["id"], pending["tool"], pending["arguments"]
        output = self.root / "jobs" / job_id
        output.mkdir(parents=True, exist_ok=True)
        if tool == "gan_finish" and "outer_review" not in pending:
            raise ValueError("Normal finish requires the outer review")
        if tool == "gan_finish" and pending["outer_review"].get("accept") is not True:
            self._next_event({"status": "finish_declined", "job_id": job_id,
                              "outer_review": pending["outer_review"], "usage": {"numeric_seconds": 0.}})
            if args.get("finish_reason") == "budget":
                return self.stop("Budget finalization rejected: " + pending["outer_review"]["reason"], status="stopped_error")
            return self.inspect()
        budget = self.budget(model_budget)
        if tool == "gan_finish" and not budget["finish_eligible"]:
            raise ValueError("Finish requires verified explicit targets or the task's budget closing window")
        parent = self._candidate(args.get("parent_card", "best" if tool == "gan_finish" else "working"))
        job = {"id": job_id, "tool": tool, "arguments": args, "parent": copy.deepcopy(parent),
               "output_dir": str(output), "protocol": self.protocol, "metric": self.metric}
        job_path = output / "job.json"
        result_path = output / "result.json"
        if not job_path.exists():
            write_json(job_path, job)
        if result_path.exists():
            result = read_json(result_path)
        elif (output / "failed.json").exists():
            result = read_json(output / "failed.json")
        elif budget["wall_remaining_seconds"] <= 0:
            return self.stop("task_wall_budget_exhausted")
        elif pending.get("status") == "running":
            pid = pending.get("pid")
            if pid and Path(f"/proc/{pid}").exists():
                execution_deadline = pending.get("execution_deadline", self._state["deadline"] - (
                    self.config["final_reserve_seconds"] if tool != "gan_finish" else 0.))
                if time.time() >= execution_deadline:
                    self._cancel_pending("Recovered worker reached its original execution deadline")
                else:
                    self._state["status"] = "awaiting_recovery"
                    self._save()
                    return self.inspect()
            if result_path.exists():
                result = read_json(result_path)
            elif (output / "failed.json").exists():
                result = read_json(output / "failed.json")
            else:
                result = {"status": "failed", "error": "Previous owned worker exited without a result; inspect logs before retry",
                          "usage": {"numeric_seconds": max(0., time.time()-pending.get("started_epoch", time.time()))}}
        else:
            command = [sys.executable, "-m", "gan_agent.jobs", "--root", str(self.root), "--job", str(job_path)]
            limit = min(budget["wall_remaining_seconds"], budget["numerical_remaining_seconds"])
            if tool != "gan_finish":
                limit -= self.config["final_reserve_seconds"]
            if limit <= 0:
                self._next_event({"status": "failed", "job_id": job_id, "tool": tool,
                                  "error": "No search budget remains after the final evaluation reserve",
                                  "job_path": str(job_path), "usage": {"numeric_seconds": 0.}})
                return self.inspect()
            job["execution_deadline"] = time.time() + limit
            write_json(job_path, job)
            env = worker_environment(self.root)
            started = time.monotonic()
            with (output / "console.log").open("w", encoding="utf-8") as log:
                process = subprocess.Popen(command, cwd=self.root, env=env, stdout=log,
                                           stderr=subprocess.STDOUT, start_new_session=True)
                started_epoch = time.time()
                pending.update(status="running", pid=process.pid, started_epoch=started_epoch,
                               execution_deadline=job["execution_deadline"])
                self._save()
                stop_requested = False
                termination_reason = None
                while True:
                    stop_requested = (self.root / "STOP").exists() or (self.root / "user-stop.json").exists()
                    remaining = limit - (time.monotonic() - started)
                    if stop_requested or remaining <= 0:
                        termination_reason = "user_stop" if stop_requested else "execution_deadline"
                        os.killpg(process.pid, signal.SIGTERM)
                        try:
                            process.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, signal.SIGKILL)
                            process.wait()
                        returncode = -signal.SIGTERM
                        break
                    try:
                        returncode = process.wait(timeout=min(1., remaining))
                        break
                    except subprocess.TimeoutExpired:
                        continue
            elapsed = time.monotonic()-started
            if returncode == 0 and result_path.exists():
                result = read_json(result_path)
            elif (output / "failed.json").exists():
                result = {**read_json(output / "failed.json"), "exit_code": returncode,
                          "timed_out": returncode == -signal.SIGTERM}
            else:
                result = {"status": "failed", "exit_code": returncode,
                          "error": (output / "console.log").read_text()[-8000:],
                          "usage": {"numeric_seconds": elapsed}, "timed_out": returncode == -signal.SIGTERM}
            if "timed_out" in result:
                result["timed_out_scope"] = "worker_termination"
            if termination_reason:
                result["host_termination_reason"] = termination_reason
            write_json(result_path, result)
        result.update(job_id=job_id, tool=tool, job_path=str(job_path), result_path=str(result_path))
        self._state["numerical_used_seconds"] += float(result.get("usage", {}).get("numeric_seconds", 0.))
        if tool == "gan_fit":
            plan = args["plan"]
            result["method_evidence"] = {
                "job_id": job_id, "parent_card": parent["id"],
                "parameters": plan["parameters"], "selection": plan["selection"],
                "solver": plan.get("solver", "least_squares"),
                "difference_mode": plan.get("difference_mode", "fixed"),
                "junction_parameterization": plan.get("junction_parameterization"),
                "fit_stop": result.get("fit_stop"), "status": result.get("status"),
                "execution_verified": result.get("execution_contract", {}).get("verified", False),
                "applied_method": {key: value for key, value in
                                   result.get("execution_contract", {}).get("applied", {}).items()
                                   if key in {"solver", "solver_policy", "solver_sequence", "difference_mode",
                                              "junction_parameterization", "backend", "result_path"}},
                "conclusion_scope": "This parent, selected views and executed method only; a local stop is not a physical lower bound",
            }
        validation_backend = (self.config.get("final_backend", "ngspice") if tool == "gan_finish"
                              else args.get("backend", "ngspice"))
        full_validation = (tool == "gan_finish" or tool == "gan_evaluate" and (
            not args.get("selection") or self._selected(args["selection"]) == self.manifest["views"]))
        if validation_backend == "native" and full_validation and not args.get("overrides"):
            accepted = result.get("status") == "completed" and result.get("full_evaluation")
            outcome = ("accepted" if accepted else "rejected"
                       if result.get("error_type") == "CandidateSimulationFailure" else "failed")
            self._state.setdefault("native_validations", []).append({
                "parent_card": parent["id"], "job_id": job_id, "status": outcome,
                "error_type": result.get("error_type"), "error": result.get("error"),
                "result_path": str(result_path),
            })
        if tool == "gan_finish":
            attempts = self._state.setdefault("finalization_attempts", [])
            if parent["id"] not in attempts:
                attempts.append(parent["id"])
        write_json(result_path, result)
        if result.get("status") in {"completed", "success", "ok"} and result.get("card_path"):
            candidate_id = job_id
            candidate = self._record_candidate(candidate_id, parent, result)
            self._state["working"] = candidate_id
            if result.get("formal_alternative"):
                self._record_candidate(job_id + "-formal", parent, result["formal_alternative"])
            if tool == "gan_fit" and candidate.get("full_evaluation"):
                self._state["successful_fits"] += 1
        if tool == "gan_structure" and result.get("status") == "completed":
            self._state["structure_assessment"] = {
                "job_id": job_id, "decision": args["decision"], "parent_card": parent["id"],
                "evidence": args["evidence"], "diagnostic_path": args["diagnostic_path"],
                "result_path": str(result_path), "result": result.get("structure_test", result.get("structure_assessment"))}
        if tool == "gan_finish":
            final_candidates, rejected = self._final_candidates(self.config.get("final_backend", "ngspice"))
            if final_candidates:
                final_best = self._preferred_final_candidate(final_candidates)
                is_budget_finish = args.get("finish_reason") == "budget"
                self._state.update(status="stopped_budget" if is_budget_finish else "completed", terminal=True)
                failure = None
                if result.get("status") not in {"completed", "success", "ok"} or not any(
                        item["id"] == job_id for item in final_candidates):
                    failure = {key: result[key] for key in
                               ("job_id", "status", "error", "error_type", "job_path", "result_path",
                                "simulation_context", "host_termination_reason") if key in result}
                self._write_delivery(
                    final_best,
                    "budget_finish_after_outer_review" if is_budget_finish else "normal_finish_after_outer_review",
                    finalization_failure=failure, rejected_candidates=rejected,
                )
        self._next_event(result)
        if tool == "gan_finish" and args.get("finish_reason") == "budget" and not self._state["terminal"]:
            remaining = self.budget(model_budget)
            if (len(self._state.get("finalization_attempts", [])) < 3
                    and min(remaining["wall_remaining_seconds"], remaining["numerical_remaining_seconds"]) > 60):
                try:
                    self._finish_parent()
                except ValueError:
                    pass
                else:
                    # Re-enter the existing host finalization path with another complete candidate.
                    return self.inspect()
            return self.stop("Budget final evaluation failed; see " + str(result_path), status="stopped_error")
        if (self.root / "STOP").exists() or (self.root / "user-stop.json").exists():
            return self.stop("Explicit user stop", status="user_stopped")
        return self.inspect()

    def _write_delivery(self, candidate: dict | None, reason: str, *,
                        finalization_failure: dict | None = None,
                        rejected_candidates: list[dict] | None = None) -> None:
        write_json(self.root / "delivery.json", {"status": self._state["status"], "reason": reason,
                   "candidate": self._brief(candidate) if candidate else None,
                   "max_view": candidate.get("max_view") if candidate else None,
                   "max_point": candidate.get("max_point") if candidate else None,
                   "model": candidate.get("model", self.complete_model) if candidate else self.complete_model,
                   "initial_model": self.complete_model,
                   "structure_assessment": self._state.get("structure_assessment"),
                   "metric": self.metric, "protocol": self.protocol,
                   "candidate_policy": task_candidate_policy(self.manifest),
                   "formal_best": self._brief(self._candidate("formal_best")) if self._state.get("formal_best") else None,
                   "auxiliary_score": candidate.get("auxiliary_score") if candidate else None,
                   "joint_score": candidate.get("joint_score") if candidate else None,
                   "final_backend": self.config.get("final_backend", "ngspice"),
                   "verified_backend": candidate.get("backend") if candidate and candidate.get("full_evaluation") else None,
                   "native_verified": bool(candidate and candidate.get("backend") == "native" and candidate.get("full_evaluation")),
                   "successful_fits": self._state["successful_fits"], "budget": self.budget(),
                    "acceptance": {"targets": self.config.get("acceptance_targets", {}),
                                   "comparison": self.config.get("acceptance_comparison", "le"),
                                   "targets_met": self._meets_targets(candidate)
                                   if self.config.get("acceptance_targets") else None},
                    "finalization_failure": finalization_failure,
                    "rejected_final_candidates": rejected_candidates or [],
                   "decision_log": str(self.root / "state.json")})

    def _cancel_pending(self, reason: str) -> None:
        pending = self._state.get("pending")
        if pending and pending.get("status") == "running":
            pid = pending["pid"]
            proc = Path(f"/proc/{pid}")
            try:
                arguments = (proc / "cmdline").read_bytes().split(b"\0")
            except FileNotFoundError:
                arguments = []
            # A restored host may own a worker it did not spawn itself. Only
            # its persisted job and task path authorize cancelling that group.
            if ({b"gan_agent.jobs", b"gan_agent.case1_jobs"}.intersection(arguments)
                    and str(self.root).encode() in arguments):
                try:
                    os.killpg(pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                until = time.monotonic() + 10
                while proc.exists() and time.monotonic() < until:
                    try:
                        if (proc / "stat").read_text().rsplit(") ", 1)[1].split()[0] == "Z":
                            break
                    except FileNotFoundError:
                        break
                    time.sleep(.05)
                else:
                    if proc.exists():
                        try:
                            os.killpg(pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                write_json(self.root / "jobs" / pending["id"] / "cancel.json", {
                    "pid": pid, "reason": reason, "requested_epoch": time.time(),
                })

    def stop(self, reason: str, status: str = "stopped_budget") -> dict:
        self._cancel_pending(reason)
        self._state.update(status=status, terminal=status in TERMINAL, stop_reason=reason)
        self._save()
        candidates, rejected = self._final_candidates(self.config.get("final_backend", "ngspice"))
        selected = self._preferred_final_candidate(candidates)
        self._write_delivery(selected or self._state["candidates"].get(self._state["best"]),
                             reason, rejected_candidates=rejected)
        return self.inspect()

    def inspect(self) -> dict:
        return {"root": str(self.root), "task_id": self.config["task_id"], "status": self._state["status"],
                "terminal": self._state["terminal"], "event_id": self._state["event_id"],
                "review_count": self._state["review_count"], "successful_fits": self._state["successful_fits"],
                "best": self._brief(self._candidate("best")) if self._state["best"] else None,
                "last_result": self._state["last_result"], "budget": self.budget(),
                "delivery": read_json(self.root / "delivery.json") if (self.root / "delivery.json").exists() else None}


# Keep imports from previously published task entry points compatible.
Case1Service = GanService
