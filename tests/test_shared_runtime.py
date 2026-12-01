"""Offline regression checks for the shared runtime and its legacy entry points.

Run with ``python -B -m unittest discover -s tests -v``.  Preparation uses
temporary directories and deliberately unavailable simulator paths.  It must
not launch a simulator, connect to a provider, or reuse saved responses.
"""
from __future__ import annotations

import asyncio
from contextlib import ExitStack, redirect_stdout
import copy
import importlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import runpy
import signal
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/experiments"),
               str(ROOT / "shared"), str(ROOT / "src"), str(ROOT / "nano31/src")]

EXPERIMENT_MODULES = {
    "case1_metrics": "metrics",
    "case1_fit": "fitting",
    "case1_ngspice": "ngspice_backend",
    "case1_backend": "native_backend",
    "case1_solvers": "solvers",
    "case1_diagnostics": "calibration_diagnostics",
    "case1_charge_hypotheses": "charge_hypotheses",
    "case1_junction": "junction_fit",
    "case1_native_fit": "native_fit",
    "case1_finalize_native": "finalize_native",
    "case1_evaluate": "evaluate",
    "case2_student_batch": "batch_runner",
}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def manifest(case: str):
    return read_json(ROOT / "inputs" / case / "manifest.json")


def runtime_fixture(folder: Path) -> Path:
    """A complete configuration whose binaries cannot accidentally execute."""
    path = folder / "runtime.json"
    path.write_text(json.dumps({
        "ngspice_executable": "unavailable/ngspice",
        "osdi_model": "unavailable/asmhemt.osdi",
        "meqlab_home": "unavailable/meqlab",
        "native_support": "unavailable/native-support",
        "pmms_python": sys.executable,
        "display": "", "xauthority": None, "license_guard": None,
    }), encoding="utf-8")
    return path


def forbid_external_work(stack: ExitStack):
    """Fail immediately if a preparation path starts external work."""
    for owner, name in ((subprocess, "Popen"), (subprocess, "run"),
                        (os, "system"), (socket, "create_connection"),
                        (socket.socket, "connect"), (socket.socket, "bind")):
        stack.enter_context(mock.patch.object(
            owner, name, side_effect=AssertionError(f"Unexpected external work: {name}")))
    numpy = importlib.import_module("numpy")
    stack.enter_context(mock.patch.object(
        numpy, "load", side_effect=AssertionError("Cold preparation reused response arrays")))
    for module_name, class_name in (("ngspice_backend", "NgspiceBackend"),
                                    ("native_backend", "NativeBackend")):
        backend = getattr(importlib.import_module(module_name), class_name)
        stack.enter_context(mock.patch.object(
            backend, "evaluate", side_effect=AssertionError("Cold preparation simulated a card")))


class LegacyImports(unittest.TestCase):
    def test_old_modules_are_the_canonical_module_objects(self):
        pairs = {
            "gan_agent.case1_service": "gan_agent.service",
            "gan_agent.case1_jobs": "gan_agent.jobs",
            "gan_agent.case1_native_runtime": "gan_agent.native_runtime",
            **EXPERIMENT_MODULES,
        }
        for old, new in pairs.items():
            with self.subTest(old=old, new=new):
                canonical = importlib.import_module(new)
                legacy = importlib.import_module(old)
                self.assertIs(legacy, canonical)
                self.assertEqual(Path(canonical.__file__).stem, new.rsplit(".", 1)[-1])

    def test_private_helpers_and_monkeypatches_reach_the_implementation(self):
        old = importlib.import_module("case1_metrics")
        new = importlib.import_module("metrics")
        from case1_metrics import _view_data, AGGREGATION

        self.assertIs(_view_data, new._view_data)
        self.assertEqual(AGGREGATION, new.AGGREGATION)
        self.assertEqual(new.score.__module__, "metrics")
        with mock.patch.object(old, "LOG_FLOOR_A", 1e-9):
            self.assertEqual(new.transform_values([0.0], "log10_floor"), [-9.0])
        self.assertEqual(new.LOG_FLOOR_A, 1e-12)
        old_jobs = importlib.import_module("gan_agent.case1_jobs")
        new_jobs = importlib.import_module("gan_agent.jobs")
        self.assertIs(old_jobs._native_view_validity, new_jobs._native_view_validity)

    def test_legacy_classes_alias_real_neutral_implementations(self):
        for module, old_name, new_name in (
                ("gan_agent.service", "Case1Service", "GanService"),
                ("ngspice_backend", "Case1Ngspice", "NgspiceBackend"),
                ("native_backend", "Case1Backend", "NativeBackend")):
            with self.subTest(module=module):
                implementation = importlib.import_module(module)
                new = getattr(implementation, new_name)
                self.assertIs(getattr(implementation, old_name), new)
                self.assertEqual(new.__module__, module)
                self.assertEqual(new.__name__, new_name)

    def test_runtime_alias_when_framework_dependencies_are_installed(self):
        missing = [name for name in ("deepagents", "langgraph", "langchain_core")
                   if importlib.util.find_spec(name) is None]
        if missing:
            self.skipTest("Optional Agent framework is not installed: " + ", ".join(missing))
        old = importlib.import_module("gan_agent.case1_runtime")
        new = importlib.import_module("gan_agent.runtime")
        self.assertIs(old, new)
        self.assertEqual(new.run.__module__, "gan_agent.runtime")
        self.assertIs(old.Case1SessionSummary, new.AgentSessionSummary)

    def test_old_and_new_cli_versions_execute_their_main(self):
        outputs = []
        for relative in ("scripts/gan_agent.py", "scripts/case1_agent.py"):
            output = io.StringIO()
            with self.subTest(entry=relative), redirect_stdout(output), \
                    mock.patch.object(sys, "argv", [relative, "--version"]):
                with self.assertRaises(SystemExit) as stopped:
                    runpy.run_path(str(ROOT / relative), run_name="__main__")
                self.assertEqual(stopped.exception.code, 0)
            outputs.append(output.getvalue().strip())
        self.assertTrue(outputs[0])
        self.assertEqual(*outputs)

    def test_old_and_new_worker_module_entry_points_execute_their_main(self):
        environment = os.environ.copy()
        environment.pop("PYTHONHOME", None)
        environment["PYTHONPATH"] = os.pathsep.join(map(str, (
            ROOT, ROOT / "scripts/experiments", ROOT / "shared", ROOT / "src", ROOT / "nano31/src")))
        for module, option in (("gan_agent.jobs", "--job"), ("gan_agent.case1_jobs", "--job"),
                               ("batch_runner", "--agent-cli"), ("case2_student_batch", "--agent-cli")):
            with self.subTest(module=module):
                result = subprocess.run([sys.executable, "-B", "-m", module, "--help"], cwd=ROOT,
                                        env=environment, capture_output=True, text=True, timeout=30, check=True)
                self.assertIn("--root", result.stdout)
                self.assertIn(option, result.stdout)


class SharedScoring(unittest.TestCase):
    def test_exact_predictions_score_zero_for_both_complete_datasets(self):
        metrics = importlib.import_module("metrics")
        for case, formal, auxiliary in (("case1", 51, 40), ("case2", 21, 0)):
            with self.subTest(case=case):
                data = manifest(case)
                predictions = {view["id"]: view["rows"] for view in data["views"]}
                report = metrics.score(data, predictions)
                self.assertEqual(report["scored"]["view_count"], formal)
                self.assertEqual(report["auxiliary"]["view_count"], auxiliary)
                self.assertEqual(report["scored"]["mean_rms_maxy"], 0.0)
                self.assertEqual(report["joint"]["mean_rms_maxy"], 0.0)
                self.assertEqual(report["auxiliary"]["mean_rms_maxy"],
                                 0.0 if auxiliary else None)
                self.assertTrue(all(value == 0.0 for value in metrics.residuals(data, predictions)))

    def test_both_profiles_match_one_hand_calculated_error(self):
        metrics = importlib.import_module("metrics")
        curve = {"id": "current", "column_index": 1, "name": "Id", "role": "response",
                 "parameter_name_raw": "Vd", "parameter_value_raw": "1"}
        views = [
            {"id": "transfer", "family": "id_vg", "auxiliary": False,
             "curves": [curve], "rows": [[0.0, 1e-6], [1.0, 1e-3]]},
            {"id": "auxiliary", "family": "id_vd", "auxiliary": True,
             "curves": [{**curve, "id": "auxiliary-current"}],
             "rows": [[0.0, 2.0], [1.0, 4.0]]},
        ]
        predictions = {"transfer": [[0.0, 2e-6], [1.0, 2e-3]],
                       "auxiliary": [[0.0, 3.0], [1.0, 5.0]]}
        linear = math.sqrt((1e-6 + 1.0) / 2.0)
        logarithmic = math.log10(2.0) / 6.0
        formal = (linear + logarithmic) / 2.0
        joint = (linear + logarithmic + 0.25) / 3.0
        reports = []
        for case in ("case1", "case2"):
            with self.subTest(case=case):
                profile = manifest(case)["task"]["scoring_profile"]
                data = {"views": views, "task": {"scoring_profile": profile}}
                report = metrics.score(data, predictions)
                self.assertAlmostEqual(report["scored"]["mean_rms_maxy"], formal)
                self.assertAlmostEqual(report["auxiliary"]["mean_rms_maxy"], 0.25)
                self.assertAlmostEqual(report["joint"]["mean_rms_maxy"], joint)
                self.assertAlmostEqual(math.fsum(v * v for v in metrics.residuals(data, predictions)), joint)
                reports.append(report)
        for key in ("scored", "auxiliary", "joint", "per_view", "per_curve"):
            self.assertEqual(reports[0][key], reports[1][key])


class SharedContext(unittest.TestCase):
    def test_both_cases_receive_the_same_common_guides_and_their_own_contract_guides(self):
        missing = [name for name in ("deepagents", "langgraph", "langchain_core")
                   if importlib.util.find_spec(name) is None]
        if missing:
            self.skipTest("Optional Agent framework is not installed: " + ", ".join(missing))
        runtime = importlib.import_module("gan_agent.runtime")
        service_module = importlib.import_module("gan_agent.service")
        instructions = ROOT / "gan_agent/instructions"
        shared_names = ("protocol_execution", "data_contrasts", "coupling", "candidates",
                        "evaluation", "mechanisms", "precision")
        method_names = ("action_contract", "solver_methods", "evidence_methods", "behavior_lessons")
        with tempfile.TemporaryDirectory(prefix="gan-context-test-") as temporary:
            folder = Path(temporary)
            runtime_config = runtime_fixture(folder)
            contexts = {}
            for case in ("case1", "case2"):
                root = folder / case
                with ExitStack() as stack:
                    forbid_external_work(stack)
                    service_module.prepare_task(
                        root, manifest=ROOT / "inputs" / case / "manifest.json",
                        initial_card=ROOT / "inputs" / case / "pool/default.json",
                        runtime_config=runtime_config, final_backend="ngspice", case=case,
                        candidate_policy="joint")
                    service = service_module.GanService(root)
                    contexts[case] = runtime.prepare_context(root, service)
                self.assertEqual((contexts[case] / "project.md").read_text(encoding="utf-8"),
                                 service.project_context())
                for name in shared_names:
                    self.assertEqual((contexts[case] / "guides" / f"{name}.md").read_bytes(),
                                     (instructions / "common_guides" / f"{name}.md").read_bytes())
                for name in method_names:
                    self.assertEqual((contexts[case] / "guides" / f"{name}.md").read_bytes(),
                                     (instructions / "method_guides" / f"{name}.md").read_bytes())
            self.assertEqual((contexts["case1"] / "guides/cases.md").read_bytes(),
                             (instructions / "case1_guides/cases.md").read_bytes())
            self.assertFalse((contexts["case1"] / "guides/calibration_strategies.md").exists())
            self.assertFalse((contexts["case1"] / "guides/structure_discovery.md").exists())
            for name in ("calibration_strategies", "structure_discovery"):
                self.assertEqual((contexts["case2"] / "guides" / f"{name}.md").read_bytes(),
                                 (instructions / "case2_guides" / f"{name}.md").read_bytes())
            self.assertIn("calibration_strategies.md",
                          (contexts["case2"] / "guides/cases.md").read_text(encoding="utf-8"))


class ColdPreparation(unittest.TestCase):
    def assert_cold_task(self, task: Path, case: str, backend: str):
        settings, state = read_json(task / "agent.json"), read_json(task / "state.json")
        self.assertEqual(settings["mode"], case)
        self.assertEqual(settings["final_backend"], backend)
        self.assertEqual(settings["task"]["candidate_policy"], "joint")
        self.assertEqual(settings["metric"], manifest(case)["task"]["scoring_profile"])
        self.assertIsNone(state["started"])
        self.assertIsNone(state["deadline"])
        self.assertIsNone(state["pending"])
        self.assertIsNone(state["best"])
        self.assertEqual(set(state["candidates"]), {"initial"})
        self.assertFalse(state["candidates"]["initial"]["full_evaluation"])
        self.assertNotIn("responses_path", state["candidates"]["initial"])
        defaults = read_json(ROOT / "inputs" / case / "pool/default.json")["parameters"]
        self.assertEqual(state["candidates"]["initial"]["parameters"], defaults)
        self.assertEqual(read_json(task / "input/initial-card.json")["parameters"], defaults)
        self.assertFalse((task / "ngspice").exists())
        self.assertFalse((task / "native").exists())
        self.assertTrue((task / "runtime-config.json").is_file())
        return settings, state

    def test_both_cli_paths_prepare_both_cases_without_external_work(self):
        with tempfile.TemporaryDirectory(prefix="gan-prepare-test-") as temporary:
            folder = Path(temporary)
            runtime = runtime_fixture(folder)
            for case in ("case1", "case2"):
                for entry in ("gan_agent", "case1_agent"):
                    with self.subTest(case=case, entry=entry):
                        task = folder / f"{case}-{entry}"
                        script = ROOT / "scripts" / f"{entry}.py"
                        argv = [str(script), "prepare", "--root", str(task),
                                "--manifest", str(ROOT / "inputs" / case / "manifest.json"),
                                "--initial-card", str(ROOT / "inputs" / case / "pool/default.json"),
                                "--case", case, "--runtime-config", str(runtime)]
                        output = io.StringIO()
                        with ExitStack() as stack:
                            forbid_external_work(stack)
                            stack.enter_context(mock.patch.object(sys, "argv", argv))
                            stack.enter_context(redirect_stdout(output))
                            runpy.run_path(str(script), run_name="__main__")
                        receipt = json.loads(output.getvalue())
                        self.assertFalse(receipt["reused_baseline"])
                        self.assertIsNone(receipt["baseline"])
                        self.assert_cold_task(task, case, "ngspice")

    def test_cold_example_prepares_both_cases_with_requested_or_default_backend(self):
        experiment = importlib.import_module("case12_experiment")
        example = experiment.load_config(ROOT / "config/case12-coldstart.example.json")
        self.assertEqual(example["final_backend"], "ngspice")
        for case, source in example["inputs"].items():
            self.assertEqual(Path(source["card"]), ROOT / "inputs" / case / "pool/default.json")
            self.assertNotIn("card_pool", source)
            self.assertNotIn("reuse_evaluation", source)
        with tempfile.TemporaryDirectory(prefix="gan-experiment-test-") as temporary:
            folder = Path(temporary)
            runtime = runtime_fixture(folder)
            for backend in ("native", "ngspice"):
                with self.subTest(backend=backend):
                    batch = folder / backend
                    config = copy.deepcopy(example)
                    config.update(root=str(batch), runtime_config=str(runtime),
                                  wall_seconds=600, final_reserve_seconds=60, workers=1)
                    if backend == "native":
                        config["final_backend"] = backend
                    else:
                        config.pop("final_backend")
                    with ExitStack() as stack:
                        forbid_external_work(stack)
                        ports = stack.enter_context(mock.patch.object(experiment, "check_ports"))
                        stack.enter_context(mock.patch.object(
                            experiment, "select_initial_card", side_effect=AssertionError("Cold preparation searched a pool")))
                        # Git metadata is not a simulator dependency; this
                        # checkout may not have its first commit yet.
                        stack.enter_context(mock.patch.object(
                            experiment.subprocess, "check_output", return_value="offline-test-revision\n"))
                        receipt = experiment.prepare(config)
                    if backend == "native":
                        ports.assert_called_once_with(config["arms"])
                    else:
                        ports.assert_not_called()
                    self.assertEqual(receipt["preparation_simulation_requests"], 0)
                    self.assertNotIn("initial_pool_selections", receipt)
                    for arm in config["arms"]:
                        self.assert_cold_task(batch / arm["name"], arm["case"], backend)

    def test_native_constructor_reads_this_repository_catalog_without_a_license(self):
        backend_module = importlib.import_module("native_backend")
        configuration = importlib.import_module("gan_agent.runtime_config")
        catalog = read_json(ROOT / "shared/gan_config/data/model_parameters.json")["parameters"]
        expected = {row["name"]: float(row["default"]) for row in catalog}
        with tempfile.TemporaryDirectory(prefix="gan-native-path-test-") as temporary:
            folder = Path(temporary)
            runtime = configuration.load_runtime_config(runtime_fixture(folder))
            with ExitStack() as stack:
                forbid_external_work(stack)
                backend = backend_module.NativeBackend(folder / "unused-run", manifest=manifest("case2"),
                                                       runtime_config=runtime)
            self.assertEqual(backend_module._CODE_ROOT, ROOT)
            self.assertEqual(backend.defaults, expected)
            self.assertIsNone(backend.backend)
            self.assertFalse(backend.task.exists())


class BackendAcceptance(unittest.TestCase):
    def service(self, backend: str):
        cls = importlib.import_module("gan_agent.service").GanService
        service = object.__new__(cls)
        service.config = {"final_backend": backend,
                          "acceptance_targets": {"mean_rms_maxy": 0.0005},
                          "acceptance_comparison": "lt"}
        service.manifest = {"task": {"candidate_policy": "joint"}}
        service.discovery_enabled = False
        return service

    @staticmethod
    def candidate(backend: str):
        return {"id": backend + "-candidate", "backend": backend, "full_evaluation": True,
                "score": {"mean_rms_maxy": 0.0001},
                "joint_score": {"mean_rms_maxy": 0.0002}, "joint_complete": True}

    def test_target_requires_configured_backend_full_coverage_and_both_means(self):
        for backend in ("ngspice", "native"):
            with self.subTest(backend=backend):
                service = self.service(backend)
                good = self.candidate(backend)
                self.assertTrue(service._meets_targets(good))
                other = "native" if backend == "ngspice" else "ngspice"
                self.assertFalse(service._meets_targets(self.candidate(other)))
                for change in ({"full_evaluation": False}, {"joint_complete": False},
                               {"score": {"mean_rms_maxy": 0.0005}},
                               {"joint_score": {"mean_rms_maxy": 0.0005}}):
                    with self.subTest(change=change):
                        self.assertFalse(service._meets_targets({**good, **change}))

    def test_target_candidate_revalidates_only_the_configured_backend(self):
        for backend in ("ngspice", "native"):
            with self.subTest(backend=backend):
                service = self.service(backend)
                candidate = self.candidate(backend)
                service._state = {"candidates": {candidate["id"]: candidate}}
                with mock.patch.object(service, "_final_candidates", return_value=([candidate], [])) as validate:
                    self.assertIs(service._target_candidate(), candidate)
                    validate.assert_called_once_with(backend)
                other = "native" if backend == "ngspice" else "ngspice"
                wrong = self.candidate(other)
                service._state = {"candidates": {wrong["id"]: wrong}}
                with mock.patch.object(service, "_final_candidates") as validate:
                    self.assertIsNone(service._target_candidate())
                    validate.assert_not_called()

    def test_ngspice_contract_rejects_native_tool_arguments(self):
        validate = importlib.import_module("gan_agent.tool_contract").validate_tool_arguments
        arguments = {
            "gan_evaluate": {"backend": "native", "reason": "offline contract check"},
            "gan_fit": {"parent_card": "initial", "backend": "native", "reason": "offline contract check",
                        "plan": {"parameters": ["U0"], "bounds": {"U0": [0.01, 1.0]}}},
        }
        for tool, request in arguments.items():
            with self.subTest(tool=tool):
                ngspice = self.service("ngspice")
                with self.assertRaisesRegex(ValueError, "backend"):
                    ngspice.call_tool(tool, request)
                validate(tool, {**request, "backend": "ngspice"}, ngspice.tool_schemas())
                validate(tool, request, self.service("native").tool_schemas())

    def test_ngspice_delivery_does_not_claim_native_verification(self):
        service_module = importlib.import_module("gan_agent.service")
        for backend in ("ngspice", "native"):
            with self.subTest(backend=backend):
                service = self.service(backend)
                service.root = Path("/unused-offline-test")
                service.complete_model = {"kind": "asm101"}
                service.metric, service.protocol = "unchanged-profile", "unchanged-protocol"
                service._state = {"status": "completed", "successful_fits": 0, "formal_best": None}
                candidate = self.candidate(backend)
                with mock.patch.object(service, "budget", return_value={}), \
                        mock.patch.object(service_module, "write_json") as write:
                    service._write_delivery(candidate, "offline acceptance check")
                receipt = write.call_args.args[1]
                self.assertEqual(receipt["verified_backend"], backend)
                self.assertEqual(receipt["native_verified"], backend == "native")
                self.assertTrue(receipt["acceptance"]["targets_met"])


class ExportAndEvidence(unittest.TestCase):
    def test_export_and_task_evidence_include_core_and_compatibility_paths(self):
        export = importlib.import_module("scripts.export_case12_core")
        evidence = importlib.import_module("gan_agent.task_evidence")
        files = {path.as_posix() for path in export.inventory(ROOT)}
        required = {"scripts/gan_agent.py", "scripts/case1_agent.py",
                    "gan_agent/instructions/agent.md", "gan_agent/instructions/common_guides/precision.md",
                    "gan_agent/instructions/case1_guides/cases.md"}
        for old, new in (("case1_service", "service"), ("case1_runtime", "runtime"),
                         ("case1_jobs", "jobs"), ("case1_native_runtime", "native_runtime")):
            required.update(f"gan_agent/{name}.py" for name in (old, new))
        for old, new in EXPERIMENT_MODULES.items():
            required.update(f"scripts/experiments/{name}.py" for name in (old, new))
        self.assertFalse(required - files, sorted(required - files))
        self.assertFalse(any(path.startswith(("inputs/", "runs/")) for path in files))
        evidence.runtime_evidence_paths.cache_clear()
        for relative in required:
            with self.subTest(path=relative):
                self.assertFalse(evidence.excluded_from_task(ROOT / relative, ROOT))
        for relative in ("inputs/case1/pool/start1.json", "inputs/case2/initial-card.json",
                         "runs/historical/best.json"):
            with self.subTest(excluded=relative):
                self.assertTrue(evidence.excluded_from_task(ROOT / relative, ROOT))


class BatchAcceptance(unittest.TestCase):
    def test_terminal_batches_count_configured_backend_passes_separately_from_native(self):
        batch = importlib.import_module("batch_runner")
        scenarios = (
            ("ngspice", [("ngspice", "ngspice")], 1, 0),
            ("native", [("native", "native")], 1, 1),
            ("mixed", [("native", "native"), ("ngspice", "ngspice")], 2, 1),
            ("ngspice_wrong_backend", [("ngspice", "native")], 0, 0),
            ("native_wrong_backend", [("native", "ngspice")], 0, 0),
        )
        with tempfile.TemporaryDirectory(prefix="gan-batch-test-") as temporary:
            folder = Path(temporary)
            for name, backends, target_count, native_count in scenarios:
                with self.subTest(scenario=name):
                    roots = []
                    for index, (configured, verified) in enumerate(backends):
                        root = folder / name / f"task-{index}"
                        root.mkdir(parents=True)
                        roots.append(root)
                        files = {
                            "agent.json": {"task_id": f"{name}-{index}", "model": "deepseek-flash",
                                           "final_backend": configured, "wall_seconds": 600,
                                           "numerical_seconds": 600, "token_limit": 10000,
                                           "final_reserve_seconds": 60,
                                           # ngspice must not reserve or collide with native ports.
                                           "native_gui_port": 24981, "native_engine_port": 30200},
                            "state.json": {"terminal": True, "status": "completed", "started": 1.0,
                                           "deadline": 601.0, "numerical_used_seconds": 2.0,
                                           "successful_fits": 1, "pending": None},
                            "model-usage.json": {},
                            "delivery.json": {"final_backend": configured, "verified_backend": verified,
                                              "native_verified": verified == "native",
                                              "candidate_policy": "joint",
                                              "acceptance": {"targets_met": True},
                                              "candidate": {"id": "final", "backend": verified,
                                                            "full_evaluation": True,
                                                            "score": {"mean_rms_maxy": 0.0001},
                                                            "joint_score": {"mean_rms_maxy": 0.0002}}},
                        }
                        for filename, value in files.items():
                            (root / filename).write_text(json.dumps(value), encoding="utf-8")
                    output = folder / name / "batch"
                    with ExitStack() as stack:
                        forbid_external_work(stack)
                        launch = stack.enter_context(mock.patch.object(
                            asyncio, "create_subprocess_exec",
                            side_effect=AssertionError("Terminal batch launched an Agent")))
                        stack.enter_context(redirect_stdout(io.StringIO()))
                        summary = asyncio.run(batch.run_batch(
                            roots, output=output, python=Path(sys.executable), max_resumes=0))
                        launch.assert_not_called()
                    self.assertTrue(summary["all_terminal"])
                    self.assertEqual(summary["target_pass_count"], target_count)
                    self.assertEqual(summary["native_target_pass_count"], native_count)
                    self.assertEqual(read_json(output / "summary.json"), summary)
                    for student, (configured, verified) in zip(summary["students"], backends):
                        self.assertEqual(student["targets_met"], configured == verified)
                        self.assertEqual(student["native_verified"], verified == "native")
                        self.assertEqual(student["attempts"], [])
                        outcome = (f"{configured}_targets_met" if configured == verified else
                                   f"terminal_without_{configured}_acceptance")
                        self.assertEqual(student["outcome"], outcome)


class WorkerOwnership(unittest.TestCase):
    @staticmethod
    def command(module: str, root: Path) -> bytes:
        return b"\0".join((b"python", b"-m", module.encode(), b"--root", str(root).encode(),
                            b"--job", str(root / "jobs/action/job.json").encode(), b""))

    def test_supervisor_recognizes_old_and_new_workers_only_for_exact_task(self):
        batch = importlib.import_module("batch_runner")
        root = Path("/tasks/owned-task")
        for module, process_root, expected in (
                ("gan_agent.jobs", root, True), ("gan_agent.case1_jobs", root, True),
                ("gan_agent.jobs", Path(str(root) + "-other"), False),
                ("unrelated.jobs", root, False)):
            with self.subTest(module=module, root=process_root), \
                    mock.patch.object(Path, "read_bytes", return_value=self.command(module, process_root)):
                self.assertEqual(batch._live_owned_process(424242, root, worker=True), expected)
        with mock.patch.object(Path, "read_bytes", side_effect=FileNotFoundError):
            self.assertFalse(batch._live_owned_process(424242, root, worker=True))
        self.assertFalse(batch._live_owned_process(None, root, worker=True))

    def test_cancellation_keeps_the_task_root_guard_for_both_worker_names(self):
        module = importlib.import_module("gan_agent.service")
        root = Path("/tasks/owned-task")
        for worker, process_root, expected in (
                ("gan_agent.jobs", root, True), ("gan_agent.case1_jobs", root, True),
                ("gan_agent.jobs", Path(str(root) + "-other"), False),
                ("unrelated.jobs", root, False)):
            with self.subTest(worker=worker, root=process_root):
                service = object.__new__(module.GanService)
                service.root = root
                service._state = {"pending": {"id": "action", "status": "running", "pid": 424242}}
                with mock.patch.object(Path, "read_bytes", return_value=self.command(worker, process_root)), \
                        mock.patch.object(Path, "exists", return_value=False), \
                        mock.patch.object(module.os, "killpg") as kill, \
                        mock.patch.object(module, "write_json") as write:
                    service._cancel_pending("offline ownership check")
                if expected:
                    kill.assert_called_once_with(424242, signal.SIGTERM)
                    write.assert_called_once()
                else:
                    kill.assert_not_called()
                    write.assert_not_called()


if __name__ == "__main__":
    unittest.main()
