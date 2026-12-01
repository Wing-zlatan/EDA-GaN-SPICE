#!/usr/bin/env python3
"""Copy the frozen Case1/Case2 runtime to a new external code directory.

The import closure is scoped to the Case12 entry points. Explicit unused legacy
API edges below are outside that runtime. Source bytes are never rewritten.
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import subprocess


CODE_ROOT = Path(__file__).resolve().parents[1]
IMPORT_ROOTS = ("", "src", "shared", "scripts/experiments", "nano31/src")
ENTRY_POINTS = (
    "scripts/gan_agent.py", "scripts/experiments/case12_experiment.py",
    "scripts/experiments/evaluate.py", "gan_agent/jobs.py",
    "gan_agent/runtime.py", "gan_agent/task_analysis.py",
    "scripts/prepare_case12_runtime.py", "scripts/export_case12_core.py",
    "scripts/dc_agent/nano31_powereda/remote_engine.py",
    "nano31/scripts/prepare_owned_pmms_runtime.py",
)
# Compatibility entry points are exported even though the shared core does not import them.
ENTRY_POINTS += (
    'gan_agent/case1_runtime.py',
    'gan_agent/case1_service.py',
    'gan_agent/case1_jobs.py',
    'gan_agent/case1_native_runtime.py',
    'scripts/case1_agent.py',
    'scripts/experiments/case2_student_batch.py',
    'scripts/experiments/case1_metrics.py',
    'scripts/experiments/case1_fit.py',
    'scripts/experiments/case1_ngspice.py',
    'scripts/experiments/case1_backend.py',
    'scripts/experiments/case1_solvers.py',
    'scripts/experiments/case1_diagnostics.py',
    'scripts/experiments/case1_charge_hypotheses.py',
    'scripts/experiments/case1_junction.py',
    'scripts/experiments/case1_native_fit.py',
    'scripts/experiments/case1_finalize_native.py',
    'scripts/experiments/case1_evaluate.py',
)
# These are lazy imports in APIs not called by the Case12 runtime. Keeping their
# unrelated generators/legacy fitting suites would export a different product.
EXCLUDED_OPTIONAL_IMPORTS = {
    "gan_hemt_agent.datasets": {"gan_hemt_agent.screened_generation"},
    "gan_hemt_agent.backends.meqlab": {
        "gan_hemt_agent.response_handoff", "gan_hemt_agent.extraction.reference_fit",
        "gan_hemt_agent.qa",
    },
}
# These native-library APIs belong to the old bundle/fieldplate/recipe workflow.
# Case12 uses its direct deck renderer, supplied complete cards and own optimizer.
# Import-origin and real backend checks must accompany changes to this boundary.
EXCLUDED_OPTIONAL_MODULES = (
    "gan_hemt_agent.extraction", "gan_hemt_agent.qa", "gan_hemt_agent.provided_parameters",
    "gan_hemt_agent.shared_config", "gan_hemt_agent.stage_selection",
    "gan_hemt_agent.run_storage", "gan_hemt_agent.response_handoff",
    "gan_hemt_agent.screened_generation",
)
RESOURCE_FILES = (
    "LICENSE", "README.md", "README-case12.md", "requirements-case12.lock",
    "docs/reproducibility.md", "docs/architecture/README.md",
    "config/runtime.example.json", "config/case12-flash.example.json",
    "config/case12-coldstart.example.json",
    "gan_agent/instructions/agent.md",
    "shared/gan_config/data/model_parameters.json", "gan_agent/resources/model_facts.json",
    "gan_agent/resources/native_queue/GanNativeControl.java",
    "gan_agent/resources/native_queue/GanNativeStop.java",
    "gan_agent/resources/native_queue/GanSpiceQueue.java",
    "scripts/experiments/case1_license_guard/LicenseDialogGuard.java",
    "nano31/LICENSE", "nano31/models/asmhemt_101_0/LICENSE.txt",
    "nano31/models/asmhemt_101_0/NOTICE.txt", "nano31/models/asmhemt_101_0/asmhemt.va",
    "nano31/models/asmhemt_101_0/constants.h", "nano31/models/asmhemt_101_0/discipline.h",
)
RESOURCE_GLOBS = (
    "gan_agent/instructions/common_guides/*.md",
    "gan_agent/instructions/case1_guides/*.md",
    "gan_agent/instructions/case2_guides/*.md",
    "gan_agent/instructions/method_guides/*.md",
)


def _git(root: Path, *arguments: str) -> str:
    return subprocess.run(["git", "-C", str(root), *arguments], check=True,
                          capture_output=True, text=True).stdout.strip()


def _module_name(path: Path, roots: tuple[Path, ...]) -> str:
    # More specific roots take precedence over the enclosing code directory.
    root = max((root for root in roots if path.is_relative_to(root)), key=lambda p: len(p.parts))
    parts = list(path.relative_to(root).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _resolve(module: str, roots: tuple[Path, ...]) -> Path | None:
    for root in roots:
        stem = root.joinpath(*module.split("."))
        for path in (stem.with_suffix(".py"), stem / "__init__.py"):
            if path.is_file():
                return path
    return None


def _imports(path: Path, module: str) -> list[str]:
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    found = []
    for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
        if isinstance(node, ast.Import):
            found.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                parts = package.split(".")
                base = ".".join(parts[:len(parts) - node.level + 1])
                target = ".".join(part for part in (base, node.module) if part)
            else:
                target = node.module or ""
            if target in EXCLUDED_OPTIONAL_IMPORTS.get(module, set()):
                continue
            if target:
                found.append(target)
                found.extend(target + "." + alias.name for alias in node.names if alias.name != "*")
    return [name for name in found if not any(
        name == excluded or name.startswith(excluded + ".")
        for excluded in EXCLUDED_OPTIONAL_MODULES)]


def inventory(code_root: Path) -> list[Path]:
    """Resolve runtime imports and named resources from the source tree."""
    code_root = code_root.resolve()
    roots = tuple(code_root / relative for relative in IMPORT_ROOTS)
    pending = [code_root / relative for relative in ENTRY_POINTS]
    selected: set[Path] = set()
    while pending:
        path = pending.pop()
        if path in selected:
            continue
        if not path.is_file():
            raise FileNotFoundError(f"Required core source is missing: {path}")
        if path.is_symlink() or not path.resolve().is_relative_to(code_root):
            raise ValueError(f"Core sources must be regular files inside code: {path}")
        selected.add(path)
        module = _module_name(path, roots)
        for length in range(1, len(module.split("."))):
            parent = _resolve(".".join(module.split(".")[:length]), roots)
            if parent is not None and parent.name == "__init__.py":
                pending.append(parent)
        for dependency in _imports(path, module):
            resolved = _resolve(dependency, roots)
            if resolved is not None:
                pending.append(resolved)
    for relative in RESOURCE_FILES:
        selected.add(code_root / relative)
    for pattern in RESOURCE_GLOBS:
        selected.update(code_root.glob(pattern))
    for path in selected:
        if not path.is_file():
            raise FileNotFoundError(f"Required core resource is missing: {path}")
        if path.is_symlink() or not path.resolve().is_relative_to(code_root):
            raise ValueError(f"Core resources must be regular files inside code: {path}")
    return sorted(path.relative_to(code_root) for path in selected)


def export_core(code_root: Path, output: Path) -> dict:
    """Export a clean committed source tree into a fresh output directory."""
    code_root, output = code_root.resolve(), output.resolve()
    repository = Path(_git(code_root, "rev-parse", "--show-toplevel")).resolve()
    if output == repository or output.is_relative_to(repository):
        raise ValueError("Choose a new output directory outside the source repository")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    revision = _git(repository, "rev-parse", "HEAD")
    if _git(repository, "status", "--porcelain", "--untracked-files=all"):
        raise ValueError("Freeze a clean commit before export; use --list during development")
    files = inventory(code_root)
    tracked = set(_git(repository, "ls-files", "-z").split("\0"))
    for relative in files:
        if (code_root / relative).relative_to(repository).as_posix() not in tracked:
            raise ValueError(f"Core inventory contains an untracked/ignored file: {relative}")
    contents = [(relative, (code_root / relative).read_bytes(),
                 (code_root / relative).stat().st_mode & 0o777) for relative in files]
    if (_git(repository, "rev-parse", "HEAD") != revision or
            _git(repository, "status", "--porcelain", "--untracked-files=all")):
        raise ValueError("Source changed during export; freeze the source and retry")
    output.mkdir(parents=True, exist_ok=False)
    for relative, data, mode in contents:
        destination = output / "code" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        destination.chmod(mode)
    receipt = {"schema_version": 1, "code_commit": revision,
               "files": [path.as_posix() for path in files],
               "file_count": len(files), "source_bytes_rewritten": False,
               "excluded_optional_modules": list(EXCLUDED_OPTIONAL_MODULES),
               "excluded_optional_imports": {name: sorted(values) for name, values in
                                             EXCLUDED_OPTIONAL_IMPORTS.items()}}
    (output / "code/source-revision.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="New external parent; creates its code directory")
    mode.add_argument("--list", action="store_true", help="Preview file inventory without exporting")
    args = parser.parse_args()
    if args.list:
        print(json.dumps({"files": [str(path) for path in inventory(CODE_ROOT)],
                          "preview_only": True}, indent=2))
    else:
        receipt = export_core(CODE_ROOT, args.output)
        print(json.dumps({"output": str(args.output.resolve()),
                          "code_commit": receipt["code_commit"],
                          "file_count": receipt["file_count"]}, indent=2))


if __name__ == "__main__":
    main()
