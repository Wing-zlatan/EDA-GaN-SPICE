"""Guard ordinary analysis I/O within task evidence and the current code snapshot.

Reads remain within the supplied task evidence and permitted project sources.
Numerical execution remains a host-owned gan_fit/gan_evaluate action.
This is an experiment I/O guard, not an OS security sandbox for hostile code.
"""
from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
from pathlib import Path

# The existing host invokes this entry point by file path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gan_agent.task_evidence import excluded_from_task, runtime_evidence_paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("script", type=Path)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    root, code, script = args.root.resolve(), args.code.resolve(), args.script.resolve()
    config_path = root / "agent.json"
    task_only = config_path.is_file() and json.loads(config_path.read_text()).get("evidence_scope") == "task"
    if task_only:
        # 在安装 I/O 钩子前解析源码清单，避免清单读取再次进入同一检查。
        runtime_evidence_paths(code)
    readable = [root, code, Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve(),
                Path("/dev/urandom")]  # NumPy may initialize its random module from OS entropy.
    writable = [root / "context/analysis", script.parent]
    writing_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND

    def in_scope(path: object, roots: list[Path]) -> bool:
        if isinstance(path, int):
            return True
        actual = Path(os.fsdecode(path)).resolve()
        if task_only and excluded_from_task(actual, code):
            return False
        return any(actual.is_relative_to(parent) for parent in roots)

    def check(event: str, arguments: tuple) -> None:
        if event == "open":
            path, _, flags = arguments
            roots = writable if flags & writing_flags else readable
            if not in_scope(path, roots):
                raise PermissionError("Analysis access is outside this task's evidence scope")
        elif event in {"os.listdir", "os.scandir"}:
            path = arguments[0] if arguments[0] is not None else os.getcwd()
            if not in_scope(path, readable):
                raise PermissionError("Analysis cannot enumerate unrelated task records")
        elif event in {"os.mkdir", "os.remove", "os.rmdir"}:
            if not in_scope(arguments[0], writable):
                raise PermissionError("Analysis cannot modify task inputs or external evidence")
        elif event == "os.rename":
            if not all(in_scope(path, writable) for path in arguments[:2]):
                raise PermissionError("Analysis cannot move task inputs or external evidence")
        elif event in {"os.link", "os.symlink"}:
            raise PermissionError("Analysis scripts must use ordinary files inside analysis")
        elif event in {"subprocess.Popen", "os.system", "os.exec", "os.posix_spawn"}:
            raise PermissionError("Submit numerical actions through gan_fit or gan_evaluate")

    sys.dont_write_bytecode = True
    sys.addaudithook(check)
    sys.argv = [str(script), *args.arguments]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
