"""Shared read boundary for tasks using supplied inputs and current methods."""
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=4)
def runtime_evidence_paths(code: Path) -> frozenset[str]:
    from scripts.export_case12_core import inventory

    # 与可交付运行时使用同一清单，完整开发仓中的旧输入和记录不会扩大可读范围。
    paths = inventory(code)
    return frozenset(relative.as_posix() for path in paths
                     for relative in (path, *path.parents))


def excluded_from_task(path: Path, code: Path) -> bool:
    """Keep legacy run management and outcome records outside task evidence."""
    try:
        relative = path.resolve().relative_to(code.resolve())
    except ValueError:
        return False
    if relative.suffix == ".pyc" and relative.parent.name == "__pycache__":
        relative = relative.parent.parent / (relative.name.split(".")[0] + ".py")
    return relative.as_posix() not in runtime_evidence_paths(code.resolve())
