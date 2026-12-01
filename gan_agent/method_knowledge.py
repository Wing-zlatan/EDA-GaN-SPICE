"""Current model definitions and conditional methods, retrieved with BM25."""
from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
import copy
from functools import lru_cache
import json
from pathlib import Path
import re
from typing import Any

from .native_imports import enable_native_imports


CODE_ROOT = Path(__file__).resolve().parents[1]
MODEL_VERSION = "101.0.0"
INSTRUCTIONS = Path(__file__).with_name("instructions")
METHOD_GUIDE_TITLES = {
    "action_contract": "方法合同：请求层级、实际执行、失败范围与正式验收",
    "solver_methods": "已实现入口：bounded IRLS、响应尺度差分、CV 特征候选与联合组",
    "evidence_methods": "按观测选择方法：弱电流、屏蔽机制、坐标、耦合与条件化",
    "behavior_lessons": "真实动作中的反证：结构复查、有限候选、工作卡与原生排序",
}
_HEADER = re.compile(r"^(#{1,3})\s+(.+?)\s*$")


def method_guide_paths() -> dict[str, Path]:
    """Return the additional shared guides for the host's /guides mount."""
    return {name: INSTRUCTIONS / "method_guides" / f"{name}.md"
            for name in METHOD_GUIDE_TITLES}


def _guide_paths(case: str) -> list[Path]:
    if case not in {"case1", "case2"}:
        raise ValueError("Knowledge case must be case1 or case2")
    shared = [INSTRUCTIONS / "common_guides" / f"{name}.md" for name in (
        "mechanisms", "coupling", "candidates", "evaluation", "precision",
        "data_contrasts", "protocol_execution",
    )]
    case_paths = ([INSTRUCTIONS / "case1_guides/cases.md"] if case == "case1" else
                  sorted((INSTRUCTIONS / "case2_guides").glob("*.md")))
    return [*shared, *method_guide_paths().values(), *case_paths]


@lru_cache(maxsize=1)
def _parameter_facts() -> dict[str, dict[str, Any]]:
    path = CODE_ROOT / "gan_agent/resources/model_facts.json"
    resource = json.loads(path.read_text(encoding="utf-8"))
    if resource["model_version"] != MODEL_VERSION:
        raise ValueError("Model facts differ from the current implementation version")
    facts = resource["parameters"]
    for name, fact in facts.items():
        fact["sources"] = [{"path": str(path), "locator": "parameters." + name},
                           {"path": str(CODE_ROOT / "nano31/models/asmhemt_101_0/asmhemt.va"),
                            "locator": "parameter " + name}]
        fact["knowledge_ref"] = f"asmhemt:{MODEL_VERSION}:parameter:{name}"
    return facts


def _definition(name: str, row: Mapping[str, Any]) -> dict[str, Any]:
    fields = {key: value for key, value in row.items()
              if key not in {"activation", "iv_applicable", "engineering_bounds"}}
    definition = fields | _parameter_facts().get(name, {}) | {"name": name}
    definition.setdefault("sources", [{
        "path": str(CODE_ROOT / "gan_agent/service.py"), "locator": "catalog: " + name,
    }])
    return copy.deepcopy(definition)


def _sections(path: Path) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    title = path.stem
    heading = title
    start = 1
    body: list[str] = []
    result = []
    fenced = False

    def append(end: int) -> None:
        content = "\n".join(body).strip()
        if content:
            result.append({"title": title, "heading": heading, "content": content,
                           "path": str(path), "start_line": start, "end_line": end})

    for number, line in enumerate(lines, 1):
        if line.lstrip().startswith("```"):
            fenced = not fenced
        match = _HEADER.match(line) if not fenced else None
        if match:
            append(number - 1)
            body = []
            heading = match.group(2)
            if match.group(1) == "#":
                title = heading
            start = number
        else:
            body.append(line)
    append(len(lines))
    return result


@lru_cache(maxsize=4)
def _index(case: str, serialized_definitions: str):
    enable_native_imports()
    from gan_hemt_agent.rag import ExtractionKnowledgeBase, KnowledgeChunk

    definitions = json.loads(serialized_definitions)
    chunks = []
    records = {}
    for name, row in definitions.items():
        definition = _definition(name, row)
        # Index meaning and dependencies. Numeric defaults, legal domains and
        # current values remain facts returned on request, not search targets.
        searchable = {key: definition[key] for key in (
            "name", "description", "description_zh", "unit", "dependencies",
            "aliases", "topics", "physical_category", "domain_relations",
        ) if key in definition}
        identifier = f"parameter:{name}"
        records[identifier] = {"kind": "parameter", "name": name}
        chunks.append(KnowledgeChunk(
            id=identifier, title=name, version=MODEL_VERSION,
            content=json.dumps(searchable, ensure_ascii=False), parameters=[name],
            source=definition["sources"][0]["path"],
            locator=name, authority="project_catalog",
        ))
    for path in _guide_paths(case):
        for section in _sections(path):
            identifier = f"method:{path.parent.name}/{path.name}:{section['start_line']}"
            records[identifier] = section | {"kind": "method"}
            terms = set(re.findall(r"[A-Za-z][A-Za-z0-9_]*", section["content"]))
            parameter_names = [name for name in definitions if name in terms]
            chunks.append(KnowledgeChunk(
                id=identifier, title=section["title"] + ": " + section["heading"],
                version=MODEL_VERSION, content=section["content"],
                parameters=parameter_names, source=section["path"],
                locator=section["heading"], authority="project_method",
            ))

    class MethodKnowledgeBase(ExtractionKnowledgeBase):
        @staticmethod
        def _load(path: Path) -> list[KnowledgeChunk]:
            return chunks

    return MethodKnowledgeBase(INSTRUCTIONS, model_version=MODEL_VERSION), records


def search_knowledge(query: str = "", *,
                     definitions: Mapping[str, Mapping[str, Any]],
                     parameters: Mapping[str, float],
                     adjustable_names: Collection[str],
                     names: Sequence[str] | None = None,
                     limit: int = 8, case: str = "case1") -> dict[str, Any]:
    """Return task facts and short source-linked methods, without a model call.

    Exact names are never truncated by ``limit``. A natural-language query ranks
    parameter definitions and methods separately, using the existing BM25.
    The supplied task catalog controls which parameters exist and are adjustable.
    """
    if not isinstance(query, str):
        raise ValueError("Knowledge query must be a string")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 300:
        raise ValueError("Knowledge limit must be an integer from 1 to 300")
    if names is not None and (not isinstance(names, Sequence) or isinstance(names, str) or
                              any(not isinstance(name, str) for name in names)):
        raise ValueError("Knowledge names must be a sequence of parameter names")
    canonical = {name.casefold(): name for name in definitions}
    unknown = [name for name in (names or []) if name.casefold() not in canonical]
    if unknown:
        raise ValueError("Unknown or inactive parameters: " + ", ".join(unknown))
    selected_names = list(dict.fromkeys(canonical[name.casefold()] for name in (names or [])))
    serialized = json.dumps(dict(definitions), ensure_ascii=False, sort_keys=True)
    index, records = _index(case, serialized)
    text = " ".join([query, *selected_names]).strip()
    hits = index.search(text, top_k=len(records)) if text else []
    parameter_hits = [hit for hit in hits if records[hit.chunk.id]["kind"] == "parameter"]
    method_hits = [hit for hit in hits if records[hit.chunk.id]["kind"] == "method"]
    if selected_names:
        returned_names = selected_names
        matched = len(selected_names)
    elif text:
        returned_names = [records[hit.chunk.id]["name"] for hit in parameter_hits[:limit]]
        matched = len(parameter_hits)
    else:
        returned_names = list(definitions)[:limit]
        matched = len(definitions)
    adjustable = set(adjustable_names)
    rows = []
    for name in returned_names:
        row = _definition(name, definitions[name])
        row.update(current_value=parameters.get(name), value_recorded=name in parameters,
                   task_adjustable=name in adjustable)
        rows.append(row)
    items = []
    for hit in method_hits[:min(limit, 8)]:
        record = records[hit.chunk.id]
        content = record["content"]
        items.append({
            "knowledge_ref": hit.chunk.id, "kind": "method", "title": record["heading"],
            "content": content[:1200], "truncated": len(content) > 1200,
            "score": round(hit.score, 4),
            "source": {key: record[key] for key in ("path", "heading", "start_line", "end_line")},
            "applicability": "按当前观测选择或跳过；来源和条件不授予调参权限。",
        })
    return {
        "query": query, "parameters": rows, "matched": matched, "items": items,
        "method_matches": len(method_hits), "record_count": len(records),
        "retrieval": "native ExtractionKnowledgeBase BM25; task catalog and method guides",
        "source": str(CODE_ROOT / "shared/gan_config/data/model_parameters.json"),
        "method_guides": METHOD_GUIDE_TITLES.copy(),
        "note": "当前值、任务许可、模型硬域与方法建议分别解释；当前无响应不永久排除机制。"
                "方法不提供历史终态数值或搜索区间；完整内容按 source 路径和行号读取。",
    }
