from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]*|\d+(?:\.\d+)?|[\u4e00-\u9fff]+")


class KnowledgeChunk(BaseModel):
    id: str
    version: str = "101.0.0"
    title: str
    content: str
    tags: list[str] = Field(default_factory=list)
    parameters: list[str] = Field(default_factory=list)
    data_requirements: list[str] = Field(default_factory=list)
    decision_use: str = ""
    source: str
    locator: str
    authority: str = "primary"
    source_version: str = ""
    compatible_versions: list[str] = Field(default_factory=list)
    adaptation_notes: str = ""
    source_sha256: str = ""
    source_hash_scope: str = "file"

    def searchable_text(self) -> str:
        return " ".join(
            [
                self.title,
                self.content,
                self.decision_use,
                *self.tags,
                *self.parameters,
                *self.data_requirements,
            ]
        )


class RetrievalHit(BaseModel):
    score: float
    chunk: KnowledgeChunk

    def prompt_record(self) -> dict[str, Any]:
        return {
            "id": self.chunk.id,
            "score": round(self.score, 4),
            "title": self.chunk.title,
            "content": self.chunk.content,
            "parameters": self.chunk.parameters,
            "data_requirements": self.chunk.data_requirements,
            "decision_use": self.chunk.decision_use,
            "source": self.chunk.source,
            "locator": self.chunk.locator,
            "authority": self.chunk.authority,
            "version": self.chunk.version,
            "source_version": self.chunk.source_version or self.chunk.version,
            "compatible_versions": self.chunk.compatible_versions,
            "adaptation_notes": self.chunk.adaptation_notes,
            "source_sha256": self.chunk.source_sha256,
            "source_hash_scope": self.chunk.source_hash_scope,
        }


def _tokens(text: str) -> list[str]:
    result: list[str] = []
    for match in _TOKEN_RE.findall(text.lower()):
        result.append(match)
        if re.fullmatch(r"[\u4e00-\u9fff]+", match) and len(match) > 2:
            result.extend(match[index : index + 2] for index in range(len(match) - 1))
    return result


class ExtractionKnowledgeBase:
    """Small, auditable BM25 knowledge base for extraction decisions."""

    def __init__(
        self,
        path: Path,
        top_k: int = 5,
        max_context_chars: int = 6000,
        model_version: str = "101.0.0",
    ):
        self.path = Path(path)
        self.top_k = top_k
        self.max_context_chars = max_context_chars
        self.model_version = model_version
        loaded = self._load(self.path)
        self.chunks = [
            c
            for c in loaded
            if c.version == model_version or model_version in c.compatible_versions
        ]
        self.excluded_count = len(loaded) - len(self.chunks)
        if not self.chunks:
            raise ValueError(f"No knowledge applicable to model {model_version}")
        self._documents = [Counter(_tokens(item.searchable_text())) for item in self.chunks]
        self._lengths = [sum(document.values()) for document in self._documents]
        self._average_length = sum(self._lengths) / max(len(self._lengths), 1)
        self._document_frequency: Counter[str] = Counter()
        for document in self._documents:
            self._document_frequency.update(document.keys())

    @staticmethod
    def _load(path: Path) -> list[KnowledgeChunk]:
        if not path.exists():
            raise FileNotFoundError(f"RAG knowledge base does not exist: {path}")
        chunks: list[KnowledgeChunk] = []
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    chunks.append(KnowledgeChunk.model_validate_json(line))
                except Exception as exc:
                    raise ValueError(f"Invalid knowledge chunk at {path}:{line_number}") from exc
        if not chunks:
            raise ValueError(f"RAG knowledge base is empty: {path}")
        identifiers = [item.id for item in chunks]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("RAG knowledge chunk IDs must be unique")
        return chunks

    def search(self, query: str, top_k: int | None = None) -> list[RetrievalHit]:
        query_tokens = _tokens(query)
        if not query_tokens:
            return []
        query_counts = Counter(query_tokens)
        parameter_terms = {
            token.upper() for token in query_tokens if any(char.isalpha() for char in token)
        }
        scores: list[RetrievalHit] = []
        number_of_documents = len(self.chunks)
        k1 = 1.5
        b = 0.75
        for chunk, document, length in zip(
            self.chunks, self._documents, self._lengths, strict=True
        ):
            score = 0.0
            for token, query_frequency in query_counts.items():
                term_frequency = document.get(token, 0)
                if not term_frequency:
                    continue
                document_frequency = self._document_frequency[token]
                inverse_frequency = math.log(
                    1
                    + (number_of_documents - document_frequency + 0.5) / (document_frequency + 0.5)
                )
                denominator = term_frequency + k1 * (
                    1 - b + b * length / max(self._average_length, 1)
                )
                score += (
                    query_frequency * inverse_frequency * (term_frequency * (k1 + 1) / denominator)
                )
            exact_parameters = parameter_terms.intersection(
                parameter.upper() for parameter in chunk.parameters
            )
            score += 2.5 * len(exact_parameters)
            if score > 0:
                scores.append(RetrievalHit(score=score, chunk=chunk))
        scores.sort(key=lambda item: (-item.score, item.chunk.id))
        return scores[: top_k or self.top_k]

    def decision_query(self, purpose: str, stage: Any, context: dict[str, Any]) -> str:
        stage_text = str(stage or "")
        pieces = [purpose, stage_text, stage_text]
        if purpose == "plan":
            pieces.extend(["extraction flow", "parameter order", "提参流程", "提取顺序"])
        focus_parameters = [str(item) for item in context.get("focus_parameters", [])]
        pieces.extend(focus_parameters * 3)
        # A full model card in the query used to drown out the current stage.
        if not focus_parameters:
            pieces.extend(str(item) for item in context.get("allowed_parameters", [])[:8])
        pieces.extend([str(context.get("flow", "")), str(context.get("official_source", ""))])
        pieces.extend(str(item) for item in context.get("available_data", []))
        for check in context.get("qa_checks", []):
            if isinstance(check, dict):
                pieces.extend(
                    [
                        str(check.get("name", "")),
                        str(check.get("passed", "")),
                        json.dumps(check.get("evidence", {}), ensure_ascii=False),
                    ]
                )
        return " ".join(piece for piece in pieces if piece)

    def prompt_context(self, query: str) -> tuple[list[dict[str, Any]], list[RetrievalHit]]:
        hits = self.search(query)
        records: list[dict[str, Any]] = []
        size = 0
        accepted: list[RetrievalHit] = []
        for hit in hits:
            record = hit.prompt_record()
            encoded = json.dumps(record, ensure_ascii=False)
            if size + len(encoded) > self.max_context_chars:
                continue
            records.append(record)
            accepted.append(hit)
            size += len(encoded)
        return records, accepted

    def health(self) -> dict[str, Any]:
        return {
            "ok": bool(self.chunks),
            "model_version": self.model_version,
            "excluded_incompatible_chunks": self.excluded_count,
            "path": str(self.path),
            "chunks": len(self.chunks),
            "versions": sorted({item.version for item in self.chunks}),
            "authorities": sorted({item.authority for item in self.chunks}),
        }
