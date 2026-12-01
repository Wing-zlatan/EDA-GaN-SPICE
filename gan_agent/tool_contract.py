"""Validate the JSON-schema subset used by the public calibration tools.

LangChain accepts a dictionary schema for model advertisement without enforcing
it on tool execution. Validate before service defaults or job metadata are added.
The service still owns physical domains, candidate identity and budget checks.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any


def _matches_type(value: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "null":
        return value is None
    if expected in {"number", "integer"}:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        if isinstance(value, float) and not math.isfinite(value):
            return False
        return expected == "number" or isinstance(value, int)
    raise ValueError(f"Unsupported tool schema type: {expected}")


def _validate(value: Any, schema: Mapping[str, Any], path: str,
              root_schema: Mapping[str, Any], root_path: str) -> None:
    expected = schema.get("type")
    types = expected if isinstance(expected, list) else [expected] if expected else []
    if types and not any(_matches_type(value, item) for item in types):
        raise ValueError(f"{path}: expected {' or '.join(types)} (finite JSON values)")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"{path}: expected one of {schema['enum']}")
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        missing = [key for key in schema.get("required", []) if key not in value]
        if missing:
            raise ValueError(f"{path}: missing required fields {missing}")
        additional = schema.get("additionalProperties", True)
        for key, item in value.items():
            if key in properties:
                _validate(item, properties[key], f"{path}.{key}", root_schema, root_path)
            elif additional is False:
                plan = root_schema.get("properties", {}).get("plan", {}).get("properties", {})
                hint = f"; put it at {root_path}.plan.{key}" if key in plan else ""
                raise ValueError(f"{path}.{key}: unknown field{hint}")
            elif isinstance(additional, Mapping):
                _validate(item, additional, f"{path}.{key}", root_schema, root_path)
    elif isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            raise ValueError(f"{path}: requires at least {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            raise ValueError(f"{path}: allows at most {schema['maxItems']} items")
        if schema.get("uniqueItems") and any(item in value[:index] for index, item in enumerate(value)):
            raise ValueError(f"{path}: duplicate items are not allowed")
        for index, item in enumerate(value):
            _validate(item, schema.get("items", {}), f"{path}[{index}]", root_schema, root_path)
    elif isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            raise ValueError(f"{path}: requires at least {schema['minLength']} characters")
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        for key, failed, relation in (
            ("minimum", lambda limit: value < limit, ">="),
            ("maximum", lambda limit: value > limit, "<="),
            ("exclusiveMinimum", lambda limit: value <= limit, ">"),
            ("exclusiveMaximum", lambda limit: value >= limit, "<"),
        ):
            if key in schema and failed(schema[key]):
                raise ValueError(f"{path}: requires {relation} {schema[key]}")


def validate_tool_arguments(name: str, arguments: Any,
                            schemas: Sequence[Mapping[str, Any]]) -> None:
    """Reject malformed public arguments without modifying them or doing work."""
    schema = next((item["parameters"] for item in schemas if item["name"] == name), None)
    if schema is None:
        raise ValueError(f"Unknown tool: {name}")
    _validate(arguments, schema, name, schema, name)
