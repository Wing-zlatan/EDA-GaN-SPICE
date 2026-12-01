"""Canonical geometry/temperature identity shared by all analysis paths."""

from __future__ import annotations

import math
from collections import defaultdict

GEOMETRY_FIELDS = ("geometry_id", "w_um", "l_um", "nf")
FIELD_PLATE_GEOMETRY = tuple(f"{p}{i}" for i in range(1, 5) for p in ("LFP", "DFP"))


def resolve_geometry(values: dict, defaults: dict | None = None) -> dict:
    merged = {"w_um": 200.0, "l_um": 0.25, "nf": 1, **(defaults or {}), **values}
    for key in ("w_um", "l_um", "nf"):
        merged[key] = float(merged[key])
        if not math.isfinite(merged[key]) or merged[key] <= 0:
            raise ValueError(f"Invalid geometry {key}={merged[key]}")
    if not merged["nf"].is_integer():
        raise ValueError("nf must be a positive integer")
    merged["nf"] = int(merged["nf"])
    identity = str(merged.get('geometry_id') or "W{w_um:g}_L{l_um:g}_NF{nf}".format(**merged))
    from gan_hemt_agent.extraction.fieldplates import geometry_values
    extra = geometry_values(merged)
    if extra:
        import hashlib
        import json
        suffix = "_FP" + hashlib.sha256(json.dumps(extra, sort_keys=True).encode()).hexdigest()[:10]
        if not identity.endswith(suffix):
            identity += suffix
    return {"geometry_id": identity,
            **{key: merged[key] for key in ("w_um", "l_um", "nf")}, **extra}


def geometry_key(row: dict) -> tuple:
    if not any(key in row for key in (*GEOMETRY_FIELDS, *FIELD_PLATE_GEOMETRY)):
        return ()
    geo = resolve_geometry({key: row[key] for key in (*GEOMETRY_FIELDS, *FIELD_PLATE_GEOMETRY) if key in row})
    return (*tuple(geo[key] for key in GEOMETRY_FIELDS),
            *((name, geo[name]) for name in FIELD_PLATE_GEOMETRY if name in geo))


def condition_key(row: dict) -> tuple:
    return (*geometry_key(row), float(row.get("temperature", 300.0)))


def condition_groups(rows: list[dict]) -> dict[tuple, list[int]]:
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[condition_key(row)].append(index)
    return dict(groups)


def is_global(rows: list[dict]) -> bool:
    return len({geometry_key(row) for row in rows}) > 1


def condition_label(row: dict) -> str:
    identity = row.get("geometry_id")
    if (not identity or any(k in row for k in FIELD_PLATE_GEOMETRY)) and any(key in row for key in (*GEOMETRY_FIELDS, *FIELD_PLATE_GEOMETRY)):
        identity = resolve_geometry({k: row[k] for k in (*GEOMETRY_FIELDS, *FIELD_PLATE_GEOMETRY) if k in row})["geometry_id"]
    return f"{identity or 'single'}@{float(row.get('temperature', 300)):g}K"


def balanced_blocks(rows: list[dict], evaluate):
    """Keep mean squared residual equal to the mean of per-condition losses."""
    import numpy as np

    blocks = [np.asarray(evaluate(indices)) for indices in condition_groups(rows).values()]
    total = sum(len(block) for block in blocks)
    return np.concatenate([block * math.sqrt(total / (len(blocks) * len(block)))
                           for block in blocks])
