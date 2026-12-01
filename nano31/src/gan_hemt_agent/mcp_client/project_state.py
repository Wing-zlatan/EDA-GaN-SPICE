"""Verified project-side persistence for the MeQLab save(false) defect."""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
import uuid
from pathlib import Path, PureWindowsPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from gan_hemt_agent.conditions import resolve_geometry
from gan_hemt_agent.mcp_client.analysis_data import AnalysisSweep
from gan_hemt_agent.mcp_client.card_lib import parse_lib
from gan_hemt_agent.mcp_client.pms_data import PmsSweep
from gan_hemt_agent.model_baseline import validate_card_version, validate_source
from gan_hemt_agent.models import ModelCard


class ViewFields(BaseModel):
    model_config = ConfigDict(extra="forbid")
    filter_string: str
    source_string: str
    page_string: str
    selection_string: str = "xr(0,1)"
    device_string: str = ""
    spec_string: str = ""
    prop_string: str = ""

    def arguments(self) -> dict[str, str]:
        return {key: value for key, value in self.model_dump().items() if value}


class ProjectState(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal[1, 2, 3, 4] = 3
    model_version: Literal["101.0.0"] = "101.0.0"
    model_implementation: Literal["verilog_a", "nano_builtin"] = "verilog_a"
    asset_namespace: str = Field(default="", pattern=r"^(?:[0-9a-f]{12})?$")
    created_utc: str
    project_name: str
    project_dir: str
    device_id: str
    model_source: str
    uploaded_lib_name: str
    layouts: dict[str, list[PmsSweep]]
    analysis_sweeps: dict[str, list[AnalysisSweep]] = Field(default_factory=dict)
    profile_models: dict[str, dict] = Field(default_factory=dict)
    geometry_um: tuple[float, float] = (200.0, 0.25)
    geometry_by_source: dict[str, dict] = Field(default_factory=dict)
    view_fields: list[ViewFields]
    view_count: int
    view_workbook_scope: Literal["current_card", "layout_reference"] = "current_card"
    view_reference_card_sha256: str | None = None
    files: dict[str, str]
    server_save: dict


def asset_path(folder: Path, relative: str) -> Path:
    if PureWindowsPath(relative).drive or Path(relative).is_absolute():
        raise ValueError(f"Absolute snapshot asset path: {relative}")
    path = (folder / relative).resolve()
    if not path.is_relative_to(folder.resolve()):
        raise ValueError(f"Snapshot asset escapes its folder: {relative}")
    return path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Hash-based cache names already approach Windows MAX_PATH. Repeating the
    # full destination name in the temporary file can fail even when the final
    # path is valid. A same-directory UUID retains atomic replacement and keeps
    # the temporary path shorter than the destination.
    temporary = path.with_name("." + uuid.uuid4().hex + ".pending")
    try:
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        deadline = time.monotonic() + 2.0
        while True:
            try:
                temporary.replace(path)
                break
            except PermissionError as error:
                # Retry this same completed write only. Windows scanners and
                # readers can briefly hold a target open without delete sharing.
                # Other permissions errors and permanent denials remain errors;
                # neither serialization nor any simulator request is repeated.
                remaining = deadline - time.monotonic()
                if getattr(error, "winerror", None) not in {5, 32, 33} or remaining <= 0:
                    raise
                time.sleep(min(0.01, remaining))
    finally:
        temporary.unlink(missing_ok=True)


def read_state(path: Path) -> tuple[ProjectState, ModelCard]:
    state = ProjectState.model_validate_json(path.read_text(encoding="utf-8"))
    if state.model_implementation == "nano_builtin" and state.schema_version < 4:
        raise ValueError("Nano builtin checkpoint requires schema version 4")
    required = {
        "card.json",
        "card.lib",
        "card.server.lib",
        "views.xlsx",
    }
    if state.model_implementation == "verilog_a":
        required.update({"asmhemt_1010.va", "discipline.h", "constants.h"})
    required.update(f"data/{name}.pms" for name in state.layouts)
    required.update(f"data/{name}.pms" for name in state.analysis_sweeps)
    required.update(f"profiles/{profile}.server.lib" for profile in state.profile_models)
    if state.analysis_sweeps:
        profiles = {"static"}
        if any(
            sweep.kind == "pulse" for sweeps in state.analysis_sweeps.values() for sweep in sweeps
        ):
            profiles.add("pulse_iv")
        if not profiles.issubset(state.profile_models):
            raise ValueError("Incomplete MeQLab controller profiles")
        for name, sweeps in state.analysis_sweeps.items():
            if sweeps[0].kind in {"cv", "pulse"}:
                stem = hashlib.sha256(f"{state.project_name}:{name}".encode()).hexdigest()[:20]
                required.update(f"agent_native/pulse_{stem}_{role}.bsh" for role in ("g", "r"))
    if (
        not required.issubset(state.files)
        or not (state.layouts or state.analysis_sweeps)
        or not state.view_fields
    ):
        raise ValueError("Incomplete MeQLab project snapshot")
    for relative, expected in state.files.items():
        if digest(asset_path(path.parent, relative)) != expected:
            raise ValueError(f"Snapshot checksum mismatch: {relative}")
    if state.geometry_by_source:
        if set(state.geometry_by_source) != set(state.layouts) | set(state.analysis_sweeps):
            raise ValueError("Snapshot geometry/source inventory mismatch")
        for name, geometry in state.geometry_by_source.items():
            if not geometry:
                continue  # Legacy DC sources did not carry row geometry.
            geo = resolve_geometry(geometry)
            content = (path.parent / "data" / f"{name}.pms").read_text(encoding="utf-8")
            for field, unit_field in (("w", "w_um"), ("l", "l_um")):
                match = re.search(r"(?<!\w)" + field + r"=([0-9.eE+-]+)", content)
                if not match or not math.isclose(float(match.group(1)), geo[unit_field], rel_tol=1e-12):
                    raise ValueError(f"Snapshot geometry/PMS mismatch: {name}:{field}")
    if state.model_implementation == "verilog_a":
        validate_source(path.parent / "asmhemt_1010.va")
    else:
        text = (path.parent / "card.lib").read_text(encoding="utf-8")
        values = parse_lib(text)
        if ('.hdl' in text.lower() or values.get('__model_type', '').lower() != 'asm_gan'
                or values.get('version') != 101.):
            raise ValueError("Builtin checkpoint card does not declare asm_gan VERSION=101.0")
    card = ModelCard.model_validate_json((path.parent / "card.json").read_text(encoding="utf-8"))
    validate_card_version(card)
    if card.device_id != state.device_id or state.view_count < len(state.view_fields):
        raise ValueError("Snapshot model/device or view count mismatch")
    return state, card


def latest_state(run_dir: Path) -> Path:
    pointer = json.loads((run_dir / "meqlab_project_state.json").read_text(encoding="utf-8"))
    path = asset_path(run_dir, pointer["state_file"])
    if digest(path) != pointer["sha256"]:
        raise ValueError("Latest project snapshot manifest checksum mismatch")
    return path
