"""101.0 cards for MeQLab's HSPICE reader.

MeQLab maps MOS measurement data to four electrical ports. Wrap the unmodified
five-port VA in a four-port subcircuit, keeping its thermal node internal.
The inner .MODEL node is named core; MCP set_param must address that node.
"""

from __future__ import annotations

import re
from typing import Any

from gan_hemt_agent.controller_profiles import controller_switches
from gan_hemt_agent.model_baseline import parameter_catalogue, validate_card_version
from gan_hemt_agent.models import ModelCard

_MODEL_HEADER_RE = re.compile(r"^\s*\.MODEL\s+(?P<name>\S+)\s+(?P<type>\S+).*$", re.IGNORECASE)
_ASSIGN_RE = re.compile(r"(?P<key>[A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?P<value>[^\s]+)")


def dump_lib(
    card: ModelCard,
    *,
    model_name: str = "asmhemt1010",
    va_path: str = "asmhemt_1010.va",
    profile_switches: dict[str, int | float] | None = None,
    header_comment: str | None = None,
    model_implementation: str = "verilog_a",
) -> str:
    validate_card_version(card)
    if model_implementation not in {"verilog_a", "nano_builtin"}:
        raise ValueError(f"Unknown model implementation: {model_implementation}")
    if '"' in va_path or "\n" in va_path or "\r" in va_path:
        raise ValueError("Invalid VA include path")
    values = {name.lower(): entry["default"] for name, entry in parameter_catalogue().items()}
    # The integration entry binds these explicit fixed values before any
    # evaluation. They are never optimizer coordinates or MCP set_param rows.
    values.update({name.lower(): value for name, value in
                   card.metadata.get("fixed_context_parameters", {}).items()})
    values.update({name.lower(): spec.value for name, spec in card.parameters.items()})
    # Access resistance and TRAPMOD=2/3 Ron contributions are bypassed at 0.
    switches = controller_switches()
    explicit = card.metadata.get("profile_and_instance_parameters", {})
    # 完整配置中的实例及机制参数也需写入模型声明，避免原声明默认值覆盖交接上下文。
    values.update({name.lower(): value for name, value in explicit.items()})
    switches.update({key: explicit[key.upper()] for key in switches if key.upper() in explicit})
    declared = card.metadata.get("shared_controller_profiles")
    if declared:
        requested = {name.upper(): value for name, value in (profile_switches or {"TRAPMOD": explicit["TRAPMOD"]}).items()}
        matches = [value for value in declared.values() if all(value.get(k) == v for k, v in requested.items())]
        if not matches or any(value != matches[0] for value in matches):
            raise ValueError("Native controller profile is not uniquely declared by the frozen task")
        switches = {name.lower(): value for name, value in matches[0].items()}
    elif profile_switches:
        if card.metadata.get("shared_profile_sha256") and any(
                key.upper() in explicit and explicit[key.upper()] != value
                for key, value in profile_switches.items()):
            raise ValueError("Native controller profile conflicts with the frozen task switches")
        switches.update({key.lower(): value for key, value in profile_switches.items()})
    values.update(switches)
    if int(values["trapmod"]) not in range(4):
        raise ValueError("ASM-HEMT 101.0 supports TRAPMOD 0..3")
    geometry = card.metadata.get("profile_and_instance_parameters", {})
    device_defaults = (f"w={geometry['W']:.15g} l={geometry['L']:.15g} nf={geometry['NF']:.15g}"
                       if {"W", "L", "NF"} <= set(geometry) else "w=200u l=0.25u nf=1")
    plate_geometry = {}
    if card.metadata.get('field_plate_contract'):
        from gan_hemt_agent.extraction.fieldplates import effective_values, geometry_values
        plate_geometry = geometry_values(effective_values(card))
        device_defaults += ''.join(f' {n.lower()}={v:.15g}' for n, v in plate_geometry.items())
    if model_implementation == 'nano_builtin':
        from gan_config.native_model import builtin_model_text
        return (f"* {header_comment or f'ASM-HEMT {card.model_version} card for {card.device_id}'}\n"
                '* Full defaults from the 101.0 VA declarations, with fitted values overlaid\n'
                + builtin_model_text(values, model_name=model_name, geometry=device_defaults,
                                     instance_parameters=plate_geometry))
    lines = [
        f"* {header_comment or f'ASM-HEMT {card.model_version} card for {card.device_id}'}",
        "* Full defaults from the 101.0 VA declarations, with fitted values overlaid",
        f'.hdl "{va_path}"',
        f".SUBCKT {model_name} d g s b {device_defaults}",
        ".MODEL core asmhemt",
    ]
    for name, value in values.items():
        lines.append(f"+{name} = {value:.15g}")
    instance = "Xcore d g s b dt core"
    extra = ''.join(f' {n.lower()}={n.lower()}' for n in plate_geometry)
    lines.extend([f"{instance} w=w l=l nf=nf{extra}", f".ENDS {model_name}"])
    return "\n".join(lines) + "\n"


def parse_lib(text: str) -> dict[str, Any]:
    """Extract parameter values from a `.MODEL` block (first one wins)."""

    params: dict[str, Any] = {}
    inside = False
    for raw in text.splitlines():
        header = _MODEL_HEADER_RE.match(raw)
        if header:
            if inside:
                break
            inside = True
            params["__model_name"] = header.group("name")
            params["__model_type"] = header.group("type")
            continue
        if not inside:
            continue
        if raw.strip().startswith("*"):
            continue
        if raw.strip() and not raw.lstrip().startswith("+"):
            break
        for match in _ASSIGN_RE.finditer(raw):
            key = match.group("key").lower()
            try:
                params[key] = float(match.group("value"))
            except ValueError:
                params[key] = match.group("value")
    return params
