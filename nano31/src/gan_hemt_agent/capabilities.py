from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

_PARAMETER = re.compile(
    r"`(?P<macro>MPR|MPI|IPR|IPI)[A-Za-z]+\(\s*(?P<name>[A-Za-z0-9_]+)\s*,\s*(?P<default>[^,]+)"
)
_VERSION = re.compile(r"ASM HEMT Model Version\s+([0-9.]+)", re.IGNORECASE)


def inspect_model_capabilities(source: Path, osdi: Path) -> dict[str, Any]:
    result: dict[str, Any] = {
        "ok": source.exists() and osdi.exists(),
        "source": str(source),
        "osdi": str(osdi),
    }
    if not result["ok"]:
        return result
    text = source.read_text(encoding="utf-8", errors="replace")
    parameters: dict[str, dict[str, str]] = {}
    for match in _PARAMETER.finditer(text):
        name = match.group("name").upper()
        parameters[name] = {
            "kind": "instance" if match.group("macro").startswith("IP") else "model",
            "default_expression": match.group("default").strip(),
        }
    version = _VERSION.search(text)
    trap_match = re.search(r"`MPIcc\(\s*trapmod\s*,[^,]+,[^,]+,[^,]+,\s*([^,]+)", text)
    result.update(
        {
            "model_version": version.group(1) if version else "unknown",
            "parameter_count": len(parameters),
            "parameter_names": sorted(parameters),
            "trapmod_source_max": trap_match.group(1).strip() if trap_match else "unknown",
            "manual_trapmod_max": 3,
            "source_extensions": bool(trap_match and trap_match.group(1).strip() != "3"),
            "source_sha256": _sha256(source),
            "osdi_sha256": _sha256(osdi),
        }
    )
    if osdi.name == "asmhemt_1010.osdi":
        try:
            receipt = json.loads((osdi.parent / "build.json").read_text(encoding="utf-8-sig"))
            expected = receipt["files"]
            verified = (
                receipt["model_version"] == result["model_version"] == "101.0.0"
                and expected["asmhemt.va"].upper() == result["source_sha256"]
                and expected[osdi.name].upper() == result["osdi_sha256"]
            )
        except (OSError, ValueError, KeyError):
            verified = False
        result["build_receipt_verified"] = verified
        result["ok"] = bool(result["ok"] and verified)
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()
