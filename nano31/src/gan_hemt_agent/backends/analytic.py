from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from gan_hemt_agent.audit import AuditLogger
from gan_hemt_agent.backends.base import ModelingBackend
from gan_hemt_agent.models import DatasetKind, ModelCard, SimulationRequest, SimulationResult


class AnalyticBackend(ModelingBackend):
    """Fast deterministic stand-in used to test the complete agent loop."""

    name = "analytic"

    def __init__(self, audit: AuditLogger | None = None):
        self.audit = audit
        self.session_id: str | None = None
        self.run_dir: Path | None = None

    def health_check(self) -> dict[str, Any]:
        return {"ok": True, "backend": self.name, "purpose": "deterministic test double"}

    def create_session(self, device_id: str, run_dir: Path) -> str:
        self.session_id = f"analytic-{device_id}-{uuid.uuid4().hex[:8]}"
        self.run_dir = run_dir
        run_dir.mkdir(parents=True, exist_ok=True)
        self._log("tool.create_session", device_id=device_id, session_id=self.session_id)
        return self.session_id

    def catalog_datasets(
        self, device_id: str, device_dir: Path | None = None
    ) -> list[dict[str, Any]]:
        self._log("tool.catalog_datasets", device_id=device_id)
        return [{"kind": kind, "device_id": device_id} for kind in DatasetKind]

    def load_card(self, card: ModelCard) -> None:
        self._log("tool.load_card", device_id=card.device_id, model=card.model_version)

    @staticmethod
    def _softplus(value: np.ndarray, scale: float = 0.08) -> np.ndarray:
        z = np.clip(value / scale, -60.0, 60.0)
        return scale * np.log1p(np.exp(z))

    @classmethod
    def dc_current(
        cls, vgs: np.ndarray, vds: np.ndarray, temperature: np.ndarray, p: dict[str, float]
    ) -> np.ndarray:
        vt = 8.617333262e-5 * temperature
        vdscale = max(p["VDSCALE"], 1e-9)
        vth = p["VOFF"] - p["ETA0"] * vds * (1.0 - np.exp(-np.abs(vds) / vdscale))
        n_eff = np.maximum(p["NFACTOR"] * (1.0 + p["CDSCD"] * np.abs(vds)), 0.5)
        vov = vgs - vth
        overdrive = cls._softplus(vov)
        sub = 1e-8 * np.exp(np.minimum(vov / np.maximum(n_eff * vt, 1e-6), 0.0))
        access_vsat_scale = max(p["VSATACCS"] / 5.0e4 * 1.5, 1e-6)
        saturation = np.tanh(np.maximum(vds, 0.0) / access_vsat_scale)
        raw = 10.0 * p["U0"] * overdrive**2 * saturation
        access_density = max(p["NS0ACCS"] / 5.0e17, 1e-8)
        access = 1.0 / (1.0 + raw * 0.08 / access_density)
        # Keep the deterministic test double monotone in VGS.  The previous
        # raw-current-dependent thermal term could overpower channel current and
        # create a non-physical Id-Vg peak.  Detailed electrothermal behaviour is
        # exercised by ngspice; here a mild drain-bias derating is sufficient.
        thermal = 1.0 / (1.0 + p["RTH0"] * 1.0e-4 * np.maximum(vds, 0.0))
        temp_scale = (300.0 / np.maximum(temperature, 1.0)) ** 1.2
        return np.maximum((sub + raw) * access * thermal * temp_scale, 0.0)

    def simulate(self, request: SimulationRequest) -> SimulationResult:
        started = time.perf_counter()
        points = request.points
        if request.kind == DatasetKind.CV:
            records = self._simulate_cv(points, request.card)
        elif request.kind == DatasetKind.PULSE:
            records = self._simulate_pulse(points, request.card, request.temperature)
        elif request.kind == DatasetKind.SPARAM:
            records = self._simulate_sparam(points, request.card, request.temperature)
        elif request.kind in {DatasetKind.DC_TRANSFER, DatasetKind.DC_OUTPUT}:
            records = self._simulate_dc(points, request.card, request.temperature)
        else:
            return SimulationResult(
                success=False, kind=request.kind, message="unsupported analysis"
            )
        elapsed = time.perf_counter() - started
        self._log(
            "tool.simulate",
            device_id=request.device_id,
            kind=request.kind,
            points=len(points),
            elapsed_seconds=elapsed,
        )
        return SimulationResult(
            success=True, kind=request.kind, records=records, elapsed_seconds=elapsed
        )

    def _simulate_dc(
        self, points: list[dict[str, float]], card: ModelCard, default_temperature: float
    ) -> list[dict[str, float]]:
        vgs = np.array([row["vgs"] for row in points], dtype=float)
        vds = np.array([row["vds"] for row in points], dtype=float)
        temp = np.array([row.get("temperature", default_temperature) for row in points])
        current = self.dc_current(vgs, vds, temp, card.values())
        return [
            {
                **row,
                "temperature": float(temp[index]),
                "id": float(current[index]),
            }
            for index, row in enumerate(points)
        ]

    @staticmethod
    def _simulate_cv(points: list[dict[str, float]], card: ModelCard) -> list[dict[str, float]]:
        p = card.values()
        records: list[dict[str, float]] = []
        for row in points:
            vgs = float(row["vgs"])
            vds = max(float(row.get("vds", 0.0)), 0.0)
            slope = max(p["BDOSI"], 0.01)
            centroid = p["QM0I"] + p["ADOSI"]
            inversion = 1.0 / (
                1.0 + np.exp(np.clip(-slope * (vgs - p["VOFF"] - centroid), -60, 60))
            )
            drain_rolloff = 1.0 / (1.0 + vds / max(p["VDSATCV"], 1.0e-9))
            cgs = p["CGSO"] + 1.2e-12 * inversion * drain_rolloff
            cgd = p["CGDO"] + p["CGDL"] * drain_rolloff + 0.25e-12 * inversion / (1.0 + vds)
            depletion = p["CJ0"] / (1.0 + vds / max(p["VBI"], 1.0e-6)) ** p["MZ"]
            cds = p["CDSO"] + depletion + p["AJ"] * 1.0e-13 * np.exp(-vds / max(p["DJ"], 1.0e-6))
            records.append(
                {
                    **row,
                    "cgs": float(cgs),
                    "cgd": float(cgd),
                    "cds": float(cds),
                    "cgg": float(cgs + cgd),
                }
            )
        return records

    def _simulate_pulse(
        self, points: list[dict[str, float]], card: ModelCard, default_temperature: float
    ) -> list[dict[str, float]]:
        p = card.values()
        records: list[dict[str, float]] = []
        for row in points:
            t = max(float(row.get("time", 0.0)), 0.0)
            temp = float(row.get("temperature", default_temperature))
            dc = float(
                self.dc_current(
                    np.array([row["vgs"]]), np.array([row["vds"]]), np.array([temp]), p
                )[0]
            )
            thermal_tau = max(p["RTH0"] * p["CTH0"], 1.0e-12)
            thermal = 0.08 * (1.0 - np.exp(-t / thermal_tau))
            trap1 = 1.0 - np.exp(-t / max(p["CTRAP1"], 1.0e-12))
            trap2 = 1.0 - np.exp(-t / max(p["CTRAP2"], 1.0e-12))
            amplitude = (
                0.02 * abs(p["A1"])
                + 0.01 * abs(p["VOFFTR"] + p["ETA0TR"] + p["CDSCDTR"])
                + 0.01 * abs(p["RONTR1"] + p["RONTR2"] + p["RONTR3"])
            )
            factor = max(1.0 - thermal - amplitude * (0.6 * trap1 + 0.4 * trap2), 0.02)
            records.append({**row, "temperature": temp, "id": dc * factor})
        return records

    def _simulate_sparam(
        self, points: list[dict[str, float]], card: ModelCard, default_temperature: float
    ) -> list[dict[str, float]]:
        p = card.values()
        cv = self._simulate_cv(points, card)
        records: list[dict[str, float]] = []
        z0 = 50.0
        eye = np.eye(2, dtype=complex)
        for row, caps in zip(points, cv, strict=True):
            frequency = float(row["frequency"])
            omega = 2.0 * np.pi * frequency
            vgs = float(row.get("vgs", 0.0))
            vds = float(row.get("vds", 5.0))
            temp = float(row.get("temperature", default_temperature))
            dv = 1.0e-4
            ip = self.dc_current(np.array([vgs + dv]), np.array([vds]), np.array([temp]), p)[0]
            im = self.dc_current(np.array([vgs - dv]), np.array([vds]), np.array([temp]), p)[0]
            gm = max((ip - im) / (2.0 * dv), 0.0)
            idp = self.dc_current(np.array([vgs]), np.array([vds + dv]), np.array([temp]), p)[0]
            idm = self.dc_current(
                np.array([vgs]), np.array([max(vds - dv, 0.0)]), np.array([temp]), p
            )[0]
            gds = max((idp - idm) / (2.0 * dv), 1.0e-9)
            cgs, cgd, cds = caps["cgs"], caps["cgd"], caps["cds"]
            rg = max(p["RSHG"] * max(p["XGW"], 1.0e-9) * 1.0e3, 1.0e-6)
            y = np.array(
                [
                    [1.0 / rg + 1j * omega * (cgs + cgd), -1j * omega * cgd],
                    [gm - 1j * omega * cgd, gds + 1j * omega * (cgd + cds)],
                ],
                dtype=complex,
            )
            s = (eye - z0 * y) @ np.linalg.inv(eye + z0 * y)
            output = {**row}
            for i in range(2):
                for j in range(2):
                    output[f"s{i + 1}{j + 1}_re"] = float(s[i, j].real)
                    output[f"s{i + 1}{j + 1}_im"] = float(s[i, j].imag)
            records.append(output)
        return records

    def save_checkpoint(self, card: ModelCard, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(card.model_dump_json(indent=2), encoding="utf-8")
        self._log("tool.save_checkpoint", device_id=card.device_id, path=str(path))

    def export_card(self, card: ModelCard, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = card.model_dump(mode="json")
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        spice_path = path.with_suffix(".model")
        params = " ".join(
            f"{name.lower()}={spec.value:.12g}" for name, spec in card.parameters.items()
        )
        spice_path.write_text(f".model {card.device_id} asmhemt {params}\n", encoding="ascii")
        self._log("tool.export_card", device_id=card.device_id, path=str(path))

    def close_session(self) -> None:
        self._log("tool.close_session", session_id=self.session_id)
        self.session_id = None

    def _log(self, event: str, **details: Any) -> None:
        if self.audit:
            self.audit.log(event, backend=self.name, **details)
