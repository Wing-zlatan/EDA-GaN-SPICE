from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from gan_hemt_agent.models import (
    DatasetKind,
    FitRequest,
    FitResult,
    ModelCard,
    QACheckResult,
    SimulationRequest,
    SimulationResult,
)


class ModelingBackend(ABC):
    name = "base"
    is_official_mcp = False

    def supported_kinds(self) -> set[DatasetKind]:
        """Dataset kinds this backend can simulate; the agent filters stages by it."""

        return set(DatasetKind)

    @abstractmethod
    def health_check(self) -> dict[str, Any]: ...

    @abstractmethod
    def create_session(self, device_id: str, run_dir: Path) -> str: ...

    @abstractmethod
    def catalog_datasets(
        self, device_id: str, device_dir: Path | None = None
    ) -> list[dict[str, Any]]: ...

    @abstractmethod
    def load_card(self, card: ModelCard) -> None: ...

    @abstractmethod
    def simulate(self, request: SimulationRequest) -> SimulationResult: ...

    def run_fit(self, request: FitRequest) -> FitResult:
        """Run the backend's fitting implementation.

        Local backends use the deterministic SciPy optimizer.  The MeQLab
        adapter will override this method and map it to the official MCP tool.
        """
        from gan_hemt_agent.extraction.optimizer import ParameterOptimizer

        return ParameterOptimizer(self).fit(request)

    def run_qa(
        self, card: ModelCard, records: list[dict[str, float]], validation_loss: float
    ) -> list[QACheckResult]:
        from gan_hemt_agent.qa import run_qa

        return run_qa(card, records, validation_loss)

    @abstractmethod
    def save_checkpoint(self, card: ModelCard, path: Path) -> None: ...

    @abstractmethod
    def export_card(self, card: ModelCard, path: Path) -> None: ...

    @abstractmethod
    def close_session(self) -> None: ...
