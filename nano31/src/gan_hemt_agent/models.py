from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class DatasetKind(StrEnum):
    DC_TRANSFER = "dc_transfer"
    DC_OUTPUT = "dc_output"
    CV = "cv"
    PULSE = "pulse"
    SPARAM = "sparam"


class StageName(StrEnum):
    VOFF = "voff"
    SUBTHRESHOLD = "subthreshold"
    DIBL = "dibl"
    MOBILITY = "mobility"
    ACCESS_LINEAR = "access_linear"
    ACCESS_SATURATION = "access_saturation"
    THERMAL = "thermal"
    TEMPERATURE = "temperature_scaling"
    CHARGE = "charge"
    CV_BASE = "cv_base"
    CV_SHAPE = "cv_shape"
    CV_DRAIN = "cv_drain"
    THERMAL_TRANSIENT = "thermal_transient"
    TRAP = "trap"
    TRAP_TIME = "trap_time"
    TRAP_AMPLITUDE = "trap_amplitude"
    DYNAMIC_RON = "dynamic_ron"
    RF_PARASITIC = "rf_parasitic"
    RF_GATE = "rf_gate"
    GLOBAL = "global_refinement"


class DecisionAction(StrEnum):
    TIGHTEN_BOUNDS = "tighten_bounds"
    SHIFT_BOUNDS = "shift_bounds"
    ADJUST_WEIGHTS = "adjust_weights"
    CHANGE_INITIALIZATION = "change_initialization"
    UNFREEZE_ADJACENT = "unfreeze_adjacent"
    ROLLBACK_REORDER = "rollback_reorder"
    ACCEPT_DEGRADED = "accept_degraded"
    CONTINUE = "continue"


class DatasetManifest(BaseModel):
    device_id: str
    kind: DatasetKind
    path: Path
    columns: dict[str, str]
    units: dict[str, str] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class DatasetSpec(BaseModel):
    """One measured/synthetic dataset in a multi-analysis device bundle."""

    id: str
    kind: DatasetKind
    path: Path
    format: Literal["csv", "touchstone", "pulse_pms"] = "csv"
    columns: dict[str, str] = Field(default_factory=dict)
    units: dict[str, str] = Field(default_factory=dict)
    conditions: dict[str, Any] = Field(default_factory=dict)
    protocol: dict[str, Any] = Field(default_factory=dict)
    reference_plane: Literal["device", "fixture"] = "device"
    z0_ohm: float = Field(default=50.0, gt=0)
    fixture_path: Path | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    geometry: dict[str, float] = Field(default_factory=dict)
    geometry_id: str = ""


class DatasetBundleManifest(BaseModel):
    schema_version: int = 2
    device_id: str
    datasets: list[DatasetSpec]
    geometry: dict[str, float] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ParameterSpec(BaseModel):
    name: str
    value: float
    lower: float
    upper: float
    unit: str = ""
    positive: bool = False
    source: str = "default"

    @field_validator("upper")
    @classmethod
    def upper_exceeds_lower(cls, value: float, info: Any) -> float:
        lower = info.data.get("lower")
        if lower is not None and value <= lower:
            raise ValueError("upper bound must be greater than lower bound")
        return value


class ModelCard(BaseModel):
    model_name: str = "asmhemt"
    model_version: str = "101.0.0"
    device_id: str
    parameters: dict[str, ParameterSpec]
    metadata: dict[str, Any] = Field(default_factory=dict)

    def values(self) -> dict[str, float]:
        return {name: spec.value for name, spec in self.parameters.items()}

    def updated(self, values: dict[str, float], source: str = "fit") -> ModelCard:
        allowed = self.metadata.get("shared_active_parameters")
        if allowed is not None:
            frozen_changes = [n for n, v in values.items()
                              if n not in allowed and (n not in self.parameters or v != self.parameters[n].value)]
            if frozen_changes:
                raise ValueError(f"{source}: cannot modify fixed shared parameters {sorted(frozen_changes)}")
        if self.metadata.get('rth0_fit_bounds') is not None:
            from gan_hemt_agent.extraction.rth_guard import check_rth0_value, validate_rth0_card
            validate_rth0_card(self)
            if 'RTH0' in values:
                check_rth0_value(values['RTH0'], self.metadata['rth0_fit_bounds'], context=source,
                                task_bounds=self.metadata.get('shared_task_rth0_bounds'))
        clone = self.model_copy(deep=True)
        for name, value in values.items():
            spec = clone.parameters[name]
            spec.value = min(max(float(value), spec.lower), spec.upper)
            spec.source = source
        return clone


class ControllerProfile(BaseModel):
    name: str
    parameters: dict[str, int | float] = Field(default_factory=dict)


class ExtrinsicNetwork(BaseModel):
    rg: float = Field(default=0.0, ge=0)
    rd: float = Field(default=0.0, ge=0)
    rs: float = Field(default=0.0, ge=0)
    lg: float = Field(default=0.0, ge=0)
    ld: float = Field(default=0.0, ge=0)
    ls: float = Field(default=0.0, ge=0)
    cpg: float = Field(default=0.0, ge=0)
    cpd: float = Field(default=0.0, ge=0)


class ModelPackage(BaseModel):
    intrinsic_card: ModelCard
    controller_profiles: dict[str, ControllerProfile] = Field(default_factory=dict)
    extrinsic_network: ExtrinsicNetwork = Field(default_factory=ExtrinsicNetwork)
    provenance: dict[str, Any] = Field(default_factory=dict)


class ParameterGroup(BaseModel):
    parameter_blocks: list[list[str]] = Field(default_factory=list)
    stage: StageName
    parameters: list[str]
    required_kinds: list[DatasetKind]
    description: str
    step_id: str = ""

    source: str = ""
    primary_kind: DatasetKind | None = None
    selection: str = "all"
    objective: Literal["legacy", "relative", "absolute", "log", "normalized"] = "legacy"
    targets: list[str] = Field(default_factory=list)
    optimizer: Literal["least_squares", "random_lsq", "minimax_then_lsq"] = "least_squares"
    joint_kinds: list[DatasetKind] = Field(default_factory=list)
    initialization: Literal["none", "pulse_window", "log_scan", "junction_branch", "cold_cv", "thermal_branches"] = "none"
    derived_parameters: list[str] = Field(default_factory=list)


class SimulationRequest(BaseModel):
    device_id: str
    kind: DatasetKind
    card: ModelCard
    points: list[dict[str, Any]]
    temperature: float = 300.0
    profile: str = "static"
    options: dict[str, Any] = Field(default_factory=dict)


class SimulationResult(BaseModel):
    success: bool
    kind: DatasetKind
    records: list[dict[str, Any]] = Field(default_factory=list)
    elapsed_seconds: float = 0.0
    message: str = ""
    cache_hit: bool = False


class FitRequest(BaseModel):
    stage: StageName
    card: ModelCard
    train_records: list[dict[str, Any]]
    validation_records: list[dict[str, Any]]
    parameters: list[str]
    max_evaluations: int = 100
    kind: DatasetKind = DatasetKind.DC_TRANSFER
    target_columns: list[str] = Field(default_factory=list)
    loss_weights: dict[str, float] = Field(default_factory=dict)
    profile: str = "static"
    optimizer_engine: Literal["legacy", "iccap_port"] = "legacy"
    algorithm: Literal["least_squares", "random_lsq", "minimax_then_lsq"] = "least_squares"
    objective: Literal["legacy", "relative", "absolute", "log", "normalized"] = "legacy"
    relative_floor: float = Field(default=1e-3, gt=0)
    log_floor: float = Field(default=1e-12, gt=0)
    evaluation_budget: int = Field(default=500, ge=4)
    random_seed: int = 20260921
    step_id: str = ""
    observable_expansion: bool = False
    # Opt-in diagnostics keep historical reference runs reproducible.
    adaptive_diff: bool = False
    repeatability_probe: bool = False
    reuse_baseline_checks: bool = False
    candidate_trial_target: int | None = Field(default=None, ge=1, strict=True)
    candidate_trial_limit: int | None = Field(default=None, ge=1, strict=True)

    @model_validator(mode="after")
    def validate_candidate_quota(self):
        if ((self.candidate_trial_target is None) != (self.candidate_trial_limit is None)
                or self.candidate_trial_target is not None and self.candidate_trial_target > self.candidate_trial_limit):
            raise ValueError("Candidate quota requires both target and limit, with target<=limit")
        return self
    jacobian_mode: Literal["fresh", "guarded_broyden"] = "fresh"
    jacobian_max_reuses: int = Field(default=2, ge=1, le=5)
    sensitivity_steps: list[float] = Field(default_factory=lambda: [1e-4, 1e-3, 1e-2])
    # Empty/None retains historical behavior. Values are normalized coordinate
    # increments, including the existing logarithmic transform where applicable.
    steps_by_parameter: dict[str, list[float]] = Field(default_factory=dict)
    fit_diff_step: float | None = Field(default=None, gt=0, le=.1)
    max_runtime_seconds: float | None = Field(default=28800.0, gt=0)
    joint_train_records: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
    joint_validation_records: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
    initial_candidates: list[dict[str, float]] = Field(default_factory=list)
    rth0_profile_values: list[float] = Field(default_factory=list)
    local_start_count: int = Field(default=1, ge=1, le=4)
    local_window_radius: float = Field(default=1.0, gt=0, le=1.0)
    stagnation_patience: int = Field(default=0, ge=0)
    stagnation_trial_patience: int = Field(default=0, ge=0)
    prior_trial_best_losses: list[float] = Field(default_factory=list)
    prior_trial_window_extended: bool = False
    stagnation_relative_threshold: float = Field(default=1e-3, ge=0, lt=1)
    stagnation_noise_multiplier: float = Field(default=10.0, ge=1)
    manual_stop_parameters: dict[str, float] = Field(default_factory=dict)
    resume_start_parameters: dict[str, float] = Field(default_factory=dict)
    prior_search_evaluations: int = Field(default=0, ge=0)
    seed_projection: Literal["none", "cv_cds", "cv_offsets"] = "none"
    quality_target_nrmse: float | None = Field(default=None, gt=0)
    quality_records: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
    search_deadline_epoch: float | None = None
    cumulative_solver_budget: bool = False
    candidate_block: dict[str, Any] = Field(default_factory=dict)
    # Opt-in joint search shares the acceptance ceilings; stage targets stay local.
    tradeoff_scope: Literal["none", "dc_cv", "five_domain"] = "none"
    tradeoff_baseline_losses: dict[str, float] = Field(default_factory=dict)
    tradeoff_baseline_conditions: dict[str, dict[str, float]] = Field(default_factory=dict)
    tradeoff_dc_pulse_limit: float = Field(default=.05, gt=0, le=.05)
    tradeoff_min_improvement: float = Field(default=.01, ge=0, lt=1)


class FitResult(BaseModel):
    stage: StageName
    success: bool
    card: ModelCard
    train_loss: float
    validation_loss: float
    evaluations: int
    message: str = ""
    component_losses: dict[str, float] = Field(default_factory=dict)
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class QACheckResult(BaseModel):
    name: str
    passed: bool
    severity: str = "required"
    evidence: dict[str, Any] = Field(default_factory=dict)


class AgentDecision(BaseModel):
    action: DecisionAction
    candidate_id: str | None = None
    stage: StageName | None = None
    parameter_group: list[str] = Field(default_factory=list)
    reason_codes: list[str] = Field(default_factory=list)
    rationale: str = ""


class DecisionCandidate(BaseModel):
    id: str
    action: DecisionAction
    stage: StageName
    parameters: list[str]
    dataset_ids: list[str] = Field(default_factory=list)
    weight_profile: str = "target_focus"
    optimizer_profile: str = "local"
    bound_scale: float = Field(default=1.0, gt=0)
    seed_offset: int = 0
    description: str = ""


class ToolEvent(BaseModel):
    timestamp: str
    event: str
    backend: str
    device_id: str | None = None
    success: bool = True
    elapsed_seconds: float = 0.0
    details: dict[str, Any] = Field(default_factory=dict)


class AgentState(BaseModel):
    """Serializable public snapshot of the extraction state."""

    run_id: str
    device_id: str
    phase: str = "initialized"
    stage_index: int = 0
    stage_retry: int = 0
    current_stage: StageName | None = None
    current_card: ModelCard | None = None
    best_card: ModelCard | None = None
    best_validation_loss: float = float("inf")
    tool_call_count: int = 0
    llm_call_count: int = 0
    warnings: list[str] = Field(default_factory=list)
