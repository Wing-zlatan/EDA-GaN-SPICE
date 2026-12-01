from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Annotated, Any, Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator, model_validator

LLM_PROVIDER_DEFAULTS: dict[str, dict[str, str]] = {
    "deepseek": {
        "base_url": "https://api.deepseek.com",
        "model": "deepseek-flash",
        "api_key_env": "DEEPSEEK_API_KEY",
    },
    "mimo": {
        "base_url": "https://api.xiaomimimo.com/v1",
        "model": "mimo-v2.6-flash",
        "api_key_env": "MIMO_API_KEY",
    },
}


class ProjectConfig(BaseModel):
    name: str = "gan-hemt-agent"
    random_seed: int = 20260921
    runs_dir: Path = Path("runs")
    checkpoint_keep: int | None = Field(default=None, ge=4, le=64)


class MeqlabConfig(BaseModel):
    """Connection and adaptation settings for the official PMMS/MeQLab chain."""

    pmms_path: Path = Path("pmms.exe")
    pmms_entry_script: Path | None = None
    meqlab_launcher: Path = Path("meqlab-owned.exe")
    external_ieps: bool = False
    external_ieps_port: int = Field(default=26000,ge=1024,le=65000)
    feature: str = "prim|rf_main|ppei"
    port_start: int = 2008
    port_end: int = 2100
    prjdir: str = "runtime-projects"
    device_type: str = "MOSFET"
    device_polarity: str = "NMOS"
    # Default geometry (um) used when the dataset manifest carries none.
    w_um: float = 200.0
    l_um: float = 0.25
    # Multi-finger support is opt-in until actual NF>1 native parity is checked.
    # W is passed unchanged as per-finger width; A/mm uses W*NF as total width.
    nf_width_convention: Literal["per_finger"] | None = None
    model_source: Path = Path("models/asmhemt_101_0/asmhemt.va")
    model_implementation: Literal["verilog_a", "nano_builtin"] = "verilog_a"
    # PMMS uploads are installation-wide even when projects are independent.
    isolate_uploads: bool = False
    # upload_file writes into the MeQLab installation's model directory.
    # The VA .hdl reference must name that server-side path, not a Windows path.
    server_model_dir: str = ""
    # Multiplier between MeQLab simulated drain current and the agent's
    # records; defaults to 1. No automatic calibration against measured data.
    current_scale: float = 1.0
    initialize_timeout_s: float = 90.0
    call_timeout_s: float = 60.0
    download_timeout_s: float = 300.0
    # MeQLab needs ~100s after spawn before its gRPC port answers.
    unavailable_window_s: float = 220.0
    unavailable_poll_s: float = 3.0
    busy_max_retries: int = 30
    # BUSY rejects a read before execution. Wait for that same download only;
    # this never replays a simulation or restarts a service.
    download_busy_max_retries: int = Field(default=6, ge=0, le=30)
    job_poll_interval_s: float = 2.0
    job_timeout_s: float = 1800.0
    # Only the local first-pass entry that owns both GUI and IEPS can recover.
    # A timed-out Pulse candidate is rejected after confirmed process teardown;
    # it is never replayed on the unsafe session. Zero keeps fail-fast behavior.
    pulse_timeout_recoveries: int = Field(default=2, ge=0, le=5, strict=True)
    # Optional per-source export bound; model compilation retains call_timeout_s.
    pulse_source_timeout_s: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    # Complete native validation: two cards, 12 conditions and 1200 Pulse
    # samples each, checked against the tighter 3e-6 relative criterion.
    pulse_solver_profile: Literal['legacy_strict_v1', 'stable_gate_v2'] = 'stable_gate_v2'
    pulse_stall_window_s: float | None = Field(default=15., ge=5., le=120., allow_inf_nan=False)
    # Explicit per-run owned runtime; cleanup runs only after a full response.
    compact_native_runtime: Path | None = None
    response_cache_max_mib: int | None = Field(default=None, ge=64)
    # Local-SciPy-over-MCP fitting budget (native start_optimize stays off).
    fit_global_maxiter: int = 0
    fit_diff_step: float = Field(default=1e-4, gt=0.0, le=0.1)
    # Opt in only after same-card native verification; keeps the legacy export
    # path available for diagnostic comparisons.
    native_batch_exports: bool = False
    # None preserves older profiles; explicit booleans independently select
    # CV/Pulse even when native_parallel_processes enables standard batching.
    cv_batch_exports: bool | None = None
    native_pulse_batch_exports: bool | None = None
    native_export_batch_size: int = Field(default=16, ge=1, le=32)
    # Fuse the existing refresh and export scripts, preserving their order.
    # Enable only after same-card native comparison; legacy remains available.
    native_batch_fused_refresh: bool = False
    # Standard DC/RF pages use the same vendor simulation/export APIs in a
    # bounded batch. Opt in only after all-domain native parity verification.
    standard_batch_exports: bool = False
    # 同一卡的独立工况交给原厂Nano进程池；缺省保留原串行导出路径。
    native_parallel_processes: int | None = Field(default=None, ge=1, strict=True)
    # Explicitly request additional licensed parallel packs through the vendor
    # API when the initial checked-out capacity is below the requested workers.
    # Never alter license counters or suppress an unsuccessful checkout.
    native_parallel_license_checkout: bool = False
    # 会话数量与会话内PPN独立；多个工程的地址保存在运行资源清单中。
    session_count: int = Field(default=1, ge=1, strict=True)
    session_manifest: Path | None = None
    response_cache: Path | None = None
    # Port of a persistent `meqlab-keepwarm` broker.  Non-zero: try to reuse
    # the broker's PMMS/MeQLab session first;
    # fall back to a direct spawn when nothing listens on the port.
    broker_port: int = 0
    # Explicit opt-in: normal runs shut down their broker-owned server.
    keepwarm_after_run: bool = False

    @model_validator(mode="after")
    def validate_sessions(self):
        if self.session_count > 1 and self.native_parallel_processes is None:
            raise ValueError("Multiple sessions require explicit native_parallel_processes")
        # This validation covers the Nano built-in model. Do not silently
        # migrate another model implementation's numerical recipe.
        if self.model_implementation != 'nano_builtin' and 'pulse_solver_profile' not in self.model_fields_set:
            self.pulse_solver_profile = 'legacy_strict_v1'
        return self

    def batch_exports_for(self, kind: str, export_mode: str | None = None) -> bool:
        if export_mode not in {None, "legacy", "server_batch_v1", "server_batch_fused_v1"}:
            raise ValueError(f"Unknown MeQLab export mode: {export_mode}")
        if export_mode == "legacy":
            return False
        if export_mode is not None:
            if kind == "pulse":
                raise ValueError("Pulse requires its explicit configuration; request batch overrides are disabled")
            if export_mode == "server_batch_fused_v1" and kind != "cv":
                raise ValueError("Fused refresh is a CV-only export mode")
            return True
        parallel = self.native_parallel_processes is not None
        if kind in {"dc_transfer", "dc_output", "sparam"}:
            return self.standard_batch_exports or parallel
        override = {"cv": self.cv_batch_exports, "pulse": self.native_pulse_batch_exports}.get(kind)
        return override if override is not None else self.native_batch_exports or parallel


class BackendConfig(BaseModel):
    kind: str = "ngspice"
    ngspice_executable: Path = Path("../ngspice_asmhemt/.tools/ngspice/Spice64/bin/ngspice_con.exe")
    asmhemt_osdi: Path = Path("models/asmhemt_101_0/asmhemt_1010.osdi")
    asmhemt_source: Path = Path("models/asmhemt_101_0/asmhemt.va")
    timeout_seconds: int = 60
    ngspice_keep_work_files: bool = False
    ngspice_pulse_repair: bool = True
    ngspice_normalize_cache_options: bool = False
    meqlab: MeqlabConfig = MeqlabConfig()


class LLMConfig(BaseModel):
    enabled: bool = True
    required: bool = False
    provider: str = "deepseek"
    api_key_env: str = "DEEPSEEK_API_KEY"
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-flash"
    timeout_seconds: int = 90
    max_retries: int = 2
    api_mode: str = "auto"


class RAGConfig(BaseModel):
    enabled: bool = True
    knowledge_base: Path = Path("knowledge/asmhemt_101_0/chunks.jsonl")
    top_k: int = Field(default=5, ge=1, le=20)
    max_context_chars: int = Field(default=6000, ge=1000, le=30000)
    model_version: str = "101.0.0"


class RefinementSupervisorConfig(BaseModel):
    enabled: bool = False
    run_until_deadline: bool = False
    history_database: Path = Path("knowledge/training_experience.sqlite")
    max_decisions: int = Field(default=100, ge=1, le=1000)
    max_tool_rounds: int = Field(default=3, ge=1, le=8)
    max_tools_per_round: int = Field(default=4, ge=1, le=8)
    decision_timeout_seconds: float = Field(default=90, gt=0, le=300)
    max_output_tokens: int = Field(default=8192, ge=2048, le=32768)
    reasoning_effort: Literal["low", "high", "max"] = "high"
    history_top_k: int = Field(default=8, ge=1, le=20)
    max_parameters_per_decision: int = Field(default=12, ge=1, le=12)
    require_experience_evidence: bool = False
    context_window_tokens: int = Field(default=1000000, ge=8192)
    input_token_budget: int = Field(default=256000, ge=4096)
    context_safety_tokens: int = Field(default=2048, ge=512)
    tool_result_token_budget: int = Field(default=6000, ge=512)
    memory_token_budget: int = Field(default=6000, ge=512)
    context_overflow_retries: int = Field(default=1, ge=0, le=2)
    context_compaction_trigger_ratio: float = Field(default=.8, gt=.5, lt=1)
    context_compaction_target_ratio: float = Field(default=.5, gt=.1, lt=.8)
    context_summary_token_budget: int = Field(default=32000, ge=1024)

    @model_validator(mode="after")
    def validate_context_budget(self):
        if self.input_token_budget + self.max_output_tokens + self.context_safety_tokens > self.context_window_tokens:
            raise ValueError("Input, output and safety token budgets exceed configured context window")
        if max(self.tool_result_token_budget, self.memory_token_budget) > self.input_token_budget:
            raise ValueError("Evidence and memory budgets cannot exceed the input budget")
        if self.context_compaction_target_ratio >= self.context_compaction_trigger_ratio:
            raise ValueError("Compaction target must be below trigger")
        return self

    first_pass_solver_fraction: float = Field(default=.5, gt=0, lt=1)
    first_pass_domain_fraction: float = Field(default=.5, gt=0, lt=1)


class OptimizationConfig(BaseModel):
    fit_simulator: Literal["primary", "ngspice"] = "primary"
    simulator_parity_tolerance: float = Field(default=1e-3, gt=0)
    global_maxiter: int = 6
    global_popsize: int = 5
    local_max_nfev: int = 80
    initial_cv_local_max_nfev: int | None = Field(default=None, ge=4)
    charge_local_max_nfev: int = Field(default=20, ge=1)
    charge_max_training_points: int = Field(default=20, ge=5)
    validation_fraction: float = Field(default=0.2, gt=0, lt=0.5)
    min_improvement: float = 0.01
    stage_max_retries: int = 3
    global_refinement_max_nfev: int = Field(default=30, ge=0)
    extrinsic_max_nfev: int = Field(default=60, ge=0)
    stagnation_patience: int = Field(default=0, ge=0)
    stagnation_trial_patience: int = Field(default=0, ge=0)
    stagnation_relative_threshold: float = Field(default=1e-3, ge=0, lt=1)
    stagnation_noise_multiplier: float = Field(default=10.0, ge=1)


class AgentConfig(BaseModel):
    competition_mode: bool = False
    minimum_mcp_calls_per_device: int = 10
    reserve_minutes: int = 90


class HarnessConfig(BaseModel):
    schedule_mode: Literal["llm", "optimized_fixed"] = "llm"
    wall_seconds: float = Field(default=43200, gt=0)
    finish_reserve_seconds: float = Field(default=1800, ge=0)
    family_domain_budget: int = Field(default=500, ge=10)
    local_max_nfev: int = Field(default=40, ge=1)
    max_family_proposals: int = Field(default=3, ge=1, le=3)
    max_joint_parameters: int = Field(default=12, ge=1, le=12)
    max_repair_parameters: int = Field(default=6, ge=1, le=6)
    max_llm_calls: int = Field(default=80, ge=1)
    llm_time_fraction: float = Field(default=.05, gt=0, le=.05)
    initial_trial_window: int = Field(default=4, ge=4, le=4)
    extended_trial_window: int = Field(default=8, ge=8, le=8)


class AbsoluteTradeoffConfig(BaseModel):
    model_config = {"extra": "forbid"}
    # Equal domain weights; condition terms are soft costs, never QA vetoes.
    domain_weights: dict[str, Annotated[float, Field(gt=0, allow_inf_nan=False)]] = Field(
        default_factory=lambda: {k: 1. for k in ("dc_transfer", "dc_output", "cv", "pulse", "sparam")})
    condition_mean_weight: float = Field(default=.25, ge=0, allow_inf_nan=False)
    condition_worst_weight: float = Field(default=.25, ge=0, allow_inf_nan=False)
    minimum_gain: float = Field(default=.001, gt=0, allow_inf_nan=False)
    noise_floor: float = Field(default=1e-6, ge=0, allow_inf_nan=False)
    noise_multiplier: float = Field(default=10., ge=1, allow_inf_nan=False)

    @field_validator("domain_weights")
    @classmethod
    def complete_weights(cls, value):
        if set(value) != {"dc_transfer", "dc_output", "cv", "pulse", "sparam"}:
            raise ValueError("Absolute tradeoff requires fixed weights for all five domains")
        return value


class ExtractionConfig(BaseModel):
    parameter_recipe: Literal["current", "iccap67_v1"] = "current"
    # Opt-in integration mode; the historical Nano + supervisor path is unchanged.
    first_pass_only: bool = False
    first_pass_allow_partial_recipe: bool = False
    first_pass_skip_steps: list[str] = Field(default_factory=list)
    # Shared profile filters run after construction of the frozen original recipe.
    shared_skip_steps: list[str] = Field(default_factory=list)
    flow: Literal["legacy", "iccap_ex1", "iccap_ex2", "iccap_dc", "iccap_full", "iccap_precision", "intelligent_precision"] = "legacy"
    mode: Literal["reference", "adaptive"] = "adaptive"
    require_full_coverage: bool = False
    evaluation_budget: int = Field(default=500, ge=4)
    relative_floor: float = Field(default=1e-3, gt=0)
    log_floor: float = Field(default=1e-12, gt=0)
    optimizer: Literal["auto", "least_squares", "random_lsq", "minimax_then_lsq"] = "auto"
    adaptive_diff: bool = False
    repeatability_probe: bool = False
    reuse_baseline_checks: bool = False
    first_pass_candidate_target: int | None = Field(default=None, ge=1, strict=True)
    first_pass_candidate_limit: int | None = Field(default=None, ge=1, strict=True)
    max_run_seconds: float | None = Field(default=28800.0, gt=0)
    data_policy: Literal["development", "all"] = "development"
    initial_card: Path | None = None
    precision_scope: Literal["full", "refinement"] = "full"
    only_steps: list[str] = Field(default_factory=list)
    skip_steps: list[str] = Field(default_factory=list)
    post_core_cds_repair: bool = False
    early_cds_repair: bool = False
    force_final_qa: bool = False
    target_two_pass: bool = False
    # Serialized in run_config so old cross-stage-freeze checkpoints cannot silently resume.
    acceptance_policy_version: Literal["stage_local_tradeoff_v2", "stage_absolute_tradeoff_v1"] = "stage_local_tradeoff_v2"
    absolute_tradeoff: AbsoluteTradeoffConfig | None = None
    # Delivery QA only. None preserves historical QA and frozen contracts.
    final_qa_thresholds: dict[str, Annotated[float, Field(gt=0, le=1, allow_inf_nan=False)]] | None = None
    dc_progression_limit: None = None  # Retired: Friday workflow has no DC progression gate.
    stage_target_nrmse: float = Field(default=.005, gt=0, le=.03)
    refinement_target_nrmse: float | None = Field(default=None, gt=0, le=.03)
    # Empty preserves the earlier opt-in all-stage target policy.
    stage_target_steps: list[str] = Field(default_factory=list)
    first_pass_target_overrides: dict[str, Annotated[float, Field(gt=0, le=.03)]] = Field(default_factory=dict)
    rth0_fit_bounds: tuple[float, float] | None = None
    rth0_isolation: bool = False
    rf_gate_local_refinement: bool = False
    first_pass_fraction: float = Field(default=.75, gt=0, lt=1)
    finish_reserve_seconds: float = Field(default=1800, ge=0)
    refinement_chunk_seconds: float = Field(default=900, gt=0)
    search_schedule_version: Literal['fixed_slice_v2', 'stage_local_tradeoff_v2_candidate_schedule_v1',
                                     'stage_local_tradeoff_v2_coupled18h_v1'] = 'fixed_slice_v2'
    candidate_cost_priors: Path | None = None
    candidate_cost_context: str = 'ngspice:bounded_gear_halfstep_reference_v1:jobs12:threads1'
    candidate_cost_margin: float = Field(default=1.3, ge=1, le=3)
    reset_dynamic_initialization: bool = False
    global_model: bool = False
    expand_temperature_parameters: bool = False
    joint_acceptance: Literal["relative_guard", "feasible_tradeoff"] = "relative_guard"
    # Empty preserves the historical policy for all eligible joint stages.
    joint_acceptance_steps: list[str] = Field(default_factory=list)
    joint_dc_pulse_limit: float = Field(default=0.05, gt=0, le=0.05)
    initial_scan_order: Literal["ascending", "coverage"] = "ascending"
    electrothermal_cv_polish: bool = False
    jacobian_mode: Literal["fresh", "guarded_broyden"] = "fresh"
    jacobian_max_reuses: int = Field(default=2, ge=1, le=5)
    jacobian_min_parameters: int = Field(default=2, ge=1)

    @field_validator("max_run_seconds", mode="before")
    @classmethod
    def parse_unlimited_wall(cls, value):
        # TOML has no null literal; keep historical numeric defaults unchanged.
        return None if value == "unlimited" else value

    @model_validator(mode="after")
    def validate_candidate_count(self):
        if self.first_pass_candidate_target is None:
            if self.first_pass_candidate_limit is not None:
                raise ValueError("Candidate attempt limit requires a target")
        elif (self.first_pass_candidate_limit is None
              or self.first_pass_candidate_limit < self.first_pass_candidate_target
              or not self.first_pass_only
              or self.search_schedule_version != "fixed_slice_v2"
              or self.flow != "iccap_precision" or self.parameter_recipe != "iccap67_v1"):
            raise ValueError("Candidate-count first pass requires target<=limit, first_pass_only and original recipe scheduling")
        return self

    @field_validator('rth0_fit_bounds')
    @classmethod
    def validate_rth0_fit_bounds(cls, value):
        from gan_hemt_agent.extraction.rth_guard import resolve_rth0_bounds
        return resolve_rth0_bounds(value)

    @model_validator(mode='after')
    def validate_absolute_tradeoff(self):
        enabled = self.acceptance_policy_version == "stage_absolute_tradeoff_v1"
        if enabled != (self.absolute_tradeoff is not None):
            raise ValueError("Absolute policy and absolute_tradeoff settings must be enabled together")
        if enabled and (self.flow != "iccap_precision" or not self.global_model or not self.force_final_qa):
            raise ValueError("Absolute tradeoff requires precision global model and forced final QA")
        return self

    @field_validator('final_qa_thresholds')
    @classmethod
    def validate_final_qa_thresholds(cls, value):
        if value is not None and (not value or set(value) - {'dc_transfer', 'dc_output', 'cv', 'pulse', 'sparam'}):
            raise ValueError('Final QA thresholds require nonempty known domains')
        return value

    @model_validator(mode='after')
    def validate_rth0_isolation(self):
        if self.rth0_isolation:
            if (self.flow != 'iccap_precision' or self.precision_scope != 'full'
                    or self.rth0_fit_bounds != (1., 25.) or not self.target_two_pass
                    or ((self.only_steps or self.first_pass_skip_steps) and not self.first_pass_only)
                    or {'dc_access', 'dc_selfheating', 'dc_temperature_transfer'} & set(self.skip_steps)):
                raise ValueError('RTH isolation requires full precision flow, 1..25 bounds, two-pass and mandatory thermal prerequisites')
        return self


class EnhancedSearchConfig(BaseModel):
    """Opt-in numerical refinement after the complete original 31 steps."""

    model_config = {"extra": "forbid"}
    enabled: bool = False
    continue_after_qualification: bool = False
    repeat_rounds_until_budget: bool = False
    rounds: int = Field(default=4, ge=1, le=12)
    starts_per_phase: int = Field(default=3, ge=1, le=8)
    local_max_nfev: int = Field(default=40, ge=2, le=200)
    radii: list[float] = Field(default_factory=lambda: [2., 3., 4., 5.])
    seed: int = 20261028
    shortlist_size: int = Field(default=2, ge=1, le=4)
    memo_entries: int = Field(default=64, ge=5, le=128)
    acceptance_policy: Literal["friday_minimax_v1"] = "friday_minimax_v1"
    solver_strategy: Literal[
        "friday_full_jacobian", "friday_split_blocks_v1",
        "budgeted_blocks_v1", "adaptive_selective_v1",
        "fieldplate_response_selected_v1",
    ] = "friday_full_jacobian"
    block_max_parameters: int = Field(default=6, ge=1, le=8)
    block_domain_ceiling: int = Field(default=120, ge=40, le=500)
    block_local_max_nfev: int = Field(default=12, ge=2, le=40)
    jacobian_max_reuses: int = Field(default=2, ge=0, le=2)
    # These ceilings include the first pass; they are not replenished per start.
    # Fresh requests are a subset of all requests; equal defaults keep the total authoritative.
    domain_request_ceiling: int = Field(default=20000, ge=5)
    fresh_domain_request_ceiling: int = Field(default=20000, ge=5)

    @model_validator(mode="after")
    def validate_split_parent_budget(self):
        if self.repeat_rounds_until_budget and not self.continue_after_qualification:
            raise ValueError("Repeating refinement requires continue_after_qualification")
        # Three child blocks need at least two evaluations each. Do not silently
        # multiply a parent's allowance when dividing it among small blocks.
        if self.solver_strategy == "friday_split_blocks_v1" and self.local_max_nfev < 6:
            raise ValueError("Split-block refinement requires local_max_nfev >= 6")
        return self

    @field_validator("radii")
    @classmethod
    def expanding_finite_windows(cls, value):
        import math
        if (not value or any(not math.isfinite(v) or v <= 0 or v > 10 for v in value)
                or any(a > b for a, b in zip(value, value[1:]))):
            raise ValueError("Search radii must be finite, positive, nondecreasing and <=10")
        return value


class Settings(BaseModel):
    root: Path
    # Frozen JSON travels with workers/checkpoints; no cross-environment imports.
    shared_profile: dict[str, Any] | None = None
    task_parameter_space: dict[str, Any] | None = None
    provided_parameters: dict[str, Any] | None = None
    project: ProjectConfig = ProjectConfig()
    backend: BackendConfig = BackendConfig()
    llm: LLMConfig = LLMConfig()
    rag: RAGConfig = RAGConfig()
    optimization: OptimizationConfig = OptimizationConfig()
    agent: AgentConfig = AgentConfig()
    extraction: ExtractionConfig = ExtractionConfig()
    harness: HarnessConfig = HarnessConfig()
    refinement_supervisor: RefinementSupervisorConfig = RefinementSupervisorConfig()
    enhanced_search: EnhancedSearchConfig = EnhancedSearchConfig()

    @field_validator("provided_parameters")
    @classmethod
    def validate_provided_parameters(cls, value):
        from gan_hemt_agent.provided_parameters import validate_contract
        return validate_contract(value)

    @model_validator(mode='after')
    def validate_enhanced_target_scope(self):
        if self.enhanced_search.enabled:
            if self.extraction.data_policy != 'all':
                raise ValueError('Enhanced precision requires all target data, not a validation-only subset')
            from gan_hemt_agent.extraction.precision_limits import LIMITS as limits
            if self.extraction.final_qa_thresholds not in (None, limits):
                raise ValueError('Enhanced precision requires declared DC 2%, CV/S 5%, Pulse 3% thresholds')
            self.extraction.final_qa_thresholds = dict(limits)
        return self

    @field_validator("shared_profile")
    @classmethod
    def validate_frozen_shared_profile(cls, value):
        if value is not None:
            from gan_config import validate_profile
            validate_profile(value)
        return value

    def resolve_paths(self) -> Settings:
        self.refinement_supervisor.history_database = (
            self.root / self.refinement_supervisor.history_database).resolve()
        self.project.runs_dir = (self.root / self.project.runs_dir).resolve()
        self.backend.ngspice_executable = (self.root / self.backend.ngspice_executable).resolve()
        self.backend.asmhemt_osdi = (self.root / self.backend.asmhemt_osdi).resolve()
        self.backend.asmhemt_source = (self.root / self.backend.asmhemt_source).resolve()
        self.backend.meqlab.pmms_path = (self.root / self.backend.meqlab.pmms_path).resolve()
        if self.backend.meqlab.pmms_entry_script is not None:
            self.backend.meqlab.pmms_entry_script=(self.root/self.backend.meqlab.pmms_entry_script).resolve()
        self.backend.meqlab.meqlab_launcher = (
            self.root / self.backend.meqlab.meqlab_launcher
        ).resolve()
        self.backend.meqlab.model_source = (self.root / self.backend.meqlab.model_source).resolve()
        if self.backend.meqlab.response_cache is not None:
            self.backend.meqlab.response_cache = (self.root / self.backend.meqlab.response_cache).resolve()
        self.rag.knowledge_base = (self.root / self.rag.knowledge_base).resolve()
        if self.extraction.initial_card:
            self.extraction.initial_card = (self.root / self.extraction.initial_card).resolve()
        return self


def load_settings(path: Path | None = None, *, load_env_file: bool = True) -> Settings:
    root = Path(__file__).resolve().parents[2]
    if load_env_file:
        load_dotenv(root / ".env", override=False)
    config_path = path or root / "config" / "default.toml"
    raw = tomllib.loads(config_path.read_text(encoding="utf-8"))
    native = raw.get("backend", {}).get("meqlab", {})
    if native.get("session_manifest"):
        native["session_manifest"] = str((config_path.parent / native["session_manifest"]).resolve())
    raw["root"] = root
    llm = raw.setdefault("llm", {})
    configured_provider = str(llm.get("provider", "deepseek")).strip().lower()
    provider = os.getenv("LLM_PROVIDER", configured_provider).strip().lower()
    provider_defaults = LLM_PROVIDER_DEFAULTS.get(
        provider,
        {
            "base_url": str(llm.get("base_url", "")),
            "model": str(llm.get("model", "")),
            "api_key_env": "LLM_API_KEY",
        },
    )
    provider_prefix = provider.upper().replace("-", "_")
    provider_changed = provider != configured_provider
    configured_base_url = (
        provider_defaults["base_url"] if provider_changed else llm.get("base_url")
    ) or provider_defaults["base_url"]
    configured_model = (
        provider_defaults["model"] if provider_changed else llm.get("model")
    ) or provider_defaults["model"]
    configured_key_env = (
        provider_defaults["api_key_env"] if provider_changed else llm.get("api_key_env")
    ) or provider_defaults["api_key_env"]
    llm["provider"] = provider
    llm["base_url"] = (
        os.getenv("LLM_BASE_URL") or os.getenv(f"{provider_prefix}_BASE_URL") or configured_base_url
    )
    llm["model"] = (
        os.getenv("LLM_MODEL") or os.getenv(f"{provider_prefix}_MODEL") or configured_model
    )
    llm["api_key_env"] = os.getenv("LLM_API_KEY_ENV", configured_key_env)
    return Settings.model_validate(raw).resolve_paths()
