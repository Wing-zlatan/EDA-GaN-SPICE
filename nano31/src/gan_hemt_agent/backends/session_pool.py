from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass
import json
from pathlib import Path, PurePosixPath
from threading import Event
import time
from uuid import uuid4

from gan_hemt_agent.audit import AuditLogger
from gan_hemt_agent.backends.base import ModelingBackend
from gan_hemt_agent.backends.meqlab import MeQLabMCPBackend
from gan_hemt_agent.config import MeqlabConfig
from gan_hemt_agent.models import SimulationRequest, SimulationResult
from gan_hemt_agent.mcp_client.project_state import write_json


class IncompleteSimulationBatch(RuntimeError):
    def __init__(self, receipt):
        self.receipt = receipt
        super().__init__("Simulation batch interrupted; numerical decisions must not consume it: "
                         + (str(receipt) if receipt else "see backend errors"))


@dataclass
class SimulationOutcome:
    result: SimulationResult | None
    error: Exception | None
    elapsed_seconds: float
    native_calls: int
    session: int
    started_epoch: float
    finished_epoch: float


def validate_session_configs(configs):
    if not configs:
        raise ValueError("At least one independently provisioned session is required")
    for config in configs:
        if config.native_parallel_processes is None:
            raise ValueError("Independent sessions require explicit native_parallel_processes")
        if config.broker_port or config.keepwarm_after_run or not config.external_ieps:
            raise ValueError("Sessions must own a dedicated external engine without a shared broker")
        if config.port_start != config.port_end:
            raise ValueError("Each session must declare one exact MeQLab port")
    for field in ("port_start", "external_ieps_port"):
        if len({getattr(config, field) for config in configs}) != len(configs):
            raise ValueError(f"Sessions must not share {field}")
    for field in ("prjdir", "server_model_dir"):
        if any(not getattr(config, field) for config in configs):
            raise ValueError(f"Sessions require an explicit {field}")
        paths = [PurePosixPath(getattr(config, field).replace("\\", "/")) for config in configs]
        for i, path in enumerate(paths):
            if any(path == other or path in other.parents or other in path.parents for other in paths[:i]):
                raise ValueError(f"Session {field} paths must be disjoint")


class MeQLabSessionPool(ModelingBackend):
    # 仍是原厂MeQLab后端，保留原流程按后端身份执行的控制器与QA检查。
    name = 'meqlab_mcp'
    is_official_mcp = True
    supports_baseline_reuse = True

    def __init__(self, configs: list[MeqlabConfig], *, audit=None, seed=20260921):
        validate_session_configs(configs)
        self.sessions = [MeQLabMCPBackend(config.model_copy(deep=True), seed=seed) for config in configs]
        self.config = configs[0]
        self.audit, self.seed = audit, seed
        self.parallel_session_count = len(configs)
        self._executor = ThreadPoolExecutor(max_workers=len(configs), thread_name_prefix='spice-session')
        self._closed = False

    @property
    def native_call_count(self):
        return sum(getattr(session, 'native_call_count', 0) for session in self.sessions)

    def _all(self, method, *args, **kwargs):
        futures = [self._executor.submit(copy_context().run, getattr(session, method), *args, **kwargs)
                   for session in self.sessions]
        results, errors = [], []
        for future in futures:
            try:
                results.append(future.result())
            except Exception as error:
                errors.append(error)
        if errors:
            raise ExceptionGroup(f'Independent sessions: {method}', errors)
        return results

    def _session_audit(self, directory, index):
        def forward(row):
            if self.audit:
                self.audit.log(row["event"], **{key: value for key, value in row.items()
                    if key not in {"event", "timestamp", "source_session"}}, source_session=index + 1)
        return AuditLogger(directory / "backend.jsonl", event_sink=forward)

    def prepare_run(self, run_dir):
        self._run_dir = Path(run_dir)
        for index, session in enumerate(self.sessions):
            directory = Path(run_dir) if index == 0 else Path(run_dir) / f"session-{index + 1}"
            directory.mkdir(parents=True, exist_ok=True)
            session._run_dir = directory
            session._response_root = Path(run_dir) / 'spice-responses'
            session.audit = self._session_audit(directory, index)

    def create_session(self, device_id, run_dir):
        def create(session, directory):
            return session.create_session(device_id, directory)

        futures = []
        for i, session in enumerate(self.sessions):
            # 主会话保存原路径的工程快照，辅助会话只承担独立仿真。
            directory = Path(run_dir) if i == 0 else Path(run_dir) / f'session-{i + 1}'
            directory.mkdir(parents=True, exist_ok=True)
            session.audit = self._session_audit(directory, i)
            futures.append(self._executor.submit(create, session, directory))
        errors, projects = [], []
        for future in futures:
            try:
                projects.append(future.result())
            except Exception as error:
                errors.append(error)
        if errors:
            try:
                self.close_session()
            except Exception as error:
                errors.append(error)
            raise ExceptionGroup('Independent session startup failed', errors)
        return projects[0]

    def health_check(self):
        results = self._all('health_check')
        return {'ok': all(result['ok'] for result in results), 'sessions': results}

    def supported_kinds(self):
        return self.sessions[0].supported_kinds()

    def catalog_datasets(self, device_id, device_dir=None):
        return self._all('catalog_datasets', device_id, device_dir)[0]

    def load_card(self, card, *, profile="static"):
        self._all('load_card', card, profile=profile)
        self._accepted_card = card.model_copy(deep=True)

    def simulate(self, request):
        self._accepted_card = request.card.model_copy(deep=True)
        return self.sessions[0].simulate(request)

    def simulate_many(self, requests: list[SimulationRequest]) -> list[SimulationOutcome]:
        interrupted = Event()

        def lane(index):
            session = self.sessions[index]
            rows = []
            # 每条lane独占一个会话，同一工程内绝不并发修改模型卡。
            for position in range(index, len(requests), self.parallel_session_count):
                if interrupted.is_set():
                    break
                started = time.time()
                clock = time.perf_counter()
                before = getattr(session, 'native_call_count', 0)
                result, error = None, None
                try:
                    result = session.simulate(requests[position])
                except Exception as failure:
                    error = failure
                    # 远端终态未知时不能再换卡；已发出的其他会话请求等它们返回后保存。
                    interrupted.set()
                rows.append((position, SimulationOutcome(result, error, time.perf_counter() - clock,
                    getattr(session, 'native_call_count', 0) - before, index + 1, started, time.time())))
            return rows

        futures = [self._executor.submit(copy_context().run, lane, index)
                   for index in range(min(len(requests), self.parallel_session_count))]
        rows = [row for future in futures for row in future.result()]
        rows.sort(key=lambda item: item[0])
        outcomes = [outcome for _, outcome in rows]
        if self.audit:
            for position, outcome in rows:
                self.audit.log('session_pool.simulation', position=position, session=outcome.session,
                    started_epoch=outcome.started_epoch, finished_epoch=outcome.finished_epoch,
                    elapsed_seconds=outcome.elapsed_seconds, kind=requests[position].kind.value,
                    parameters=requests[position].card.values(),
                    success=outcome.error is None and outcome.result.success,
                    error=repr(outcome.error) if outcome.error else None,
                    cache_hit=bool(outcome.result and outcome.result.cache_hit))
        if interrupted.is_set():
            attempted = {position for position, _ in rows}
            receipt = None
            if hasattr(self, '_run_dir'):
                receipt = self._run_dir / 'interrupted-batches' / f'{uuid4().hex}.json'
                write_json(receipt, {'status': 'execution_incomplete',
                    'not_submitted': [i for i in range(len(requests)) if i not in attempted],
                    'outcomes': [{'position': position, 'session': outcome.session,
                        'request': requests[position].model_dump(mode='json'),
                        'result': outcome.result.model_dump(mode='json') if outcome.result else None,
                        'error': str(outcome.error) if outcome.error else None,
                        'native_calls': outcome.native_calls,
                        'elapsed_seconds': outcome.elapsed_seconds} for position, outcome in rows]})
            # 原优化器只能收到完整批次；不能将通信异常变成候选拒绝或阶段QA。
            raise IncompleteSimulationBatch(receipt) from next(
                outcome.error for outcome in outcomes if outcome.error is not None)
        return outcomes

    def run_fit(self, request):
        from gan_hemt_agent.extraction.reference_fit import run_reference_fit

        for session in self.sessions:
            session._ensure_client().call('clear_views')
        config = self.sessions[0].config
        return run_reference_fit(self, request, seed=self.seed,
                                 global_maxiter=config.fit_global_maxiter, diff_step=config.fit_diff_step)

    def save_checkpoint(self, card, path):
        self._accepted_card = card.model_copy(deep=True)
        self.sessions[0].save_checkpoint(card, path)

    def export_card(self, card, path):
        self._accepted_card = card.model_copy(deep=True)
        self.sessions[0].export_card(card, path)

    def official_qa(self, report_path):
        self.sessions[0]._select_profile("static", self._accepted_card)
        self.sessions[0]._sync_params(self._accepted_card)
        return self.sessions[0].official_qa(report_path)

    def resume_requires_rebuild(self, path):
        from gan_hemt_agent.mcp_client.project_state import read_state
        read_state(path.resolve())
        # 辅助工程不是接受卡的独立权威来源，恢复时按同一检查点重建。
        return True

    def restore_project(self, path, *, run_dir=None):
        from gan_hemt_agent.mcp_client.project_state import read_state
        _, card = read_state(path.resolve())
        if run_dir is None:
            raise ValueError("Pool recovery requires the original run directory")
        metadata = json.loads((Path(run_dir) / "run_config.json").read_text(encoding="utf-8"))
        return self.rebuild_resume_project(path, Path(metadata["device_dir"]), card, run_dir=run_dir)

    def rebuild_resume_project(self, path, device_dir, card, *, run_dir):
        def rebuild(index):
            session = self.sessions[index]
            directory = Path(run_dir) if index == 0 else Path(run_dir) / f'session-{index + 1}'
            directory.mkdir(parents=True, exist_ok=True)
            session.audit = self._session_audit(directory, index)
            return session.rebuild_resume_project(path, device_dir, card, run_dir=directory)
        futures = [self._executor.submit(copy_context().run, rebuild, index)
                   for index in range(len(self.sessions))]
        results, errors = [], []
        for future in futures:
            try:
                results.append(future.result())
            except Exception as error:
                errors.append(error)
        if errors:
            raise ExceptionGroup("Session pool recovery failed", errors)
        self._accepted_card = card.model_copy(deep=True)
        return results[0]

    def close_session(self):
        if self._closed:
            return
        try:
            self._all('close_session')
        finally:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._closed = True
