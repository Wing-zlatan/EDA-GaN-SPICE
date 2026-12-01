"""Owned Nano lifecycle and per-task files from explicit runtime configuration."""
from __future__ import annotations

import json
from pathlib import Path
import shlex
import socket
import subprocess
import sys
from typing import Any

from gan_agent.runtime_config import RuntimeConfig


_CODE = Path(__file__).resolve().parents[1]
_ENGINE_HELPER = _CODE / 'scripts/dc_agent/nano31_powereda/remote_engine.py'


def prepare_native_runtime(runtime: Path, config: RuntimeConfig, gui_port: int,
                           engine_port: int) -> dict:
    """Create only this task's launcher, preferences and backend settings."""
    support = config.native_support
    queue = support / 'native-queue/gan-spice-queue.jar'
    control = support / 'native-queue/gan-native-control.jar'
    entry = support / 'pmms/owned_server.py'
    for path in (queue, control, entry, config.pmms_python, config.meqlab_home / 'bin/MS-MeQLab'):
        if not path.is_file():
            raise FileNotFoundError(f'Missing configured native dependency: {path}')
    runtime.mkdir(parents=True, exist_ok=False)
    (runtime / 'project').mkdir()
    instance = runtime / 'instances' / str(gui_port)
    preferences = instance / 'userdir/config/Preferences'
    system = preferences / 'com/platformda'
    system.mkdir(parents=True)
    (preferences / 'laf.properties').write_text('laf=com.formdev.flatlaf.FlatLightLaf\n')
    (system / 'simulate.properties').write_text(
        '\n'.join([*(name + '=2' for name in (
            'ALPN', 'ARPN', 'HLPN', 'HRPN', 'NELPN', 'NERPN', 'parallelNumber',
            'PLPN', 'PRPN', 'SLPN', 'SRPN')), 'enalbedParallel=true', 'peienalbedParallel=true']) + '\n')
    launcher = runtime / 'launch-meqlab'
    env_lines = [
        'export MEQLAB_HOME=' + shlex.quote(str(config.meqlab_home)),
        'export MEQLAB_RUN_DIRECTORY=' + shlex.quote(str(runtime)),
    ]
    if config.display:
        env_lines.append('export DISPLAY=' + shlex.quote(config.display))
    if config.xauthority is not None:
        env_lines.append('export XAUTHORITY=' + shlex.quote(str(config.xauthority)))
    options = []
    if config.license_guard is not None:
        if not config.license_guard.is_file():
            raise FileNotFoundError(config.license_guard)
        # 通过对话框监视器读取许可证状态。
        options.append('-J-javaagent:' + str(config.license_guard) + '='
                       + str(runtime.parent / 'license-dialog-events.jsonl'))
    options.append('-J-javaagent:' + str(queue) + '=' + str(control))
    launcher.write_text('\n'.join([
        '#!/bin/bash', 'set -eu', *env_lines,
        ': "${PRIMARIUS_LICENSE_FILE:?Set PRIMARIUS_LICENSE_FILE in the deployment environment}"',
        'port=', 'previous=', 'for argument in "$@"; do',
        '  if [ "$previous" = --grpc-port-timeout ]; then port=$argument; fi',
        '  previous=$argument', 'done',
        f'if [ "$port" != "{gui_port}" ]; then exit 2; fi',
        'instance="$MEQLAB_RUN_DIRECTORY/instances/$port"',
        'mkdir -p "$instance/home"', 'cd "$instance"',
        'exec "$MEQLAB_HOME/bin/MS-MeQLab" ' + ' '.join(map(shlex.quote, options))
        + ' --jdkhome "$MEQLAB_HOME/jre17" --userdir "$instance/userdir"'
        + ' "-J-Duser.home=$instance/home" "$@" >>"$instance/meqlab-console.log" 2>&1', '',
    ]))
    launcher.chmod(0o700)
    # Preserve the working adapter's numerical/session settings without an old
    # experiment's backend.json or private installation paths.
    return {
        'pmms_path': str(config.pmms_python), 'pmms_entry_script': str(entry),
        'meqlab_launcher': str(launcher), 'external_ieps': True,
        'external_ieps_port': engine_port, 'feature': 'prim|rf_main|ppei|dp',
        'port_start': gui_port, 'port_end': gui_port, 'prjdir': str(runtime / 'project'),
        'model_source': str(_CODE / 'nano31/models/asmhemt_101_0/asmhemt.va'),
        'model_implementation': 'nano_builtin', 'isolate_uploads': True,
        'server_model_dir': str(instance / 'model'), 'current_scale': 1.,
        'initialize_timeout_s': 90., 'call_timeout_s': 120., 'download_timeout_s': 120.,
        'unavailable_window_s': 220., 'unavailable_poll_s': 3.,
        'busy_max_retries': 30, 'download_busy_max_retries': 6,
        'job_poll_interval_s': 2., 'job_timeout_s': 1800.,
        'pulse_timeout_recoveries': 5, 'pulse_source_timeout_s': 180.,
        'pulse_solver_profile': 'stable_gate_v2', 'pulse_stall_window_s': 15.,
        'response_cache_max_mib': 128, 'fit_global_maxiter': 0, 'fit_diff_step': 1e-4,
        'native_batch_exports': False, 'cv_batch_exports': False,
        'native_pulse_batch_exports': False, 'native_export_batch_size': 32,
        'native_batch_fused_refresh': False, 'standard_batch_exports': False,
        'native_parallel_processes': 4, 'session_count': 1, 'session_manifest': None,
        'response_cache': None, 'broker_port': 0, 'keepwarm_after_run': False,
    }


class LocalLinuxRuntime:
    def __init__(self, config: Any, installation: Path, work: Path):
        if config.port_start != config.port_end:
            raise ValueError('Local Linux mode needs one explicit, isolated MeQLab port')
        self.config, self.installation, self.work = config, installation.resolve(), work.resolve()
        self.helper = _ENGINE_HELPER

    def command(self, action: str) -> dict:
        result = subprocess.run([sys.executable, str(self.helper), action, '--root', str(self.work),
            '--phase', 'run', '--engine-port', str(self.config.external_ieps_port),
            '--meqlab-port', str(self.config.port_start)], check=True, capture_output=True,
            text=True, encoding='utf-8', timeout=90)
        receipt = json.loads(result.stdout)
        (self.work / (action + '.json')).write_text(json.dumps(receipt, indent=2), encoding='utf-8')
        return receipt

    def __enter__(self) -> 'LocalLinuxRuntime':
        self.helper.resolve(strict=True)
        ports = [self.config.port_start, *range(self.config.external_ieps_port, self.config.external_ieps_port + 100)]
        if len(set(ports)) != len(ports):
            raise ValueError('MeQLab and owned engine port ranges overlap')
        for port in ports:
            with socket.socket() as probe:
                # Match the unchanged engine launcher's exclusive bind; a
                # TIME_WAIT socket must not be mistaken for a reusable port.
                probe.bind(('0.0.0.0', port))
        self.work.mkdir(parents=True, exist_ok=False)
        (self.work / 'MS-MeQLab').symlink_to(self.installation, target_is_directory=True)
        phase = self.work / 'run'
        phase.mkdir()
        (phase / 'launch-meqlab').symlink_to(self.config.meqlab_launcher.resolve(strict=True))
        try:
            self.command('start')
        except BaseException as error:
            try:
                self.command('stop')
            except BaseException as cleanup:
                raise BaseExceptionGroup('Owned runtime startup and release failed', [error, cleanup]) from error
            raise
        return self

    def __exit__(self, kind: Any, error: Any, traceback: Any) -> None:
        try:
            self.command('stop')
        except Exception as cleanup:
            if error is not None:
                raise BaseExceptionGroup('Native execution and owned runtime release failed', [error, cleanup]) from error
            raise
