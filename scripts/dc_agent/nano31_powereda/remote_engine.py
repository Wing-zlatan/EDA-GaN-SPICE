import argparse
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time


def write(path, value):
    temporary = path.with_suffix('.pending')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


def serve(root, phase, *, engine_port=None, engine_dir="engine"):
    base = root / 'MS-MeQLab'
    work = root / phase / engine_dir
    work.mkdir(exist_ok=False)
    port = engine_port if engine_port is not None else (29300 if phase == 'author' else 29800)
    with socket.socket() as check:
        check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        check.bind(('127.0.0.1', port))
    nano = base / 'pei/pei/Release_64/GNU-Linux-x86'
    executable = work / 'asmhemt-nano-service'
    shutil.copy2(base / 'MS-MeQLab/tools/IEPS', executable)
    environment = os.environ.copy()
    for name in list(environment):
        if 'API_KEY' in name or name.startswith('_PYI_'):
            environment.pop(name)
    # 许可沿用现有服务器配置，不输出、不写入身份回执。
    if not environment.get('PRIMARIUS_LICENSE_FILE'):
        raise ValueError('Set PRIMARIUS_LICENSE_FILE in the deployment environment')
    environment['PROSIM_root'] = str(nano)
    environment['LD_LIBRARY_PATH'] = ':'.join(map(str, (nano, nano / 'gcc/lib64', nano / 'gcc/lib')))
    environment['PATH'] = str(nano) + ':' + environment['PATH']
    process = subprocess.Popen([str(executable), '-port', str(port), '-verbose'],
        cwd=work, env=environment, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, start_new_session=True)
    started = time.time()
    owner = {'state': 'starting', 'controller_pid': os.getpid(), 'pid': process.pid,
             'port': port, 'phase': phase, 'started_epoch': started}
    write(work / 'owner.json', owner)

    def drain():
        with (work / 'lifecycle.jsonl').open('w', encoding='utf-8') as stream:
            for line in iter(process.stdout.readline, b''):
                labels = sorted(set(re.findall(r'\b(?:error|exit|shutdown|beat|disconnect|closed|timeout)\b',
                    line.decode('utf-8', errors='ignore').lower())))
                if labels:
                    stream.write(json.dumps({'epoch': time.time(), 'labels': labels}) + '\n')
                    stream.flush()

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    try:
        deadline = time.monotonic() + 30
        while process.poll() is None:
            try:
                with socket.create_connection(('127.0.0.1', port), timeout=.5):
                    break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError('Owned IEPS management port did not open')
                time.sleep(.2)
        if process.poll() is not None:
            raise RuntimeError('Owned IEPS exited during startup')
        owner['state'] = 'running'
        write(work / 'owner.json', owner)
        with (work / 'heartbeat.jsonl').open('w', encoding='utf-8') as heartbeat:
            next_beat = 0.0
            # 意外丢失本地宿主时也只释放本次进程组，避免永久占用实例。
            while process.poll() is None and not stop.is_set() and time.time() - started < 90000:
                if (work / 'stop.json').exists():
                    break
                if time.monotonic() >= next_beat:
                    success = False
                    try:
                        with socket.create_connection(('127.0.0.1', port), timeout=5) as connection:
                            connection.sendall(b'{"ID":0,"Category":"Action","Members":[{"Type":"Beat"}]}\n')
                            with connection.makefile('rb') as response:
                                success = isinstance(json.loads(response.readline(65536)), dict)
                    except (OSError, ValueError):
                        pass
                    heartbeat.write(json.dumps({'epoch': time.time(), 'success': success}) + '\n')
                    heartbeat.flush()
                    next_beat = time.monotonic() + (30 if success else 3)
                stop.wait(1)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)
        reader.join(timeout=2)
        owner.update(state='stopped', finished_epoch=time.time(), returncode=process.poll())
        write(work / 'owner.json', owner)


def control(root, phase, action, *, meqlab_port=None, engine_port=None, engine_dir="engine"):
    work = root / phase / engine_dir
    owner_path = work / 'owner.json'
    if action == 'start':
        if work.exists():
            raise FileExistsError('Owned engine has already been started; no automatic restart')
        with (root / phase / 'engine-controller.log').open('wb') as stream:
            command = [sys.executable, str(Path(__file__).resolve()), 'serve', '--root', str(root), '--phase', phase]
            command += ['--engine-dir', engine_dir]
            if engine_port is not None:
                command += ['--engine-port', str(engine_port)]
            subprocess.Popen(command,
                cwd=root / phase, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                start_new_session=True)
        deadline = time.monotonic() + 40
        while time.monotonic() < deadline:
            if owner_path.exists():
                owner = json.loads(owner_path.read_text(encoding='utf-8'))
                if owner['state'] == 'running':
                    print(json.dumps(owner))
                    return
                if owner['state'] == 'stopped':
                    raise RuntimeError('Owned external engine failed during startup')
            time.sleep(.5)
        raise TimeoutError('Owned engine controller did not become ready')
    if action == 'stop' and owner_path.exists():
        write(work / 'stop.json', {'requested_epoch': time.time()})
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            if json.loads(owner_path.read_text(encoding='utf-8'))['state'] == 'stopped':
                break
            time.sleep(.5)
        else:
            raise TimeoutError('Owned external engine did not stop')
    phase_path = str((root / phase).resolve()) + '/'
    terminated = []
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            arguments = (proc / 'cmdline').read_bytes().split(b'\0')
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        # 仅释放本阶段独立userdir或独立引擎路径下的进程。
        phase_owned = any(phase_path in arg.decode(errors='replace') for arg in arguments)
        is_gui = b'--userdir' in arguments
        if phase_owned and (action == 'stop' or is_gui):
            try:
                os.kill(int(proc.name), signal.SIGTERM)
                terminated.append(int(proc.name))
            except ProcessLookupError:
                pass
    port = meqlab_port if meqlab_port is not None else (2865 if phase == 'author' else 2866)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        try:
            with socket.socket() as check:
                check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                check.bind(('0.0.0.0', port))
            break
        except OSError:
            time.sleep(.5)
    else:
        raise TimeoutError('Owned MeQLab did not release its port')
    print(json.dumps({'state': 'released', 'phase': phase, 'port': port, 'terminated_owned_pids': terminated}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['serve', 'start', 'stop', 'release-gui'])
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--phase', required=True, choices=['author', 'run', '.'])
    parser.add_argument('--meqlab-port', type=int)
    parser.add_argument('--engine-port', type=int)
    parser.add_argument('--engine-dir', default='engine')
    args = parser.parse_args()
    if args.phase == '.' and args.action != 'release-gui':
        parser.error('phase=. is reserved for releasing one explicit GUI runtime')
    if not re.fullmatch(r'engine(?:-[a-zA-Z0-9-]+)?', args.engine_dir):
        parser.error('engine-dir must be an owned engine directory name')
    if any(port is not None and not 1024 <= port <= 65000 for port in (args.meqlab_port, args.engine_port)):
        parser.error('Explicit ports must be unprivileged and leave room for engine workers')
    if args.action == 'serve':
        serve(args.root.resolve(), args.phase, engine_port=args.engine_port, engine_dir=args.engine_dir)
    else:
        control(args.root.resolve(), args.phase, args.action,
                meqlab_port=args.meqlab_port, engine_port=args.engine_port, engine_dir=args.engine_dir)
