from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys


CODE_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ENV = 'GAN_RUNTIME_CONFIG'


@dataclass(frozen=True)
class RuntimeConfig:
    ngspice_executable: Path
    osdi_model: Path
    meqlab_home: Path
    native_support: Path
    pmms_python: Path
    display: str = ''
    xauthority: Path | None = None
    license_guard: Path | None = None

    def as_json(self) -> dict:
        return {name: str(value) if isinstance(value, Path) else value
                for name, value in asdict(self).items()}


PATH_FIELDS = {'ngspice_executable', 'osdi_model', 'meqlab_home', 'native_support',
               'pmms_python', 'xauthority', 'license_guard'}


def configured_path() -> Path | None:
    value = os.environ.get(CONFIG_ENV)
    default = CODE_ROOT / 'config/runtime.local.json'
    return Path(value).expanduser().absolute() if value else default if default.is_file() else None


def load_runtime_config(path: Path | None = None) -> RuntimeConfig:
    path = Path(path).expanduser().absolute() if path is not None else configured_path()
    if path is None:
        raise RuntimeError('Set GAN_RUNTIME_CONFIG or pass --runtime-config; see config/runtime.example.json')
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError('Runtime configuration must be a JSON object')
    unknown = data.keys() - {field.name for field in fields(RuntimeConfig)}
    if unknown:
        raise ValueError(f'Unknown runtime configuration fields: {sorted(unknown)}')
    required = {'ngspice_executable', 'osdi_model', 'meqlab_home', 'native_support'}
    if required - data.keys():
        raise ValueError(f'Missing runtime configuration fields: {sorted(required - data.keys())}')
    data.setdefault('pmms_python', sys.executable)
    for name in PATH_FIELDS & data.keys():
        value = data[name]
        if value is None and name in {'xauthority', 'license_guard'}:
            continue
        if not isinstance(value, str) or not value:
            raise ValueError(f'{name} must be a nonempty path')
        candidate = Path(value).expanduser()
        # 不解析可执行文件符号链接；venv 的入口路径决定其环境。
        data[name] = Path(os.path.abspath(candidate if candidate.is_absolute() else path.parent / candidate))
    if not isinstance(data.get('display', ''), str):
        raise ValueError('display must be a string')
    return RuntimeConfig(**data)


def snapshot_runtime(root: Path, source: Path | None = None) -> Path | None:
    source = source if source is not None else configured_path()
    if source is None:
        return None
    config = load_runtime_config(source)
    target = root / 'runtime-config.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(config.as_json(), ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    target.chmod(0o600)
    return target


@lru_cache(maxsize=32)
def _digest(path: str, size: int, mtime_ns: int) -> str:
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def file_digest(path: Path) -> str:
    stat = path.stat()
    return _digest(str(path.resolve()), stat.st_size, stat.st_mtime_ns)


def implementation_identity(config: RuntimeConfig) -> dict[str, str]:
    return {'osdi_sha256': file_digest(config.osdi_model),
            'ngspice_sha256': file_digest(config.ngspice_executable)}


def verify_saved_implementation(provenance: dict, provenance_path: Path, config: RuntimeConfig) -> None:
    identity = implementation_identity(config)
    recorded = provenance.get('implementation_identity')
    if recorded is None:
        # 旧证据只记路径时，需仍能读取当时文件且其修改时间未晚于证据；再以内容比较迁移后的文件。
        if not {'osdi_source', 'ngspice'} <= provenance.keys():
            raise ValueError('Saved response does not identify its OSDI and ngspice implementation')
        originals = {'osdi_sha256': Path(provenance['osdi_source']),
                     'ngspice_sha256': Path(provenance['ngspice'])}
        for path in originals.values():
            if not path.is_file() or path.stat().st_mtime_ns > provenance_path.stat().st_mtime_ns:
                raise ValueError('Saved response implementation identity cannot be established')
        recorded = {name: file_digest(path) for name, path in originals.items()}
    if recorded != identity:
        raise ValueError('Saved responses use a different OSDI or ngspice implementation')
