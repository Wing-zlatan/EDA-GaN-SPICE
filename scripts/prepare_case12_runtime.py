"""Build owned native support from repository sources and an installed vendor PMMS.

Writes the native support dependencies to the configured external directory.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from gan_agent.runtime_config import load_runtime_config


def prepare_license_guard(output: Path, javac: str, jar: str) -> Path:
    """Build the existing own-JVM dialog acknowledger; license checks stay intact."""
    source = CODE_ROOT / 'scripts/experiments/case1_license_guard/LicenseDialogGuard.java'
    classes = output / 'classes'
    classes.mkdir(parents=True, exist_ok=False)
    subprocess.run([javac, '--release', '8', '-encoding', 'UTF-8', '-d', str(classes),
                    str(source)], check=True)
    manifest = output / 'MANIFEST.MF'
    manifest.write_text('Premain-Class: LicenseDialogGuard\n\n')
    target = output / 'license-guard.jar'
    subprocess.run([jar, 'cfm', str(target), str(manifest), '-C', str(classes), '.'], check=True)
    return target


def prepare(runtime_config: Path, pmms: Path) -> Path:
    config = load_runtime_config(runtime_config)
    output = config.native_support
    if output.exists():
        raise FileExistsError(f'Choose an unused native_support directory: {output}')
    if not pmms.is_file():
        raise FileNotFoundError(pmms)
    asm_files = []
    for pattern in ('asm-[0-9]*.jar', 'asm-tree-[0-9]*.jar'):
        found = sorted((config.meqlab_home / 'platform/core').glob(pattern))
        if len(found) != 1:
            raise ValueError(f'Expected one installed {pattern}, found {len(found)}')
        asm_files.append(found[0])
    javac, jar = shutil.which('javac'), shutil.which('jar')
    if not javac or not jar:
        raise FileNotFoundError('A JDK with javac and jar must be available on PATH')
    output.mkdir(parents=True)
    queue = output / 'native-queue'
    classes, libraries = queue / 'classes', queue / 'lib'
    classes.mkdir(parents=True)
    libraries.mkdir()
    local_libraries = [Path(shutil.copy2(path, libraries / path.name)) for path in asm_files]
    sources = sorted((CODE_ROOT / 'gan_agent/resources/native_queue').glob('*.java'))
    if {path.name for path in sources} != {'GanSpiceQueue.java', 'GanNativeStop.java', 'GanNativeControl.java'}:
        raise ValueError('The repository native queue/control source inventory is incomplete')
    subprocess.run([javac, '--release', '8', '-encoding', 'UTF-8', '-cp',
                    os.pathsep.join(map(str, local_libraries)), '-d', str(classes),
                    *map(str, sources)], check=True)
    subprocess.run([jar, 'cf', str(queue / 'gan-native-control.jar'), '-C', str(classes),
                    'gan/runtime/GanNativeControl.class'], check=True)
    manifest = queue / 'MANIFEST.MF'
    manifest.write_text('Manifest-Version: 1.0\nPremain-Class: GanSpiceQueue\nClass-Path: '
                        + ' '.join('lib/' + path.name for path in local_libraries) + '\n\n')
    subprocess.run([jar, 'cfm', str(queue / 'gan-spice-queue.jar'), str(manifest),
                    '-C', str(classes), '.'], check=True)
    guard = prepare_license_guard(output / 'license-guard', javac, jar)
    # The existing extractor preserves vendor bytecode and licensing behavior.
    subprocess.run([str(config.pmms_python), str(CODE_ROOT / 'nano31/scripts/prepare_owned_pmms_runtime.py'),
                    '--pmms', str(pmms), '--output', str(output / 'pmms')], check=True)
    receipt = {'native_support': str(output), 'meqlab_home': str(config.meqlab_home),
               'pmms_python': str(config.pmms_python), 'vendor_pmms': str(pmms),
               'java_sources': [str(path.relative_to(CODE_ROOT)) for path in sources],
               'license_guard': str(guard),
               'vendor_license_logic_unchanged': True}
    (output / 'preparation.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime-config', type=Path, required=True)
    parser.add_argument('--pmms', type=Path, required=True, help='Official vendor PMMS executable')
    args = parser.parse_args()
    print(prepare(args.runtime_config, args.pmms))


if __name__ == '__main__':
    main()
