#!/usr/bin/env python3
"""Build this checkout's compiler and the scenario's native release executable."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

import metadata

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUT = ROOT / 'target/scipy-fft'


def bounded(command, name):
    start = time.monotonic()
    with (OUT / (name + '.log')).open('w') as log:
        process = subprocess.Popen(list(map(str, command)), cwd=ROOT, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=240)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise RuntimeError(f'{name} exceeded 240s; see {log.name}')
    if code:
        raise RuntimeError(f'{name} failed ({code}); see {log.name}')
    return {'command': list(map(str, command)), 'seconds': time.monotonic()-start,
            'exit': code, 'log': str(OUT / (name + '.log'))}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    steps = [bounded(['cargo', 'build', '--locked', '-p', 'faber'], 'prepare-compiler')]
    package = OUT / 'package'
    shutil.copytree(HERE / 'faber', package, dirs_exist_ok=True)
    steps.append(bounded([ROOT / 'target/debug/faber', 'build', '--target', 'rust',
                          '--release', package], 'prepare-native'))
    paths = {'compiler': ROOT / 'target/debug/faber',
             'native': package / 'target/release/perf-scipy-fft',
             'generated_rust': package / 'target/faber/src/main.rs',
             'faber_source': HERE / 'faber/src/main.fab'}
    identity = metadata.integration_identity('origin/main', ROOT)
    receipt = {'source': identity['source_commit'],
               'upstream': identity['integration_commit'],
               'integration_ref': identity['integration_ref'],
               'integration_ref_available': identity['integration_ref_available'],
               'integration_commit_source': identity['integration_commit_source'],
               'backend': 'native Rust release', 'steps': steps,
               'toolchain': {tool: subprocess.check_output(command, cwd=ROOT, text=True, timeout=5).strip()
                             for tool, command in [('rustc', ['rustc', '-vV']), ('cargo', ['cargo', '-V'])]},
               'build_environment': {key: os.environ.get(key) for key in
                                     ('RUSTFLAGS', 'CARGO_PROFILE_RELEASE_LTO', 'CARGO_PROFILE_RELEASE_CODEGEN_UNITS')},
               'cargo_lock_sha256': digest(ROOT / 'Cargo.lock'),
               'sha256': {name: digest(path) for name, path in paths.items()}}
    (OUT / 'build-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
