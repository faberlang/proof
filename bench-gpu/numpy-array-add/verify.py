#!/usr/bin/env python3
"""Small correctness slice; intentionally makes no performance claim.

Builds the Faber package with this checkout's compiler, then compares the
complete output of the NumPy baseline, the MIR runner (small cases) and a
native generated Rust executable against the independent per-index oracle at
every case size. Corrupted results and invalid CLI invocations are rejected.
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
import shutil
import signal
import tomllib
from datetime import datetime, timezone
from pathlib import Path
import platform
import subprocess

import numpy as np
from baseline.solve import complete
from checker import check, inputs_sha256, oracle, parse_values
from git_identity import integration_identity

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / 'target/array-add'
RUNNER_LIMIT_CELLS = 65536


def run(args, timeout=120):
    process = subprocess.Popen(
        args, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        start_new_session=True,
        env={**os.environ, "XDG_CACHE_HOME": str(OUT/"cache"), "GIT_OPTIONAL_LOCKS": "0"})
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        process.communicate()
        raise
    if process.returncode:
        raise RuntimeError(stdout + stderr)
    return stdout


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-sizes", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    compiler = ROOT / 'target/debug/faber'
    package = HERE / 'faber'
    run([str(compiler), 'check', str(package)])
    native_package = OUT / 'native-package'
    (native_package/'src').mkdir(parents=True, exist_ok=True)
    shutil.copy2(package/'faber.toml', native_package/'faber.toml')
    shutil.copy2(package/'src/main.fab', native_package/'src/main.fab')
    run([str(compiler), 'build', str(native_package), '--target', 'rust'], timeout=300)
    generated_manifest = native_package/'target/faber/Cargo.toml'
    native_name = tomllib.loads(generated_manifest.read_text())['package']['name']
    native = native_package/'target/debug'/native_name
    manifest = tomllib.loads((HERE/'case.toml').read_text())
    sizes = [
        {'name': name, 'n': int(spec['parameters'].split()[0])}
        for name, spec in manifest['perf']['sizes'].items()
    ]
    dimensions = [size['n'] for size in sizes if size['name'] == 'smoke']
    dimensions += [1, 2, 3, 17, 31, 32]
    if args.all_sizes:
        dimensions.extend(size['n'] for size in sizes if size['name'] != 'smoke')
    cases = []
    for n in dimensions:
        expected = oracle(n)
        baseline = complete(n)
        check(baseline, expected)
        actual = baseline
        runner_checked = n <= RUNNER_LIMIT_CELLS
        if runner_checked:
            stdout = run([str(compiler), 'run', '--device', 'reference', str(package), '--', str(n)])
            check(parse_values(stdout, n), expected)
        native_stdout = run([str(native), str(n)], timeout=300)
        native_actual = parse_values(native_stdout, n)
        check(native_actual, expected)
        if not runner_checked:
            actual = native_actual
        for index in (0, len(expected)//2, len(expected)-1):
            wrong = actual.copy()
            wrong[index] = wrong[index] + 1.0
            try:
                check(wrong, expected)
            except ValueError:
                pass
            else:
                raise AssertionError('corruption accepted')
        cases.append(dict(n=n, elements_checked=len(expected),
                          input_sha256=inputs_sha256(n),
                          output_sha256=hashlib.sha256(
                              json.dumps(actual).encode()).hexdigest(),
                          runner_checked=runner_checked, corruption_rejected=True))
    for invalid_args in ([], ['0'], ['-1'], ['bad'], ['5', '-1'], ['5', '1', '2']):
        result = subprocess.run([str(native), *invalid_args], cwd=ROOT,
                                capture_output=True, timeout=30)
        if result.returncode == 0:
            raise AssertionError(f'invalid arguments accepted: {invalid_args}')
    configuration = io.StringIO()
    with contextlib.redirect_stdout(configuration):
        np.show_config()
    identity = integration_identity(ROOT)
    receipt = dict(numpy_configuration=configuration.getvalue(),
                   runtime_cargo_lock_sha256=digest(native_package/'target/faber/Cargo.lock'),
                   runtime_selection='compiler-embedded runtime, target-local cache',
                   generated_manifest_sha256=digest(generated_manifest),
                   cpu=platform.processor(), machine=platform.machine(),
                   created=datetime.now(timezone.utc).isoformat(), invalid_inputs_rejected=6,
                   source_files={str(p.relative_to(HERE)): digest(p) for p in
                                 (package/'src/main.fab', package/'faber.toml', HERE/'checker.py',
                                  HERE/'baseline/solve.py', HERE/'baseline/worker.py',
                                  HERE/'baseline/requirements.lock', HERE/'verify.py',
                                  HERE/'git_identity.py', HERE/'case.toml')},
                   kind='correctness-only', dtype='float32', exactness='integer-valued float32 sums; exact equality, no tolerance',
                   dirty=bool(run(['git', 'status', '--porcelain'])), source=identity['source_commit'],
                   integration_ref=identity['integration_ref'],
                   integration_commit=identity['integration_commit'],
                   integration_ref_available=identity['integration_ref_available'],
                   integration_commit_source=identity['integration_commit_source'],
                   compiler_sha256=digest(compiler), native_sha256=digest(native),
                   generated_rust_sha256=digest(native_package/'target/faber/src/main.rs'),
                   faber_sha256=digest(package/'src/main.fab'),
                   python=platform.python_version(), numpy=np.__version__,
                   platform=platform.platform(),
                   backend=('MIR runner + ' if any(c['runner_checked'] for c in cases) else '')
                           + 'generated Rust debug CPU; NumPy vectorised CPU',
                   cases=cases)
    receipt_path = OUT/'verification.json'
    receipt_path.write_text(json.dumps(receipt, indent=2)+'\n')
    print(f'PASS: {len(cases)} complete-output cases; corruption rejected; {receipt_path}')


if __name__ == '__main__':
    main()
