#!/usr/bin/env python3
"""Small correctness slice; intentionally makes no performance claim."""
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

import llvmlite
import numba
import numpy as np
from baseline.solve import solve, complete
from checker import check, initial, oracle
from git_identity import integration_identity

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / 'target/heat2d'
VARIANTS = {
    'scalar': {'package': 'faber', 'stage': 'native-package',
               'receipt': 'verification.json', 'mir_runner': True,
               'mir_coverage': 'small cases with at most 1000 cells'},
    'lanes': {'package': 'faber-lanes', 'stage': 'lanes-package',
              'receipt': 'verification-lanes.json', 'mir_runner': False,
              'mir_coverage': 'not tested'},
    'flat': {'package': 'faber-flat', 'stage': 'flat-package',
             'receipt': 'verification-flat.json', 'mir_runner': False,
             'mir_coverage': 'not tested'},
    'windows': {'package': 'faber-windows', 'stage': 'windows-package',
                'receipt': 'verification-windows.json', 'mir_runner': False,
                'mir_coverage': 'not tested'},
    'vector': {'package': 'faber-vector', 'stage': 'vector-package',
               'receipt': 'verification-vector.json', 'mir_runner': False,
               'mir_coverage': 'not tested'},
    'bulk': {'package': 'faber-bulk', 'stage': 'bulk-package',
             'receipt': 'verification-bulk.json', 'mir_runner': False,
             'mir_coverage': 'not tested'},
}


def run(args, timeout=60):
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
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-sizes", action="store_true")
    parser.add_argument("--variant", choices=tuple(VARIANTS), default="scalar")
    args = parser.parse_args()
    variant = VARIANTS[args.variant]
    OUT.mkdir(parents=True, exist_ok=True)
    compiler = ROOT / 'target/debug/faber'
    package = HERE / variant['package']
    run([str(compiler), 'check', str(package)])
    native_package = OUT / variant['stage']
    (native_package/'src').mkdir(parents=True, exist_ok=True)
    shutil.copy2(package/'faber.toml', native_package/'faber.toml')
    shutil.copy2(package/'src/main.fab', native_package/'src/main.fab')
    run([str(compiler), 'build', str(native_package), '--target', 'rust'], timeout=150)
    generated_manifest = native_package/'target/faber/Cargo.toml'
    native_name = tomllib.loads(generated_manifest.read_text())['package']['name']
    native = native_package/'target/debug'/native_name
    case_manifest = tomllib.loads((HERE/'case.toml').read_text())
    perf_sizes = {
        name: tuple(int(x) for x in spec['parameters'].split())
        for name, spec in case_manifest['perf']['sizes'].items()
    }
    smoke_rows, smoke_cols, smoke_steps = perf_sizes['smoke']
    cases = []
    dimensions = [(smoke_rows, smoke_cols, smoke_steps),
                  (smoke_rows, smoke_cols, 0), (3, 5, 1), (5, 3, 4),
                  (4, 6, 2), (6, 10, 3)]
    if args.all_sizes:
        dimensions.extend((r, c, st) for name, (r, c, st) in perf_sizes.items()
                          if name != 'smoke')
    for rows, cols, steps in dimensions:
        field = initial(rows, cols)
        expected = oracle(field, steps)
        array = np.asarray(field, dtype=np.int32)
        result, sums = solve(array, steps)
        baseline = sums.tolist() + result.ravel().tolist()
        check(baseline, expected)
        check(complete(rows, cols, steps).tolist(), expected)
        runner_checked = rows*cols <= 1000 and variant['mir_runner']
        actual = baseline
        if runner_checked:
            stdout = run([str(compiler), 'run', '--target', 'runner', str(package), '--', str(rows), str(cols), str(steps)])
            actual = [int(line) for line in stdout.splitlines()]
            check(actual, expected)
        native_actual = [int(line) for line in run([str(native), str(rows), str(cols), str(steps)]).splitlines()]
        check(native_actual, expected)
        if not runner_checked:
            actual = native_actual
        for index in (0, len(expected)-1):
            wrong = actual.copy()
            wrong[index] += 1
            try:
                check(wrong, expected)
            except ValueError:
                pass
            else:
                raise AssertionError('corruption accepted')
        cases.append(dict(rows=rows, cols=cols, steps=steps,
                          input_sha256=hashlib.sha256(array.tobytes()).hexdigest(),
                          output_sha256=hashlib.sha256(json.dumps(actual).encode()).hexdigest(),
                          output=actual if rows*cols <= 1000 else None,
                          complete_elements_checked=len(expected), runner_checked=runner_checked,
                          corruption_rejected=True))
    for invalid_args in ([], ['2', '5', '1'], ['5', '2', '1'], ['5', '5', '-1'], ['5', '5', 'bad']):
        result = subprocess.run([str(native), *invalid_args], cwd=ROOT, capture_output=True, timeout=10)
        if result.returncode == 0:
            raise AssertionError(f'invalid arguments accepted: {invalid_args}')
    configuration = io.StringIO()
    with contextlib.redirect_stdout(configuration):
        np.show_config()
    identity = integration_identity(ROOT)
    receipt = dict(numpy_configuration=configuration.getvalue(),
                   runtime_cargo_lock_sha256=digest(native_package/'target/faber/Cargo.lock'),
                   runtime_selection='compiler-embedded runtime, target-local cache',
                   generated_manifest_sha256=digest(native_package/'target/faber/Cargo.toml'),
                   cpu=platform.processor(), machine=platform.machine(),
                   numba_cpu_name=os.environ.get('NUMBA_CPU_NAME', 'host default'),
                   created=datetime.now(timezone.utc).isoformat(), invalid_inputs_rejected=5,
                   source_files={str(p.relative_to(HERE)): digest(p) for p in
                                 (package/'src/main.fab', package/'faber.toml', HERE/'checker.py',
                                  HERE/'baseline/solve.py', HERE/'baseline/requirements.lock', HERE/'verify.py',
                                  HERE/'git_identity.py', HERE/'case.toml')},
                   variant=args.variant, mir_coverage=variant['mir_coverage'], kind='correctness-only',
                   dirty=bool(run(['git', 'status', '--porcelain'])), source=identity['source_commit'],
                   integration_ref=identity['integration_ref'],
                   integration_commit=identity['integration_commit'],
                   integration_ref_available=identity['integration_ref_available'],
                   integration_commit_source=identity['integration_commit_source'],
                   compiler_sha256=digest(compiler), native_sha256=digest(native),
                   generated_rust_sha256=digest(native_package/'target/faber/src/main.rs'), faber_sha256=digest(package/'src/main.fab'),
                   python=platform.python_version(), numpy=np.__version__, numba=numba.__version__,
                   llvmlite=llvmlite.__version__, platform=platform.platform(),
                   backend=('MIR runner + ' if variant['mir_runner'] else '') + 'generated Rust debug CPU; Numba serial CPU', fastmath=False,
                   numba_threads=numba.get_num_threads(), kernel_parallel=False,
                   compiled_signatures=[str(s) for s in solve.signatures],
                   complete_signatures=[str(s) for s in complete.signatures], cases=cases)
    receipt_path = OUT/variant['receipt']
    receipt_path.write_text(json.dumps(receipt, indent=2)+'\n')
    print(f'PASS: {len(cases)} complete-output cases; corruption rejected; {receipt_path}')


if __name__ == '__main__':
    main()
