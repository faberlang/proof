#!/usr/bin/env python3
"""Small correctness slice; intentionally makes no performance claim.

Builds the Faber packages with this checkout's compiler and compares the
complete output of the Numba baseline, the MIR runner / reference device and
a native generated Rust executable against the independent coordinate-dict
oracle at every case size. Corrupted results and invalid CLI invocations are
rejected. The kernel variant is checked on the reference device (its oracle
route); the host variant additionally builds native Rust debug.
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

import llvmlite
import numba
import numpy as np
from baseline.solve import complete
from checker import check, initial, inputs_sha256, oracle, parse_output
from git_identity import integration_identity

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / 'target/diffusion1d'
RUNNER_LIMIT_CELLS = 4097
VARIANTS = {
    'host': {'package': 'faber', 'stage': 'native-package', 'native': True,
             'route': 'host lanes + shift views + tensor sum'},
    'flat': {'package': 'faber-flat', 'stage': 'flat-package', 'native': True,
             'route': 'flat list ping-pong, fused update/sum'},
    'kernel': {'package': 'faber-kernel', 'stage': 'kernel-package', 'native': False,
               'route': '@kernel lanes + shift views + reduce via sum (device routes)'},
}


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
    parser.add_argument("--variant", choices=tuple(VARIANTS), default="host")
    args = parser.parse_args()
    variant = VARIANTS[args.variant]
    OUT.mkdir(parents=True, exist_ok=True)
    compiler = ROOT / 'target/debug/faber'
    package = HERE / variant['package']
    run([str(compiler), 'check', str(package)])
    native = None
    native_package = None
    if variant['native']:
        native_package = OUT / variant['stage']
        (native_package/'src').mkdir(parents=True, exist_ok=True)
        shutil.copy2(package/'faber.toml', native_package/'faber.toml')
        shutil.copy2(package/'src/main.fab', native_package/'src/main.fab')
        run([str(compiler), 'build', str(native_package), '--target', 'rust'], timeout=300)
        generated_manifest = native_package/'target/faber/Cargo.toml'
        native_name = tomllib.loads(generated_manifest.read_text())['package']['name']
        native = native_package/'target/debug'/native_name
    manifest = tomllib.loads((HERE/'case.toml').read_text())
    sizes = [
        {'name': name, 'cells': int(spec['parameters'].split()[0]), 'steps': int(spec['parameters'].split()[1])}
        for name, spec in manifest['perf']['sizes'].items()
    ]
    smoke = next(size for size in sizes if size['name'] == 'smoke')
    dimensions = [(smoke['cells'], smoke['steps']),
                  (smoke['cells'], 0), (3, 5, ), (5, 1), (9, 4), (33, 7)]
    if args.all_sizes:
        dimensions.extend((size['cells'], size['steps']) for size in sizes
                          if size['name'] != 'smoke')
    cases = []
    for cells, steps in dimensions:
        field = initial(cells)
        expected = oracle(field, steps)
        baseline = complete(cells, steps).tolist()
        check(baseline, expected)
        actual = baseline
        runner_checked = cells <= RUNNER_LIMIT_CELLS
        if runner_checked:
            stdout = run([str(compiler), 'run', '--device', 'reference',
                          str(package), '--', str(cells), str(steps)])
            check(parse_output(stdout, cells, steps), expected)
        if native is not None:
            native_actual = [int(line) for line in
                             run([str(native), str(cells), str(steps)],
                                 timeout=300).splitlines()]
            check(native_actual, expected)
            if not runner_checked:
                actual = native_actual
        for index in (0, steps // 2, steps + cells // 2, len(expected) - 1):
            wrong = actual.copy()
            wrong[index] += 1
            try:
                check(wrong, expected)
            except ValueError:
                pass
            else:
                raise AssertionError('corruption accepted')
        cases.append(dict(cells=cells, steps=steps,
                          input_sha256=inputs_sha256(cells),
                          output_sha256=hashlib.sha256(json.dumps(actual).encode()).hexdigest(),
                          elements_checked=len(expected), runner_checked=runner_checked,
                          corruption_rejected=True))
    for invalid_args in ([], ['2', '1'], ['5', '-1'], ['5', 'bad'], ['5', '1', '2', '3']):
        command = [str(native)] if native is not None else \
            [str(compiler), 'run', '--device', 'reference', str(package), '--']
        result = subprocess.run([*command, *invalid_args], cwd=ROOT,
                                capture_output=True, timeout=60)
        if result.returncode == 0:
            raise AssertionError(f'invalid arguments accepted: {invalid_args}')
    configuration = io.StringIO()
    with contextlib.redirect_stdout(configuration):
        np.show_config()
    identity = integration_identity(ROOT)
    receipt = dict(numpy_configuration=configuration.getvalue(),
                   runtime_selection='compiler-embedded runtime, target-local cache',
                   cpu=platform.processor(), machine=platform.machine(),
                   created=datetime.now(timezone.utc).isoformat(),
                   invalid_inputs_rejected=5,
                   source_files={str(p.relative_to(HERE)): digest(p) for p in
                                 (package/'src/main.fab', package/'faber.toml', HERE/'checker.py',
                                  HERE/'baseline/solve.py', HERE/'baseline/worker.py',
                                  HERE/'baseline/requirements.lock', HERE/'verify.py',
                                  HERE/'git_identity.py', HERE/'case.toml')},
                   kind='correctness-only', dtype='int32', variant=args.variant,
                   route=variant['route'],
                   exactness='integer recurrence; exact equality, no tolerance',
                   dirty=bool(run(['git', 'status', '--porcelain'])),
                   source=identity['source_commit'],
                   integration_ref=identity['integration_ref'],
                   integration_commit=identity['integration_commit'],
                   integration_ref_available=identity['integration_ref_available'],
                   integration_commit_source=identity['integration_commit_source'],
                   compiler_sha256=digest(compiler), python=platform.python_version(),
                   numpy=np.__version__, numba=numba.__version__,
                   llvmlite=llvmlite.__version__, platform=platform.platform(),
                   numba_threads=numba.get_num_threads(),
                   fastmath=False, kernel_parallel=False,
                   backend='reference device (MIR)' + (' + generated Rust debug CPU' if native else '')
                           + '; Numba serial CPU',
                   cases=cases)
    if native is not None:
        receipt['native_sha256'] = digest(native)
        receipt['generated_rust_sha256'] = digest(native_package/'target/faber/src/main.rs')
        receipt['runtime_cargo_lock_sha256'] = digest(native_package/'target/faber/Cargo.lock')
        receipt['generated_manifest_sha256'] = digest(native_package/'target/faber/Cargo.toml')
    receipt_path = OUT/f'verification-{args.variant}.json'
    receipt_path.write_text(json.dumps(receipt, indent=2)+'\n')
    print(f'PASS: {len(cases)} complete-output cases; corruption rejected; {receipt_path}')


if __name__ == '__main__':
    main()
