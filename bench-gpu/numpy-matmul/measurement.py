"""Native CPU measurement and full-output verification. Runs are exploratory."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time
import tomllib

import numpy as np

from git_identity import integration_identity

from measure_support import (check_output, exact_output, host_snapshot, make_inputs,
                             validate_measurement)

ROOT = Path(__file__).resolve().parents[3]
SCENARIO = Path(__file__).resolve().parent
OUT = ROOT / 'target/performance/numpy-matmul'
PACKAGE = OUT / 'native-package'
BINARY = PACKAGE / 'target/release/numpy-matmul-native'
BOUNDARY = 'allocated-matmul-plus-scalar-consumption-v1'
THREAD_VARS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
               'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True, timeout=10).strip()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def run_process(command, directory, environment, timeout=180):
    """Bound the entire child process group, retaining failed output and timing."""
    directory.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter_ns()
    stdout, stderr = directory/'stdout.txt', directory/'stderr.txt'
    # macOS time records the launched command's peak RSS, outside the warm timer.
    measured = ['/usr/bin/time', '-l', *command] if sys.platform == 'darwin' else command
    with stdout.open('w') as out, stderr.open('w') as err:
        child = subprocess.Popen(measured, cwd=ROOT, env=environment,
                                 stdout=out, stderr=err, start_new_session=True)
        try:
            code = child.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            code = 124
    text = stderr.read_text()
    rss = re.search(r'(\d+)\s+maximum resident set size', text)
    record = {'command': command, 'exit': code, 'process_elapsed_ns': time.perf_counter_ns()-start,
              'stdout': str(stdout.relative_to(ROOT)), 'stderr': str(stderr.relative_to(ROOT)),
              'peak_rss': {'bytes': int(rss[1]), 'method': '/usr/bin/time -l'} if rss else None}
    write_json(directory/'process.json', record)
    if code:
        raise RuntimeError(f'process exit {code}: {command}; see {stderr}')
    return record


def build():
    shutil.copytree(SCENARIO/'faber/benchmark', PACKAGE, dirs_exist_ok=True)
    compiler = run_process(['cargo', 'build', '-p', 'faber', '--locked'],
                           OUT/'build/compiler', os.environ.copy(), timeout=290)
    native = run_process(['target/debug/faber', 'build', str(PACKAGE), '--target', 'rust', '--release'],
                         OUT/'build/native', os.environ.copy(), timeout=180)
    sources = [SCENARIO/'faber/benchmark/faber.toml', SCENARIO/'faber/benchmark/src/main.fab']
    generated = PACKAGE/'target/faber/src/main.rs'
    locks = list((PACKAGE/'target/faber').glob('Cargo.lock'))
    receipt = {'compiler_source_commit': git('rev-parse', 'HEAD'), 'profile': 'release',
               'backend': 'rust/native CPU', 'compiler': compiler, 'native': native,
               'compiler_sha256': sha(ROOT/'target/debug/faber'), 'binary_sha256': sha(BINARY),
               'source_hashes': {str(p.relative_to(ROOT)): sha(p) for p in sources},
               'generated_hashes': {str(p.relative_to(ROOT)): sha(p) for p in [generated, *locks]}}
    write_json(OUT/'native-build.json', receipt)
    print(f'PASS: native build; receipt {OUT/"native-build.json"}')


def read_output(path, dimensions, windows, repeats, expected_token):
    with path.open() as stream:
        if stream.readline().strip() != 'matmul-native-v3':
            raise ValueError('wrong result protocol')
        first_matmul_ns = int(stream.readline())
        if first_matmul_ns <= 0:
            raise ValueError('invalid first matmul duration')
        elapsed = [int(stream.readline()) for _ in range(windows)]
        token = json.loads(stream.readline())
        shape = json.loads(stream.readline())
        values = json.loads(stream.readline())
        if stream.read().strip():
            raise ValueError('unexpected trailing worker output')
    if shape != [dimensions['m'], dimensions['n']] or len(values) != math.prod(shape):
        raise ValueError('truncated, transposed or wrong-sized output')
    if not isinstance(token, (int, float)) or not math.isfinite(token) or token != expected_token:
        raise ValueError('not all timed solves were consumed correctly')
    # Native f32 display is shortest-round-trip decimal. Decode its actual f32
    # value before the independent exact checker; no tolerance is introduced.
    output = np.asarray(values, dtype=np.float32).reshape(shape)
    return output, {'first_matmul_ns': first_matmul_ns,
                    'cold_boundary': 'first-allocated-matmul-ready-inputs-v1', 'elapsed_ns': elapsed, 'repeats': repeats, 'windows': windows,
                    'completed_repeats': repeats, 'boundary': BOUNDARY, 'token': token}


def check_build():
    receipt = json.loads((OUT/'native-build.json').read_text())
    for name, expected in receipt['source_hashes'].items():
        if sha(ROOT/name) != expected:
            raise ValueError('native source changed: run bench build')
    if sha(BINARY) != receipt['binary_sha256'] or sha(ROOT/'target/debug/faber') != receipt['compiler_sha256']:
        raise ValueError('compiler or native executable changed: run bench build')
    return receipt


def report(receipt):
    for run in receipt['runs']:
        if run.get('status') == 'pass':
            validate_measurement(run)
            first = run.get('first_matmul_ns')
            if type(first) is not int or first <= 0 or run.get('cold_boundary') != 'first-allocated-matmul-ready-inputs-v1':
                raise ValueError('invalid first-matmul measurement or boundary')
    lines = [f'# NumPy matmul — {receipt["size"]}', '',
             f'Status: {receipt["status"]}. Exploratory only; no reserved quiet host window.', '',
             f'Boundary: `{BOUNDARY}`. Includes fresh result allocation, prior-result release,',
             'loop overhead and one scalar read per solve. Inputs, one warmup, full output',
             'printing, correctness and metadata capture are outside the warm timer.', '',
             '| Implementation | Samples | Median ms/solve | Min | Max |',
             '| --- | ---: | ---: | ---: | ---: |']
    medians = {}
    for name in ('faber', 'numpy'):
        samples = [ns/r['repeats']/1e6 for r in receipt['runs'] if r['implementation'] == name and r.get('status') == 'pass'
                   for ns in r['elapsed_ns']]
        if samples:
            medians[name] = statistics.median(samples)
            lines.append(f'| {name} | {len(samples)} | {medians[name]:.6f} | {min(samples):.6f} | {max(samples):.6f} |')
    lines += ['', f'Power sources: {sorted({r[key]["source"] for r in receipt["runs"] for key in ("power_before", "power_after") if key in r})}.',
              'Power raw text and timestamps are retained before and after every process.',
              'Apple Accelerate effective thread count may be unknown even when a budget is requested.',
              'No matched-thread or final performance claim follows from an unknown thread count.',
              'Process elapsed time includes startup, input generation and full output I/O; it is not cold kernel latency.',
              'First-matmul timing uses prepared inputs and includes first-call initialization and fresh C allocation.',
              f'Full-output oracle elements: {receipt.get("oracle_elements", "unavailable")}.',
              f'Input hashes: `{receipt.get("input_hashes", {})}`.',
              f'Source commit: `{receipt["source_commit"]}`.',
              '']
    lines += ['First-matmul ms (separate from warm samples):']
    for name in ('faber', 'numpy'):
        first = [r['first_matmul_ns']/1e6 for r in receipt['runs']
                 if r['implementation'] == name and r.get('status') == 'pass']
        if first:
            lines.append(f'- {name}: median {statistics.median(first):.6f}, all samples {first}')
    lines.append('')
    if len(medians) == 2 and receipt['status'] == 'pass':
        lines += [f'Exploratory same-host median Faber/NumPy workload ratio: {medians["faber"]/medians["numpy"]:.3f}×.',
                  'This ratio describes the recorded default/explicit resource configuration only.', '']
    if receipt.get('error'):
        lines += [f'Failure: {receipt["error"]}', '']
    return '\n'.join(lines)


def measure(args):
    manifest = tomllib.loads((SCENARIO/'case.toml').read_text())
    size_table = {
        'smoke': {'name': 'smoke', 'm': 7, 'k': 11, 'n': 5},
        'medium': {'name': 'medium', 'm': 256, 'k': 256, 'n': 256},
        'large': {'name': 'large', 'm': 2048, 'k': 2048, 'n': 2048},
    }
    if args.size in manifest.get('perf', {}).get('sizes', {}):
        parts = [int(x) for x in manifest['perf']['sizes'][args.size]['parameters'].split()]
        if args.size == 'smoke' or parts != [7, 11, 5]:
            size_table[args.size] = {'name': args.size, 'm': parts[0], 'k': parts[1], 'n': parts[2]}
    dimensions = size_table[args.size]
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    directory = OUT/'runs'/f'{args.size}-{stamp}'
    path = args.receipt or directory/'receipt.json'
    if path.exists():
        raise FileExistsError(f'receipts are immutable; choose a new path: {path}')
    repeats = args.repeats or {'smoke': 1000, 'medium': 5, 'large': 1}[args.size]
    windows = args.windows
    if args.mode == 'verify':
        repeats, windows = 1, 1
    integration = integration_identity(ROOT)
    receipt = {'status': 'running', 'kind': 'exploratory', 'size': args.size, 'dimensions': dimensions,
               **integration, 'source_diff': git('status', '--short'),
               'boundary': BOUNDARY, 'cold_boundary': 'first-allocated-matmul-ready-inputs-v1',
               'dependency_lock_sha256': sha(SCENARIO/'baseline/uv.lock'),
               'python_executable_sha256': sha(Path(sys.executable)),
               'thread_budget_requested': args.threads,
               'warmups_per_process': 1, 'runs': [], 'tuning_search': 'none; fixed documented repeats',
               'limitations': ['No quiet host reservation; exploratory even on AC.',
                               'Process-startup latency is reported only with full output I/O.',
                               'GPU backends are not implemented by this CPU driver.'],
               'wrapper_sha256': sha(SCENARIO/'bench'),
               'source_hashes': {str(p.relative_to(ROOT)): sha(p) for p in sorted(SCENARIO.rglob('*'))
                                 if p.is_file() and p.suffix in ('.py', '.fab', '.toml') and 'receipts' not in p.parts}}
    write_json(path, receipt)
    try:
        receipt['build'] = check_build()
        a, b = make_inputs(dimensions['m'], dimensions['k'], dimensions['n'])
        receipt['input_hashes'] = [hashlib.sha256(x.tobytes()).hexdigest() for x in (a, b)]
        oracle_start = time.perf_counter_ns()
        expected = exact_output(a, b)
        receipt['oracle_elapsed_ns'] = time.perf_counter_ns()-oracle_start
        receipt['oracle_elements'] = int(expected.size)
        environment = os.environ.copy()
        if args.threads != 'default':
            environment.update({key: args.threads for key in THREAD_VARS})
        receipt['thread_environment'] = {key: environment.get(key) for key in THREAD_VARS}
        pairs = 1 if args.mode == 'verify' else args.processes
        for pair in range(pairs):
            for name in (('faber', 'numpy') if pair % 2 == 0 else ('numpy', 'faber')):
                run_dir = directory/f'{pair}-{name}'
                counts = [str(dimensions[key]) for key in ('m', 'k', 'n')] + [str(repeats), str(windows)]
                command = [str(BINARY), *counts] if name == 'faber' else [
                    sys.executable, str(SCENARIO/'baseline/worker.py'), *counts,
                    '--metadata', str(run_dir/'numpy-metadata.json')]
                before = host_snapshot()
                run = {'implementation': name, 'pair': pair, 'status': 'running',
                       'power_before': before['power'], 'host_before': before}
                receipt['runs'].append(run)
                try:
                    process = run_process(command, run_dir, environment)
                    run.update(process)
                finally:
                    after = host_snapshot()
                    run.update(power_after=after['power'], host_after=after)
                    # Failed subprocesses keep their power readings and process log.
                    if (run_dir/'process.json').exists():
                        run.update(json.loads((run_dir/'process.json').read_text()))
                    write_json(path, receipt)
                result, timing = read_output(ROOT/process['stdout'], dimensions, windows, repeats,
                                             float(expected[0, 0])*(1 + repeats*windows))
                correctness = check_output(a, b, result, expected=expected)
                run.update(timing)
                run['correctness'] = correctness
                validation = validate_measurement(run)
                validation['exploratory'] = True
                validation['exploratory_reasons'].append('no reserved quiet host window')
                run['measurement_validation'] = validation
                if name == 'numpy':
                    run['numpy'] = json.loads((run_dir/'numpy-metadata.json').read_text())
                else:
                    run['effective_threads'] = 'unknown at runtime; eligible large dense floats use scoped row workers'
                run['status'] = 'pass'
                write_json(path, receipt)
        receipt['status'] = 'pass'
    except Exception as error:
        receipt['status'], receipt['error'] = 'fail', str(error)
        if receipt['runs'] and receipt['runs'][-1]['status'] == 'running':
            receipt['runs'][-1].update(status='fail', error=str(error))
        raise
    finally:
        write_json(path, receipt)
        path.with_suffix('.md').write_text(report(receipt))
    print(f'PASS: {args.size}; {len(receipt["runs"])} fresh worker processes; receipt {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('build', 'verify', 'benchmark', 'report'))
    parser.add_argument('--size', choices=('smoke', 'medium', 'large'), default='smoke')
    parser.add_argument('--processes', type=int, default=3)
    parser.add_argument('--windows', type=int, default=3)
    parser.add_argument('--repeats', type=int)
    parser.add_argument('--threads', default='default')
    parser.add_argument('--receipt', type=Path)
    args = parser.parse_args()
    if not 1 <= args.processes <= 8 or not 1 <= args.windows <= 20:
        parser.error('processes must be 1..8 and windows 1..20')
    if args.repeats is not None and not 1 <= args.repeats <= 10000:
        parser.error('repeats must be 1..10000')
    if args.threads != 'default' and (not args.threads.isdecimal() or not 1 <= int(args.threads) <= 64):
        parser.error('threads must be default or an integer 1..64')
    if args.mode == 'build':
        build()
    elif args.mode == 'report':
        if not args.receipt:
            parser.error('report requires --receipt')
        print(report(json.loads(args.receipt.read_text())))
    else:
        measure(args)


if __name__ == '__main__':
    main()
