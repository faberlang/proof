#!/usr/bin/env python3
"""Complete native/SciPy correctness at a declared size, outside benchmark timing."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import tomllib

import numpy as np
import scipy
import metadata
from analytic import DEFAULT_SEED, check_output, make_input, reference

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
NATIVE = ROOT / 'target/scipy-fft/package/target/release/perf-scipy-fft'


def parse_csv(path, batch, length):
    raw = np.loadtxt(path, delimiter=',', ndmin=2)
    if raw.shape != (batch * length, 4) or not np.isfinite(raw).all():
        raise ValueError('malformed, missing or non-finite coefficients')
    indices = np.arange(batch * length)
    if not np.array_equal(raw[:, 0], indices // length) or not np.array_equal(raw[:, 1], indices % length):
        raise ValueError('output ordering/duplicate indices')
    return np.ascontiguousarray((raw[:, 2] + 1j * raw[:, 3]).reshape(batch, length))


def run(command, output):
    start = time.monotonic()
    with output.open('w') as stdout, output.with_suffix('.stderr').open('w') as stderr:
        p = subprocess.Popen(list(map(str, command)), cwd=ROOT, stdout=stdout, stderr=stderr,
                             start_new_session=True)
        try:
            code = p.wait(timeout=240)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            raise RuntimeError('verification exceeded 240 seconds')
    if code:
        raise RuntimeError(f'verifier child failed {code}: {output.with_suffix(".stderr")}')
    return time.monotonic() - start


def main():
    if sys.version_info[:3] != (3, 12, 15) or (np.__version__, scipy.__version__) != ('2.2.6', '1.17.0'):
        raise RuntimeError('requires pinned Python 3.12.15, NumPy 2.2.6, SciPy 1.17.0')
    parser = argparse.ArgumentParser()
    parser.add_argument('--size', choices=['smoke', 'medium', 'large'], required=True)
    args = parser.parse_args()
    contract = tomllib.loads((HERE / 'case.toml').read_text())
    batch, n = (int(x) for x in contract['perf']['sizes'][args.size]['parameters'].split())
    out = ROOT / 'target/scipy-fft/correctness' / (time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) + '-' + args.size)
    out.mkdir(parents=True, exist_ok=False)
    ramp = make_input(batch, n)
    j = np.arange(n)
    impulse = np.zeros((batch, n), dtype=np.float64)
    expected_impulse = np.empty((batch, n), dtype=np.complex128)
    frequency = np.empty((batch, n), dtype=np.float64)
    expected_frequency = np.zeros((batch, n), dtype=np.complex128)
    for row in range(batch):
        position, tone = (row + 1) % n, row % (n // 2 - 1) + 1
        impulse[row, position] = 1.0
        phase = -2 * np.pi * ((j * position) % n) / n
        expected_impulse[row] = np.cos(phase) + 1j * np.sin(phase)
        frequency[row] = np.cos(2 * np.pi * tone * j / n)
        expected_frequency[row, tone] = n / 2
        expected_frequency[row, n - tone] = n / 2
    constant = np.repeat(np.arange(1, batch + 1, dtype=np.float64)[:, None], n, axis=1)
    expected_constant = np.zeros((batch, n), dtype=np.complex128)
    expected_constant[:, 0] = n * np.arange(1, batch + 1)
    fixtures = [('permuted-ramp', ramp, reference(batch, n)),
                ('impulse', impulse, expected_impulse),
                ('constant', constant, expected_constant),
                ('frequency', frequency, expected_frequency)]
    identity = metadata.integration_identity('origin/main', ROOT)
    receipt = {'size': size, 'seed': DEFAULT_SEED, 'measurement': 'not measured',
               'source': identity['source_commit'],
               'upstream': identity['integration_commit'],
               'integration_ref': identity['integration_ref'],
               'integration_ref_available': identity['integration_ref_available'],
               'integration_commit_source': identity['integration_commit_source'],
               'native_sha256': hashlib.sha256(NATIVE.read_bytes()).hexdigest(), 'fixtures': []}
    for name, inputs, expected in fixtures:
        path = out / (name + '.input')
        with path.open('w') as f:
            f.write(f'{batch}\n{n}\n')
            np.savetxt(f, inputs.ravel(), fmt='%.17g')
        checks = []
        for label, command in [('faber', [NATIVE]), ('scipy', [sys.executable, HERE / 'baseline/worker.py'])]:
            result = out / (name + '.' + label + '.csv')
            elapsed = run(command + [path, '0', '1'], result)
            actual = parse_csv(result, batch, n)
            stats = check_output(actual, expected, inputs)
            # Last coefficient and imaginary corruption are deliberately rejected
            # at every performance size, not only by small checker tests.
            rejected = []
            for delta in (1.0, 1j):
                corrupt = actual.copy()
                corrupt[-1, -1] += delta
                try:
                    check_output(corrupt, expected, inputs)
                except ValueError:
                    rejected.append(str(delta))
                else:
                    raise AssertionError('large-size corruption accepted')
            checks.append({'competitor': label, 'command': list(map(str, command + [path, '0', '1'])),
                           'verification_process_seconds': elapsed, 'check': stats, 'rejected': rejected})
        receipt['fixtures'].append({'name': name, 'input_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                                    'checks': checks})
        (out / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
        print('PASS', args.size, name, batch*n, 'coefficients per competitor', flush=True)
    print(out / 'receipt.json')


if __name__ == '__main__':
    main()
