#!/usr/bin/env python3
"""Small full-output proof; all subprocesses bounded, artifacts under target/."""
import contextlib
import hashlib
import io
import json
import math
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

from check import check, direct_dft, parse_faber, bounds
import metadata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / 'target/scipy-fft/verify'


def run(command):
    start = time.monotonic()
    p = subprocess.run(list(map(str, command)), cwd=ROOT, capture_output=True,
                       text=True, timeout=90)
    if p.returncode:
        raise RuntimeError(f"command {command} failed ({p.returncode}):\n{p.stdout}\n{p.stderr}")
    return p.stdout, time.monotonic() - start


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    import numpy as np
    import scipy
    if sys.version_info[:3] != (3, 12, 15):
        raise RuntimeError('requires pinned Python 3.12.15')
    if (np.__version__, scipy.__version__) != ('2.2.6', '1.17.0'):
        raise RuntimeError('dependency version mismatch')
    OUT.mkdir(parents=True, exist_ok=True)
    identity = metadata.integration_identity('origin/main', ROOT)
    receipt = {'phase': 'small-correctness', 'measurement': 'not measured', 'backends': ['MIR reference CPU interpreter', 'native Rust debug'],
               'source': identity['source_commit'],
               'upstream': identity['integration_commit'],
               'integration_ref': identity['integration_ref'],
               'integration_ref_available': identity['integration_ref_available'],
               'integration_commit_source': identity['integration_commit_source'],
               'python': sys.version, 'platform': platform.platform(),
               'numpy': np.__version__, 'scipy': scipy.__version__, 'workers': 1,
               'compiler_sha256': digest(ROOT / 'target/debug/faber'),
               'source_sha256': digest(HERE / 'faber/src/main.fab'),
               'scenario_files_sha256': {str(p.relative_to(HERE)): digest(p)
                   for p in sorted(HERE.rglob('*')) if p.is_file()
                   and p.suffix in ('.py', '.fab', '.toml', '.lock')},
               'fixtures': []}
    config = io.StringIO()
    with contextlib.redirect_stdout(config):
        scipy.show_config()
    receipt['native_config'] = config.getvalue()
    staged = ROOT / 'target/scipy-fft/package'
    shutil.copytree(HERE / 'faber', staged, dirs_exist_ok=True)
    build_log, build_s = run([ROOT / 'target/debug/faber', 'build', '--target', 'rust', staged])
    (OUT / 'native-build.txt').write_text(build_log)
    native = staged / 'target/debug/perf-scipy-fft'
    receipt['native_executable_sha256'] = digest(native)
    receipt['generated_rust_sha256'] = digest(staged / 'target/faber/src/main.rs')
    receipt['native_build_seconds'] = build_s
    n, batch = 16, 2
    fixtures = {
        'mixed': [[(((r * n + j) * 37 + 11) % 101 - 50) / 32
                   for j in range(n)] for r in range(batch)],
        'impulse': [[float(j == r + 1) for j in range(n)] for r in range(batch)],
        'constant': [[float(r + 1)] * n for r in range(batch)],
        'frequency': [[math.cos(math.tau * (r + 1) * j / n) for j in range(n)]
                      for r in range(batch)],
        'zero': [[0.0] * n for _ in range(batch)],
    }
    for name, rows in fixtures.items():
        path = OUT / (name + '.txt')
        path.write_text('\n'.join(map(str, [batch, n] + [x for row in rows for x in row])) + '\n')
        reference = direct_dft(rows)
        if name == 'constant':
            analytic = [[complex(n * (r + 1) if k == 0 else 0) for k in range(n)]
                        for r in range(batch)]
        elif name == 'impulse':
            analytic = [[complex(math.cos(-math.tau*k*(r+1)/n), math.sin(-math.tau*k*(r+1)/n))
                         for k in range(n)] for r in range(batch)]
        elif name == 'frequency':
            analytic = [[complex(n/2 if k in (r+1, n-r-1) else 0) for k in range(n)]
                        for r in range(batch)]
        else:
            analytic = reference
        check(reference, analytic, rows)
        raw, baseline_s = run([sys.executable, HERE / 'baseline/run.py', path])
        data = json.loads(raw)
        baseline = [[complex(a, b) for a, b in zip(ar, ai, strict=True)]
                    for ar, ai in zip(data['real'], data['imag'], strict=True)]
        raw, faber_s = run([ROOT / 'target/debug/faber', 'run', HERE / 'faber', '--', path])
        (OUT / (name + '.faber.txt')).write_text(raw)
        actual = parse_faber(raw, batch, n)
        native_raw, native_s = run([native, path])
        (OUT / (name + '.native.txt')).write_text(native_raw)
        native_output = parse_faber(native_raw, batch, n)
        errors = {'faber': check(actual, reference, rows), 'scipy': check(baseline, reference, rows),
                  'native': check(native_output, reference, rows)}
        # Real, imaginary, NaN, missing output and incorrect ordering must fail.
        rejected = []
        for label, bad in [('real', complex(actual[0][3].real + 1, actual[0][3].imag)),
                           ('imag', actual[0][3] + 1j), ('nan', complex(float('nan'), 0))]:
            corrupt = [row[:] for row in actual]
            corrupt[0][3] = bad
            try:
                check(corrupt, reference, rows)
            except ValueError:
                rejected.append(label)
            else:
                raise AssertionError('accepted corruption: ' + label)
        for label, badtext in [('missing', '\n'.join(raw.splitlines()[:-1])),
                               ('order', '\n'.join(reversed(raw.splitlines())))]:
            try:
                parse_faber(badtext, batch, n)
            except ValueError:
                rejected.append(label)
            else:
                raise AssertionError('accepted corruption: ' + label)
        receipt['fixtures'].append({'name': name, 'batch': batch, 'length': n,
                                    'input_sha256': digest(path), 'errors': errors,
                                    'absolute_bounds': bounds(rows), 'rejected': rejected,
                                    'diagnostic_process_seconds': {'faber': faber_s, 'scipy': baseline_s, 'native': native_s}})
    (OUT / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print('PASS: five 2x16 full-output fixtures; 25 corruption rejections')
    print(OUT / 'receipt.json')


if __name__ == '__main__':
    main()
