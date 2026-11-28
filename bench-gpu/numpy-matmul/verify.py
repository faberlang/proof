"""Smoke verification only; elapsed times here are not benchmark samples."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import tomllib
import subprocess
import sys
import time

from check import check, rejection_checks
from git_identity import integration_identity

ROOT = Path(__file__).resolve().parents[3]
SCENARIO = Path(__file__).resolve().parent
OUT = ROOT / 'target/performance/numpy-matmul'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def execute(command):
    start = time.monotonic()
    result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, timeout=120)
    if result.returncode:
        raise RuntimeError(f'{command}: exit {result.returncode}\n{result.stdout}\n{result.stderr}')
    return result.stdout, {'command': command, 'elapsed_s': time.monotonic()-start, 'exit': 0}


def verify(args):
    fixture = json.loads((SCENARIO / 'inputs.json').read_text())
    # Verify both the deterministic fixture and the actual Faber input embedding.
    source = (SCENARIO / 'faber/src/main.fab').read_text()
    manifest = tomllib.loads((SCENARIO / 'case.toml').read_text())
    m, k, n = (int(x) for x in manifest['perf']['sizes']['smoke']['parameters'].split())
    smoke = {'name': 'smoke', 'm': m, 'k': k, 'n': n}
    if any(fixture[key] != smoke[key] for key in ('m', 'k', 'n')):
        raise ValueError('fixture shape differs from the smoke contract')
    for label, count in [('a', fixture['m']*fixture['k']), ('b', fixture['k']*fixture['n'])]:
        expected = [(int.from_bytes(hashlib.sha256(
            f"{fixture['seed']}:{label}:{i}".encode()).digest()[:4], 'little') % 33 - 16)/16
                    for i in range(count)]
        embedded = re.search(rf"flat_{label} ← (\[.*?\])", source, re.S)
        if fixture[label] != expected or not embedded or json.loads(embedded[1]) != expected:
            raise ValueError('shared fixture or Faber embedding differs')
    version, _ = execute(['target/debug/faber', '--version'])
    package = OUT / 'package'
    shutil.copytree(SCENARIO / 'faber', package, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('target'))
    commands = []
    _, record = execute(['target/debug/faber', 'check', str(SCENARIO / 'faber')])
    commands.append(record)
    _, record = execute(['target/debug/faber', 'build', str(package), '--target', 'fmir'])
    commands.append(record)
    raw, record = execute(['target/debug/faber', 'run', str(package)])
    commands.append(record)
    (OUT / 'faber.stdout').write_text(raw)
    lines = raw.strip().splitlines()
    if len(lines) != 1 + fixture['m']*fixture['n']:
        raise ValueError(f'expected shape and all scalar values, got {raw!r}')
    faber = {'shape': json.loads(lines[0]), 'dtype': 'float32',
             'values': [json.loads(line) for line in lines[1:]]}
    raw, record = execute([sys.executable, str(SCENARIO / 'baseline/matmul.py'), str(SCENARIO / 'inputs.json')])
    commands.append(record)
    numpy = json.loads(raw)
    (OUT / 'numpy.json').write_text(raw)
    counts = {name: check(fixture, output) for name, output in [('faber', faber), ('numpy', numpy)]}
    rejected = rejection_checks(fixture, faber)
    git = lambda *cmd: subprocess.check_output(['git', *cmd], cwd=ROOT, text=True).strip()
    identity = integration_identity(ROOT)
    receipt = {
        'status': 'pass', 'kind': 'correctness-only-no-performance-claim',
        **identity,
        'compiler_version': version.strip(), 'branch': git('branch', '--show-current'), 'source_diff': git('status', '--short'),
        'hashes': {str(p.relative_to(ROOT)): sha(p) for p in
                   [SCENARIO/'inputs.json', SCENARIO/'faber/src/main.fab',
                    SCENARIO/'faber/faber.toml', SCENARIO/'verify.py', SCENARIO/'check.py',
                    SCENARIO/'baseline/matmul.py', SCENARIO/'baseline/pyproject.toml',
                    SCENARIO/'baseline/uv.lock', SCENARIO/'run', SCENARIO/'case.toml',
                    SCENARIO/'git_identity.py', ROOT/'target/debug/faber',
                    OUT/'faber.stdout', OUT/'numpy.json',
                    package/'target/faber-mir/image.fmir']},
        'backend': 'MIR runner CPU; no kernel dispatch', 'build_flags': 'cargo build -p faber --locked',
        'outputs': {'faber': faber, 'numpy': {key: numpy[key] for key in ('shape', 'dtype', 'values')}},
        'complete_elements_checked': counts, 'invalid_outputs_rejected': rejected,
        'thread_budget': {'requested': 1, 'effective': numpy['environment']['threadpools'] or 'unknown; threadpoolctl reports no pools'},
        'host': {'platform': platform.platform(), 'machine': platform.machine(), 'load': os.getloadavg()},
        'baseline': numpy['environment'], 'commands': commands,
        'limitations': ['Smoke only; no timing ratios or final measurements.',
                        'Native compiled executable and larger sizes remain unverified.'],
    }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2) + '\n')
    print(f'PASS: {counts}; rejected {len(rejected)} invalid outputs; receipt {args.receipt}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receipt', type=Path, default=OUT / 'verification.json')
    args = parser.parse_args()
    try:
        verify(args)
    except Exception as error:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(json.dumps({
            'status': 'fail', 'kind': 'correctness-only-no-performance-claim',
            'error': str(error),
        }, indent=2) + '\n')
        raise


if __name__ == '__main__':
    main()
