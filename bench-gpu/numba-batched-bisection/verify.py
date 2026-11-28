#!/usr/bin/env python3
"""Verify Numba and optional Faber mode-1 answers against scalar float64 oracle."""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from checker import check

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / 'target/batched-bisection'


def run(command, timeout=180):
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                            timeout=timeout)
    if result.returncode:
        raise RuntimeError(f'{command}: {result.returncode}\n{result.stdout}\n{result.stderr}')
    return result.stdout


def sweep_compare(python, grid_path, mode1_text, label):
    output = OUT/f'{label}-mode1.txt'
    output.write_text(mode1_text)
    result = subprocess.run([str(python), str(ROOT/'simulations/drone-mission/sweep_compare.py'),
                             str(grid_path), str(output)], cwd=ROOT, capture_output=True,
                            text=True, timeout=300)
    if result.returncode:
        raise AssertionError(f'sweep_compare failed for {label}:\n{result.stdout}\n{result.stderr}')
    return result.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--faber', type=Path, help='optional built faber executable')
    parser.add_argument('--routes', action='store_true', help='also verify cpu 1/4/18 and Metal')
    parser.add_argument('--receipt', type=Path, default=OUT/'verification.json',
                        help='write durable correctness receipt here')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    py = Path(sys.executable)
    baseline = run([str(py), str(HERE/'baseline/run.py'), '--samples', '1'])
    verified = [{'route': 'numba-prange', 'answers': check(baseline)}]
    grid_path = OUT/'numba-grid.txt'
    grid_path.write_text(run([str(py), str(HERE/'baseline/sweep_numba.py'), 'grid']))
    comparisons = [{'route': 'numba-prange', 'result': sweep_compare(py, grid_path, baseline, 'numba')}]

    lines = baseline.splitlines()
    first = next((i for i, line in enumerate(lines) if line.startswith('max_payload,quad,')), None)
    if first is None:
        raise AssertionError('baseline lacks the first expected answer row')
    fields = lines[first].split(',')
    fields[-1] = str(float(fields[-1]) + 1.0)
    lines[first] = ','.join(fields)
    try:
        check('\n'.join(lines))
    except ValueError:
        corruption_rejected = True
    else:
        raise AssertionError('independent checker accepted a deliberately wrong answer')
    if args.faber:
        routes = [('cpu', 1), ('cpu', 4), ('cpu', 18), ('metal', None)] if args.routes else [('cpu', 1)]
        for device, threads in routes:
            command = [str(args.faber), 'run', '--device', device]
            if threads is not None:
                command += ['--threads', str(threads)]
            command += [str(HERE/'faber'), '--', '1', '1']
            output = run(command, timeout=300)
            verified.append({'route': device, 'threads': threads, 'answers': check(output)})
            comparisons.append({'route': f'faber-{device}-{threads or "default"}',
                                'result': sweep_compare(py, grid_path, output, f'faber-{device}-{threads or "default"}')})
            (OUT/f'verified-{device}-{threads or "default"}.txt').write_text(output)
    receipt = {'created_utc': datetime.now(timezone.utc).isoformat(),
               'scenario': 'numba-batched-bisection', 'kind': 'correctness',
               'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
               'verification_script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'host': platform.platform(), 'machine': platform.machine(),
               'python_version': platform.python_version(),
               'compiler': ({'path': str(args.faber.resolve()),
                             'version': run([str(args.faber), '--version']).strip(),
                             'sha256': hashlib.sha256(args.faber.read_bytes()).hexdigest()}
                            if args.faber else None),
               'launch_count': 8, 'lane_probes': 108, 'exact_answers': 12,
               'routes': verified, 'sweep_compare': comparisons,
               'deliberate_corruption_rejected': corruption_rejected}
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2)+'\n')
    print(f'PASS: {len(verified)} route(s), 12 scalar-oracle answers each; {args.receipt}')


if __name__ == '__main__':
    main()
