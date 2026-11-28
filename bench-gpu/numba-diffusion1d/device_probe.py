#!/usr/bin/env python3
"""Secondary device-route probe for the kernel package; never pooled with AOT rows.

Runs the release-built Faber CLI executing the `faber-kernel/` package on the
direct CPU device (today: the interpreted device-MIR engine) and checks every
sample's complete output against the independent oracle. Results are recorded
as a clearly-labelled secondary receipt: this engine's seconds-scale times are
NOT comparable with generated Rust AOT milliseconds (the A2 boundary; the
numba-heat2d PARALLEL_REPORT precedent). Exploratory only.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import tomllib

from benchmark import parse_sampled_output, power_state, snapshot
from checker import initial, inputs_sha256, oracle
from git_identity import integration_identity

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / 'target/diffusion1d'
CHILD_LIMIT_SECONDS = 240


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--size', choices=['smoke', 'medium', 'large'], default='medium')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--samples', type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.threads <= 8 or not 1 <= args.samples <= 5:
        parser.error('threads must be 1..8 and samples 1..5')
    manifest = tomllib.loads((HERE / 'case.toml').read_text())
    cells, steps = (int(x) for x in manifest['perf']['sizes'][args.size]['parameters'].split())
    size = {'name': args.size, 'cells': cells, 'steps': steps}
    compiler = ROOT / 'target/release/faber'
    if not compiler.is_file():
        raise FileNotFoundError('release CLI missing: cargo build -p faber --release')
    package = HERE / 'faber-kernel'
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    destination = OUT / f'device-probe-{args.size}-w{args.threads}-{stamp}'
    destination.mkdir(parents=True)
    expected = oracle(initial(cells), steps)
    integration = integration_identity(ROOT)
    command = [str(compiler), 'run', '--device', 'cpu', '--threads', str(args.threads),
               str(package), '--', str(cells), str(steps), str(args.samples)]
    receipt = {'scenario': manifest['id'], 'status': 'running',
               'classification': 'secondary-exploratory',
               'classification_reasons': ['quiet host window not reserved',
                                          'interpreted device-MIR engine; never pooled with AOT rows'],
               'size': size, 'threads': args.threads, 'command': command,
               'engine': 'direct CPU device session (CpuLaneEngine, interpreted device MIR)',
               **integration,
               'dirty': bool(subprocess.run(['git', 'status', '--porcelain'], cwd=ROOT,
                                            capture_output=True, text=True).stdout),
               'expected_output_sha256': hashlib.sha256(json.dumps(expected).encode()).hexdigest(),
               'input_sha256': inputs_sha256(cells),
               'compiler_release_sha256': digest(compiler),
               'faber_kernel_sha256': digest(package / 'src/main.fab'),
               'before': snapshot(), 'samples': []}
    receipt_path = destination / 'receipt.json'
    receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')
    try:
        before = time.monotonic()
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                                timeout=CHILD_LIMIT_SECONDS)
        wall = time.monotonic() - before
        (destination / 'stdout.txt').write_text(result.stdout)
        (destination / 'stderr.txt').write_text(result.stderr)
        if result.returncode:
            raise RuntimeError(f'device run failed: {result.stderr[-2000:]}')
        timings = parse_sampled_output(result.stdout, cells, steps, args.samples)
        receipt['samples'] = timings
        receipt['complete_outputs_checked'] = len(timings)
        receipt['wall_seconds'] = wall
        receipt['after'] = snapshot()
        receipt['power'] = receipt['after']['power']
        receipt['status'] = 'verified-secondary-exploratory'
    except Exception as error:
        receipt['status'] = 'failed'
        receipt['error'] = repr(error)
        raise
    finally:
        receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')
        print(receipt_path)


if __name__ == '__main__':
    main()
