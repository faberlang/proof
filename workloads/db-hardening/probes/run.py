#!/usr/bin/env python3
"""DB0 feasibility verifier. Expected product gaps are explicit language cases.

Every subprocess is bounded. A successful run proves the recorded feasibility
baseline only; it never establishes a database implementation in Faber.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--faber', default='target/debug/faber')
    parser.add_argument('--report', default=str(HERE / 'report.json'))
    args = parser.parse_args()
    binary = (ROOT / args.faber).resolve()
    if not binary.is_file():
        parser.error('build this worktree compiler first: cargo build -p faber')
    records = []

    def run(name, command, expected_stdout=None, timeout=90):
        start = time.monotonic()
        try:
            completed = subprocess.run(command, cwd=ROOT, text=True,
                                       capture_output=True, timeout=timeout)
            ok = completed.returncode == 0
            if expected_stdout is not None:
                ok = ok and completed.stdout.strip() == expected_stdout.strip()
            rec = dict(name=name, exit=completed.returncode, ok=ok,
                       seconds=round(time.monotonic()-start, 3),
                       stdout=completed.stdout[-2500:], stderr=completed.stderr[-2500:])
        except subprocess.TimeoutExpired:
            rec = dict(name=name, exit=124, ok=False, seconds=timeout,
                       stderr='bounded probe timed out')
        records.append(rec)
        print(name, 'PASS' if rec['ok'] else 'FAIL', rec['seconds'], 's', flush=True)

    for package in ['resource-owner', 'parallel-window']:
        manifest = str((HERE / package / 'Cargo.toml').relative_to(ROOT))
        run(package, ['cargo', 'test', '--locked', '--manifest-path', manifest])
    run('language-and-rust-baseline', [sys.executable, str((HERE/'language/run.py').relative_to(ROOT)),
                                     '--faber', str(binary), '--run', '--rust'], timeout=120)
    for name, output in [('cursor_direct', '3'), ('cursor_return', '3'),
                         ('cursor_failable', '0\n1\n2\ninjected-row-error'),
                         ('cursor_method', '6'), ('cursor_local', '10'),
                         ('cursor_sentinel', 'producer-0\nconsumer-0')]:
        source = str((HERE/'language'/(name+'.fab')).relative_to(ROOT))
        run('runner/'+name, [str(binary), 'run', source], output, timeout=30)
    run('runner/imported', [str(binary), 'run', str((HERE/'language/cursor_imported').relative_to(ROOT))], '10', timeout=30)
    revision = subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT,text=True).strip()
    report = dict(source_commit=revision, compiler_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                  scope='DB0 feasibility only; native prototypes are not Faber integration',
                  ok=all(r['ok'] for r in records), cases=records)
    Path(args.report).write_text(json.dumps(report, indent=2)+'\n')
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
