#!/usr/bin/env python3
"""Run mandatory repository gates, retaining bounded command receipts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import metadata

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'target/scipy-fft'
GATES = [('fmt', ['cargo', 'fmt', '--all', '--', '--check'], 120),
         ('stage1', ['./scripta/test', '--stage', '1'], 180),
         ('stage2', ['./scripta/test', '--stage', '2'], 290),
         ('pedantic', ['./scripta/test', '--pedantic'], 290)]

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('gate', choices=[name for name, _, _ in GATES])
    selected = parser.parse_args().gate
    OUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PATH='/opt/homebrew/bin:' + os.environ['PATH'],
               PYTHONDONTWRITEBYTECODE='1')
    results = []
    for name, cmd, cap in GATES:
        if name != selected:
            continue
        start = time.monotonic()
        with (OUT / (name + '.log')).open('w') as log:
            p = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                 env=env, start_new_session=True)
            try:
                code = p.wait(timeout=cap)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
                code = 'timeout'
        identity = metadata.integration_identity('origin/main', ROOT)
        results.append({'name': name, 'command': cmd, 'exit': code,
                        'seconds': time.monotonic() - start, 'cap_seconds': cap,
                        'source': identity['source_commit'],
                        'upstream': identity['integration_commit'],
                        'integration_ref': identity['integration_ref'],
                        'integration_ref_available': identity['integration_ref_available'],
                        'integration_commit_source': identity['integration_commit_source'],
                        'log_sha256': hashlib.sha256((OUT / (name + '.log')).read_bytes()).hexdigest()})
        (OUT / (selected + '-receipt.json')).write_text(json.dumps(results, indent=2) + '\n')
        print(json.dumps(results[-1]), flush=True)
    sys.exit(0 if all(r['exit'] == 0 for r in results) else 1)
