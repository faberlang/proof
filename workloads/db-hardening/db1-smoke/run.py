#!/usr/bin/env python3
"""DB1 raw-leaf integration: actual Faber on runner and generated Rust.

Each run owns a new private temporary database. No public Norma DB API or
schema/cursor/parallel support is claimed by this internal-route smoke.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
EXPECTED = '1\n1\n7\n1.75\ntrue\n3\n255\ntrue\nConstraint\n19\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--faber', default='target/debug/faber')
    parser.add_argument('--report', default=str(HERE/'receipt.json'))
    args = parser.parse_args()
    compiler = (ROOT/args.faber).resolve()
    source = HERE/'main.fab'
    cases = []

    def command(name, cmd, timeout):
        started = time.monotonic()
        try:
            p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
            rec = dict(name=name, exit=p.returncode, seconds=round(time.monotonic()-started,3),
                       stdout=p.stdout, stderr=p.stderr[-3000:])
        except subprocess.TimeoutExpired:
            rec = dict(name=name,exit=124,seconds=timeout,stdout='',stderr='timeout')
        cases.append(rec)
        return rec

    with tempfile.TemporaryDirectory(prefix='faber-db1-') as scratch:
        temp = Path(scratch)
        out = temp/'rust'
        built = command('build-rust', [str(compiler),'build','-t','rust','-o',str(out),str(source)],90)
        built['ok'] = built['exit'] == 0
        if built['ok']:
            candidates = ([out] if out.is_file() else [])
            for line in built['stdout'].splitlines():
                candidate = Path(line.strip())
                if candidate.is_absolute() and candidate.is_relative_to(temp) and candidate.is_file():
                    candidates.append(candidate)
            if out.is_dir():
                candidates.extend(p for p in out.rglob('*') if p.is_file() and p.parent.name=='debug' and not p.suffix)
            if not candidates:
                raise RuntimeError('build succeeded without an executable: '+built['stdout'])
            executable = candidates[0]
        else:
            executable = None
        for target in ['runner','rust']:
            if target == 'rust' and executable is None:
                cases.append(dict(name=target,ok=False,stderr='generated build failed'))
                continue
            db = temp/(target+'.sqlite')
            cmd = ([str(compiler),'run',str(source),'--',str(db)] if target=='runner'
                   else [str(executable),str(db)])
            rec = command(target,cmd,30)
            rec['ok'] = rec['exit'] == 0 and rec['stdout'] == EXPECTED
            if db.exists():
                with sqlite3.connect(str(db)) as connection:
                    data = connection.execute('SELECT id,amount,note,payload FROM sample').fetchall()
                rec['persisted_rows_match'] = data == [(7,1.75,None,b'\x00\x7f\xff')]
                rec['ok'] = rec['ok'] and rec['persisted_rows_match']
            else:
                rec['ok'] = False
            if target == 'rust':
                rec['executable_sha256'] = hashlib.sha256(executable.read_bytes()).hexdigest()
        # Paths are temporary provenance, not dependencies in a saved receipt.
        for rec in cases:
            rec['stdout'] = rec.get('stdout','').replace(str(ROOT),'.').replace(str(temp),'<temporary>')
            rec['stderr'] = rec.get('stderr','').replace(str(ROOT),'.').replace(str(temp),'<temporary>')
    report = dict(scope='DB1 raw shared-leaf integration only',
                  source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                  tracked_dirty=bool(subprocess.check_output(['git','diff','--name-only'],cwd=ROOT,text=True).strip()),
                  compiler_sha256=hashlib.sha256(compiler.read_bytes()).hexdigest(),
                  probe_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  ok=all(c['ok'] for c in cases),cases=cases)
    Path(args.report).write_text(json.dumps(report,indent=2)+'\n')
    for rec in cases:
        print(rec['name'],'PASS' if rec['ok'] else 'FAIL',rec.get('seconds'),flush=True)
        if not rec['ok']:
            print(rec.get('stdout',''));print(rec.get('stderr',''))
    return 0 if report['ok'] else 1


if __name__=='__main__':
    raise SystemExit(main())
