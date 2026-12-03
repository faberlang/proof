#!/usr/bin/env python3
"""DB2 owned-resource integration: actual public Norma API on runner/Rust.

Each run owns a new private temporary database. Typed rows, cursors and parallel transformations remain later units.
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
EXPECTED = '1\n1\n1\nAdmission\nAdmission\nConstraint\n19\n1\n0\n1\n1\ntrue\n1\ntrue\nClosed\nClosed\ntrue\nfalse\n'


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

    with tempfile.TemporaryDirectory(prefix='faber-db2-') as scratch:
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
                    data = connection.execute('SELECT id,value FROM sample ORDER BY id').fetchall()
                rec['persisted_rows_match'] = data == [(0,70),(1,11),(2,20),(100,80),(101,81),(200,82)]
                rec['ok'] = rec['ok'] and rec['persisted_rows_match']
            else:
                rec['ok'] = False
            if target == 'rust':
                rec['executable_sha256'] = hashlib.sha256(executable.read_bytes()).hexdigest()
        api_only = command('api-only', [str(compiler), 'run', str(HERE/'api-only.fab')], 20)
        api_only['ok'] = api_only['exit'] == 0 and api_only['stdout'] == 'released\n'
        generic = command('generic-api-only', [str(compiler), 'run', str(HERE/'generic-api-only.fab')], 20)
        generic['ok'] = generic['exit'] == 0 and generic['stdout'] == 'released\n'
        negative = command('copy-refused', [str(compiler), 'check', str(HERE/'copy-refused.fab')], 20)
        negative['ok'] = negative['exit'] == 65 and 'SEM066:copy_nonduplicable_member' in negative['stderr']
        unsupported = command('unsupported-ts', [str(compiler), 'emit', '-t', 'ts', str(HERE/'unsupported.fab')], 20)
        unsupported['ok'] = unsupported['exit'] != 0 and 'SEM011:sermo_resource_target_unsupported' in unsupported['stderr']
        for locale, expected in [('en', 'true\n'), ('la', 'verum\n')]:
            # Exercise package-MIR library linking with both locale readers.
            # Standalone translated-library dispatch is a separate CLI limit;
            # these explicit package fixtures do not claim that path works.
            package = temp/('locale-'+locale+'-package')
            (package/'src').mkdir(parents=True)
            (package/'src'/'main.fab').write_text((HERE/('locale-'+locale+'.fab')).read_text())
            (package/'faber.toml').write_text(
                '[package]\nname = "db2-locale-'+locale+'"\nversion = "0.1.0"\nedition = "balbus"\n\n'
                '[paths]\nsource = "src"\nentry = "main.fab"\n'
            )
            localized = command('locale-'+locale, [str(compiler), 'run', str(package)], 20)
            localized['ok'] = localized['exit'] == 0 and localized['stdout'] == expected
        # Paths are temporary provenance, not dependencies in a saved receipt.
        for rec in cases:
            rec['stdout'] = rec.get('stdout','').replace(str(ROOT),'.').replace(str(temp),'<temporary>')
            rec['stderr'] = rec.get('stderr','').replace(str(ROOT),'.').replace(str(temp),'<temporary>')
    report = dict(scope='DB2 public resource/transaction and scope integration',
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
