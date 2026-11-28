#!/usr/bin/env python3
"""Linux native-baseline plumbing only: three tiny fio jobs, no Faber or targets."""
from __future__ import annotations

import argparse
from contextlib import suppress
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from reference.checker import evaluate_results, load_manifest  # noqa: E402

ARMS = ('direct_storage', 'passthrough_ll', 'passthrough_hp')
SIZE = 4 * 1024 * 1024
EXPECTED_FAILURES = {'insufficient_repetitions', 'invalid_faber_rate', 'invalid_faber_p99'}


def digest(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def run(command, env, timeout=30, check=True):
    process = subprocess.Popen([str(arg) for arg in command], env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, start_new_session=True)
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except BaseException:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.communicate()
        raise
    if check and process.returncode:
        raise RuntimeError(f'{command[0]} exited {process.returncode}: {stderr[-4000:]}')
    return stdout, stderr, process.returncode


def mount_entry(mountpoint):
    # Decode mountinfo's octal-escaped spaces/backslashes, not shell output.
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        target = re.sub(r'\\([0-7]{3})', lambda match: chr(int(match[1], 8)), line.split()[4])
        if target == str(mountpoint):
            return line
    return None


def daemon_command(binary, backing, mountpoint, env, evidence):
    stdout, stderr, code = run([binary, '--help'], env, timeout=10, check=False)
    help_text = stdout + stderr
    (evidence / 'daemon-help.txt').write_text(help_text)
    if code not in (0, 1):
        raise RuntimeError(f'{binary.name} --help exited {code}')
    # The C and C++ examples have used different CLIs. Select ONLY a source
    # option explicitly advertised by this pinned binary; never default to /.
    if '--source=' in help_text:
        source = [f'--source={backing}']
    elif re.search(r'--source[ \t]+\S+', help_text):
        source = ['--source', str(backing)]
    elif re.search(r'-o\s+source=', help_text):
        source = ['-o', f'source={backing}']
    elif re.search(r'\[options\]\s+<source>\s+<mountpoint>', help_text):
        # passthrough_hp (C++): `passthrough_hp [options] <source> <mountpoint>`.
        source = [str(backing)]
    else:
        raise RuntimeError(f'cannot identify private source option; inspect {evidence}/daemon-help.txt')
    if '--foreground' in help_text:
        foreground = ['--foreground']
    elif re.search(r'(?<!\S)-f(?:[\s,]|$)', help_text):
        foreground = ['-f']
    else:
        raise RuntimeError(f'cannot identify foreground option; inspect {evidence}/daemon-help.txt')
    return [str(binary), *foreground, *source, str(mountpoint)]


def stop_daemon(server):
    # After unmount, let the FUSE loop exit normally before sending signals.
    # Otherwise a scheduling race can turn a good unmount into exit -SIGTERM.
    try:
        server.wait(timeout=5)
        return
    except subprocess.TimeoutExpired:
        pass
    with suppress(ProcessLookupError):
        os.killpg(server.pid, signal.SIGTERM)
    try:
        server.wait(timeout=5)
    except subprocess.TimeoutExpired:
        with suppress(ProcessLookupError):
            os.killpg(server.pid, signal.SIGKILL)
        server.wait(timeout=5)


def fio_row(prefix, arm, target, backing, env, evidence):
    command = [str(prefix / 'bin/fio'), '--name=baseline-plumbing',
               f'--filename={target / "smoke.bin"}', '--rw=write', '--bs=1m',
               f'--size={SIZE}', '--ioengine=sync', '--iodepth=1', '--numjobs=1',
               '--direct=0', '--verify=crc32c', '--do_verify=1', '--verify_fatal=1',
               '--clat_percentiles=1', '--percentile_list=99', '--output-format=json']
    (evidence / 'fio-command.json').write_text(json.dumps(command, indent=2) + '\n')
    stdout, stderr, code = run(command, env, timeout=30, check=False)
    (evidence / 'fio.json').write_text(stdout)
    (evidence / 'fio.stderr').write_text(stderr)
    if code:
        raise RuntimeError(f'{arm}: fio exited {code}; see {evidence}')
    jobs = json.loads(stdout)['jobs']
    if len(jobs) != 1:
        raise RuntimeError(f'{arm}: expected one fio job')
    job = jobs[0]
    if job['error'] != 0 or any(job[direction]['io_bytes'] != SIZE for direction in ('read', 'write')):
        raise RuntimeError(f'{arm}: fio write/verification did not complete exactly {SIZE} bytes')
    if (backing / 'smoke.bin').stat().st_size != SIZE:
        raise RuntimeError(f'{arm}: unexpected backing size')
    backing_sha = digest(backing / 'smoke.bin')
    if digest(target / 'smoke.bin') != backing_sha:
        raise RuntimeError(f'{arm}: mounted bytes disagree with the private backing file')
    # Only native measurements exist. Never relabel one as a Faber result.
    return {
        'arm': arm, 'workload': 'baseline_smoke_write_verify', 'clients': 1,
        'cache_profile': 'smoke_defaults_not_acceptance', 'correctness_pass': True,
        'repetitions': 1, 'baseline_rate': job['write']['bw_bytes'] / (1024 * 1024),
        'baseline_p99_ms': job['write']['clat_ns']['percentile']['99.000000'] / 1_000_000,
        'faber_rate': None, 'faber_p99_ms': None,
        'rate_unit': 'MiB/s', 'backing_sha256': backing_sha,
        'actual_shape': {'file_size_bytes': SIZE, 'request_bytes': 1024 * 1024,
                         'direction': 'write_then_verify_read', 'direct': False},
        'raw_fio': str(evidence / 'fio.json'), 'performance_acceptance': 'not_run',
    }


def run_arm(prefix, arm, env, helper, root, receipt):
    evidence = root / arm
    evidence.mkdir(mode=0o700)
    backing, mountpoint = evidence / 'backing', evidence / 'mount'
    backing.mkdir(mode=0o700)
    mountpoint.mkdir(mode=0o700)
    detail = {'arm': arm, 'backing': str(backing), 'mountpoint': str(mountpoint),
              'mounted': False, 'unmounted': arm == 'direct_storage', 'evidence': str(evidence)}
    receipt['arms'].append(detail)
    server = None
    with (evidence / 'daemon.log').open('w') as log:
        try:
            target = backing
            if arm != 'direct_storage':
                command = daemon_command(prefix / 'bin' / arm, backing, mountpoint, env, evidence)
                detail['daemon_command'] = command
                server = subprocess.Popen(command, env=env, stdout=log, stderr=log,
                                          start_new_session=True)
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    if server.poll() is not None:
                        raise RuntimeError(f'{arm}: daemon exited before mounting; see {evidence}/daemon.log')
                    entry = mount_entry(mountpoint)
                    if entry:
                        if not entry.split(' - ', 1)[1].split()[0].startswith('fuse'):
                            raise RuntimeError(f'{arm}: mount-table entry is not a FUSE filesystem')
                        detail.update(mounted=True, mount_table_entry=entry)
                        break
                    time.sleep(0.1)
                else:
                    raise RuntimeError(f'{arm}: mount did not appear within 10 seconds')
                target = mountpoint
            row = fio_row(prefix, arm, target, backing, env, evidence)
        finally:
            # Never recursively delete owned paths: even a failed unmount keeps
            # the mount, backing data, raw fio output and logs available to hub.
            try:
                if mount_entry(mountpoint):
                    run([helper, '-u', str(mountpoint)], env, timeout=10)
            finally:
                if server is not None:
                    stop_daemon(server)
                    detail['daemon_exit_code'] = server.returncode
                detail['unmounted'] = mount_entry(mountpoint) is None
        if not detail['unmounted']:
            raise RuntimeError(f'{arm}: mount remains live; retained {evidence}')
        if server is not None and server.returncode != 0:
            raise RuntimeError(f'{arm}: daemon exited {server.returncode}; see {evidence}/daemon.log')
    return row


def smoke_manifest(pins):
    # A named, single-row SMOKE scope, never the frozen acceptance matrix.
    # Keep its real repetition threshold; absent Faber data must fail checking.
    manifest = deepcopy(load_manifest())
    manifest['linux_dependencies'] = pins['linux_dependencies']
    manifest['workloads'] = [{'id': 'baseline_smoke_write_verify', 'minimum_rate_ratio': None}]
    manifest['clients'] = [1]
    manifest['cache_profiles'] = [{'id': 'smoke_defaults_not_acceptance'}]
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prefix', type=Path)
    parser.add_argument('--out', type=Path, help='receipt (default: PREFIX/baseline-smoke.json)')
    args = parser.parse_args()
    prefix = args.prefix.resolve()
    out = args.out or prefix / 'baseline-smoke.json'
    receipt = {'schema_version': 1, 'plumbing_passed': False, 'arms': [], 'rows': [],
               'performance_acceptance': 'not_run', 'faber_exercised': False,
               'acceptance_matrix_checked': False, 'driver_sha256': digest(Path(__file__))}
    try:
        if platform.system() != 'Linux':
            raise RuntimeError('this smoke is Linux-only')
        pins_path = prefix / 'bin/pins.json'
        pins = json.loads(pins_path.read_text())
        receipt.update(pins=pins, pins_sha256=digest(pins_path))
        if platform.release() != pins['linux_dependencies']['kernel']['version']:
            raise RuntimeError('kernel differs from build pins; rebuild/review pins on this host')
        for name in ('fio', 'passthrough_ll', 'passthrough_hp'):
            if digest(prefix / 'bin' / name) != pins['binary_sha256'][name]:
                raise RuntimeError(f'{name} differs from build pins')
        helper = shutil.which('fusermount3')
        if not helper or not os.access('/dev/fuse', os.R_OK | os.W_OK):
            raise RuntimeError('host fusermount3 and read/write /dev/fuse access are required')
        env = dict(os.environ)
        env['PATH'] = f'{prefix}/bin:{prefix}/venv/bin:' + env.get('PATH', os.defpath)
        env['LD_LIBRARY_PATH'] = f'{prefix}/libfuse/lib' + (
            ':' + env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
        backing = (prefix / 'backing').resolve(strict=True)
        if str(backing) != pins['backing_directory']:
            raise RuntimeError('backing directory differs from build pins')
        filesystem = run(['findmnt', '-no', 'FSTYPE', '--target', str(backing)], env, timeout=5)[0].strip()
        if filesystem != pins['linux_dependencies']['backing_filesystem']['name']:
            raise RuntimeError('backing filesystem differs from build pins')
        root = Path(tempfile.mkdtemp(prefix='baseline-smoke-', dir=backing))
        receipt.update(evidence_directory=str(root), fusermount3=helper)
        manifest = smoke_manifest(pins)
        receipt['checker_scope_manifest'] = manifest
        receipt['checker_sha256'] = digest(HERE.parent / 'reference/checker.py')
        for arm in ARMS:
            row = run_arm(prefix, arm, env, helper, root, receipt)
            checked = evaluate_results([row], manifest)
            receipt['rows'].append({'row': row, 'checker': checked})
            # A true matrix pass here would be a bug: there is no Faber arm,
            # no matched-load p99 sample, and only one tiny repetition.
            failures = {item['code'] for item in checked['failures']}
            row_failures = failures - {'unresolved_dependency'}
            if (checked['rows_checked'] != 1 or checked['required_rows'] != 1
                    or checked['matrix_contract_passed'] or checked['row_results_passed']
                    or row_failures != EXPECTED_FAILURES):
                raise RuntimeError(f'{arm}: unexpected checker result: {checked}')
        receipt['plumbing_passed'] = True
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired, KeyboardInterrupt) as error:
        receipt['error'] = str(error) or type(error).__name__
    text = json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + '\n'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text, end='')
    return 0 if receipt['plumbing_passed'] else 1


if __name__ == '__main__':
    def interrupted(signum, _frame):
        raise RuntimeError(f'interrupted by signal {signum}')

    signal.signal(signal.SIGTERM, interrupted)
    raise SystemExit(main())
