#!/usr/bin/env python3
"""Bounded callback and mounted smoke for Linux FUSE and macFUSE."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
NATIVE = HERE / 'native'


def run(command, timeout, cwd=ROOT):
    start = time.monotonic()
    process = subprocess.Popen([str(x) for x in command], cwd=cwd,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, start_new_session=True)
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.communicate()
        raise RuntimeError('command timed out after %ds: %s' % (timeout, command[0]))
    if process.returncode:
        raise RuntimeError('%s exited %d\n%s\n%s' %
                           (command[0], process.returncode, stdout[-3000:], stderr[-5000:]))
    return stdout, stderr, time.monotonic() - start


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_identity(faber):
    paths = [HERE / 'src/handler.fab', NATIVE / 'src/lib.rs', NATIVE / 'src/main.rs',
             NATIVE / 'build.rs', NATIVE / 'Cargo.toml', NATIVE / 'Cargo.lock',
             HERE / 'adapter/bridge.h', HERE / 'adapter/callback.c', HERE / 'adapter/fuse.c']
    return dict(compiler_sha256=digest(faber),
                source_files_sha256={str(p.relative_to(HERE)): digest(p) for p in paths})


def binary_path(release):
    return NATIVE / ('target/%s/fuse-filesystem-spike' % ('release' if release else 'debug'))


def verify_smoke_backing(backing):
    """The callback smoke's own end state, checked against the real tree."""
    expected_files = {
        'd/g.txt': b'hXY\x00\x00',
        'other.txt': b'second',
    }
    for name, content in expected_files.items():
        if (backing / name).read_bytes() != content:
            raise RuntimeError('backing bytes disagree for %s' % name)
    letters = sorted(chr(letter) for letter in range(ord('a'), ord('z') + 1))
    big = sorted(entry.name for entry in (backing / 'big').iterdir())
    if big != letters:
        raise RuntimeError('backing big/ listing disagrees: %r' % big)
    inner = sorted(entry.name for entry in (backing / 'd').iterdir())
    if inner != ['g.txt', 'sub']:
        raise RuntimeError('backing d/ listing disagrees: %r' % inner)
    for removed in ('d/f.txt', 'd/victim', 'd/empty'):
        if (backing / removed).exists():
            raise RuntimeError('backing still contains %s' % removed)


# The smoke binary reports which operation families it exercised; a pass that
# skipped either synchronization family proves nothing about sync.
SMOKE_SYNC_OPERATIONS = ('file_fsync_fdatasync_after_unlink',
                         'fsyncdir_pinned_rename_unlink')

# The mounted client reports its synchronization families the same way; a
# Linux mounted pass that skipped the ordering trace proves nothing about
# synchronization ordering.
MOUNTED_SYNC_OPERATIONS = ('mounted_write_file_fsync',
                           'mounted_create_parent_fsync',
                           'mounted_rename_parent_fsync',
                           'mounted_unlink_pinned_fsync')

# The mounted Linux probe issues at least two file and six directory
# synchronizations; the daemon must show every one of them at its native
# effects for a Linux mounted receipt to carry Faber-path evidence.
MOUNTED_MIN_SYNC = (2, 6)


def parse_sync_counts(daemon_log):
    """The daemon's last FUSE_SPIKE_SYNC line as
    [file ok, file err, directory ok, directory err], or None when absent."""
    lines = [line for line in daemon_log.splitlines()
             if line.startswith('FUSE_SPIKE_SYNC ')]
    if not lines:
        return None
    fields = lines[-1].split()[1:]
    if len(fields) != 4 or not all(field.isdigit() for field in fields):
        return None
    return [int(field) for field in fields]


def verify_mounted_sync_counts(result):
    """A Linux mounted receipt must show the probe's file and directory
    fsyncs reached the native synchronization effects; a non-Linux receipt
    records counts but claims nothing."""
    if result.get('continuation') != 'getdents64':
        return
    counts = result.get('sync_counts')
    if not counts or len(counts) != 4:
        raise RuntimeError('mounted daemon reported no synchronization counts')
    files, directories = MOUNTED_MIN_SYNC
    if (counts[0] < files or counts[2] < directories
            or counts[1] != 0 or counts[3] != 0):
        raise RuntimeError('mounted synchronization counts fall short of the '
                           'ordering trace: %r' % (counts,))


def verify_smoke_verdict(result):
    """The callback smoke's own verdict: pass while unmounted, with drained
    handles, inodes and conversations, the synchronization cases run, and the
    Faber-path counts showing the syncs reached the native OS call."""
    if (result.get('status') != 'pass' or result.get('mounted') is not False
            or result.get('live_handles') != 0 or result.get('live_inodes') != 0
            or result.get('live_conversations') != 0):
        raise RuntimeError('invalid smoke verdict')
    missing = [name for name in SMOKE_SYNC_OPERATIONS
               if name not in (result.get('operations') or [])]
    if missing:
        raise RuntimeError('smoke did not exercise synchronization cases: %s'
                           % ', '.join(missing))
    counts = result.get('sync_counts')
    if not counts or len(counts) != 4 or counts[0] < 1 or counts[1] != 0:
        raise RuntimeError('smoke lacks Faber-path synchronization counts: %r'
                           % (counts,))


def verify_build(faber, release):
    record = NATIVE / ('generated/build-%s.json' % ('release' if release else 'debug'))
    if not record.is_file():
        raise RuntimeError('no recorded build; omit --no-build')
    saved = json.loads(record.read_text())
    if saved != dict(**source_identity(faber), binary_sha256=digest(binary_path(release))):
        raise RuntimeError('sources/compiler/binary differ from recorded build; omit --no-build')


def preflight():
    fuse = shutil.which('pkg-config')
    system = platform.system()
    version = None
    if fuse and system in ('Linux', 'Darwin'):
        try:
            version = run([fuse, '--modversion', 'fuse3'], 5)[0].strip()
        except RuntimeError:
            pass
    build_ready = system in ('Linux', 'Darwin') and version is not None
    ready = build_ready and (system == 'Darwin' or Path('/dev/fuse').exists())
    return dict(host=platform.node(), platform=platform.platform(),
                libfuse_version=version, adapter_build_available=build_ready,
                mounted_test_available=ready,
                default_backend='fskit' if system == 'Darwin' else 'kernel',
                reason=None if ready else 'libfuse3 development files and host FUSE mount support are required',
                performance_acceptance='not_run')


def build(faber, release):
    if not faber.is_file():
        raise RuntimeError('build this worktree compiler first: cargo build -p faber')
    generated = NATIVE / 'generated'
    generated.mkdir(exist_ok=True)
    run([faber, 'check', HERE / 'src/handler.fab'], 30)
    run([faber, 'emit', '--target', 'rust', HERE / 'src/handler.fab',
         '-o', generated / 'handler.rs'], 30)
    command = ['cargo', 'build', '--locked', '--manifest-path', NATIVE / 'Cargo.toml']
    if release:
        command.append('--release')
    _, _, seconds = run(command, 180)
    record = generated / ('build-%s.json' % ('release' if release else 'debug'))
    record.write_text(json.dumps(dict(**source_identity(faber),
                                     binary_sha256=digest(binary_path(release))), sort_keys=True))
    return seconds


def adapter(release):
    status = preflight()
    if not status['adapter_build_available']:
        raise RuntimeError(status['reason'])
    flags = shlex.split(run(['pkg-config', '--cflags', '--libs', 'fuse3'], 5)[0])
    profile = 'release' if release else 'debug'
    output = HERE / 'out/fuse-filesystem'
    output.parent.mkdir(exist_ok=True)
    run(['cc', '-std=c11', '-Wall', '-Wextra', '-Werror', '-O2',
         HERE / 'adapter/fuse.c', NATIVE / ('target/%s/libfuse_filesystem_spike.a' % profile),
         *flags, *(['-liconv', '-lm'] if platform.system() == 'Darwin'
                   else ['-lpthread', '-ldl', '-lm']), '-o', output], 60)
    return dict(status='built', executable=str(output), mounted=False,
                adapter_binary_sha256=digest(output),
                adapter_source_sha256=digest(HERE / 'adapter/fuse.c'),
                performance_acceptance='not_run')


def verify_mounted_backing(backing):
    """The mounted probe's own end state, checked against the backing tree."""
    expected = ['f%03d' % index for index in range(160)]
    big = sorted(entry.name for entry in (backing / 'd2' / 'big').iterdir())
    if big != expected:
        raise RuntimeError('backing d2/big listing disagrees: %r..' % big[:5])
    for name in expected:
        if (backing / 'd2' / 'big' / name).stat().st_size != 0:
            raise RuntimeError('backing d2/big/%s is not empty' % name)
    if (backing / 'd2' / 'full' / 'keep.txt').read_bytes() != b'keep':
        raise RuntimeError('backing d2/full/keep.txt bytes disagree')
    for removed in ('d1', 'd2/moved.txt', 'd2/link'):
        if (backing / removed).exists():
            raise RuntimeError('backing still contains %s' % removed)


def verify_mounted_verdict(result):
    """The mounted probe's own verdict: a pass, and on Linux — marked by the
    getdents64 continuation the probe reports only there — the named
    synchronization families run with their ordering trace recorded. A pass
    elsewhere must not claim synchronization evidence."""
    if result.get('status') != 'pass':
        raise RuntimeError('invalid mounted verdict')
    if result.get('continuation') != 'getdents64':
        if result.get('synchronization_trace'):
            raise RuntimeError('non-Linux mounted probe reported a synchronization trace')
        return
    missing = [name for name in MOUNTED_SYNC_OPERATIONS
               if name not in (result.get('operations') or [])]
    if missing:
        raise RuntimeError('mounted probe skipped synchronization cases: %s'
                           % ', '.join(missing))
    if not (result.get('synchronization_trace') or []):
        raise RuntimeError('mounted probe recorded no synchronization-order calls')


def mount_line(mountpoint):
    # macOS prints `<dev> on <path> (<type>, ...)`; Linux prints `<dev> on <path> type <type> (...)`.
    lines = run(['mount'], 5)[0].splitlines()
    marks = (' on %s (' % mountpoint, ' on %s type ' % mountpoint)
    return next((line for line in lines if any(mark in line for mark in marks)), None)


def mount_smoke(release, backend):
    built = adapter(release)
    selected = backend or preflight()['default_backend']
    root = Path(tempfile.mkdtemp(prefix='faber-fuse-mount-')).resolve()
    backing, mountpoint = root / 'backing', root / 'mount'
    backing.mkdir()
    mountpoint.mkdir()
    server = None
    failure = None
    result = None
    daemon_log = ''
    unmounted = False
    with (root / 'daemon.log').open('w+') as log:
        try:
            server = subprocess.Popen([built['executable'], str(backing), str(mountpoint), selected],
                                      stdout=log, stderr=log, start_new_session=True)
            deadline = time.monotonic() + 10
            mounted_line = None
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError('filesystem daemon exited before mounting')
                mounted_line = mount_line(mountpoint)
                if mounted_line:
                    break
                time.sleep(0.1)
            if not mounted_line:
                raise RuntimeError('mount did not appear within 10 seconds')
            client, _, seconds = run([sys.executable, HERE / 'mounted_probe.py', mountpoint], 15)
            result = json.loads(client)
            verify_mounted_verdict(result)
            verify_mounted_backing(backing)
            result.update(mounted=True, backend=selected, mount_table_entry=mounted_line,
                          client_seconds=seconds, performance_acceptance='not_run',
                          adapter_binary_sha256=digest(Path(built['executable'])),
                          adapter_source_sha256=digest(HERE / 'adapter/fuse.c'),
                          mounted_probe_sha256=digest(HERE / 'mounted_probe.py'))
        except (RuntimeError, OSError, ValueError) as error:
            failure = str(error)
        finally:
            try:
                if mount_line(mountpoint):
                    if platform.system() == 'Darwin':
                        run(['/usr/sbin/diskutil', 'unmount', str(mountpoint)], 15)
                    else:
                        run(['fusermount3', '-u', str(mountpoint)], 15)
            except (RuntimeError, OSError) as error:
                failure = (failure or '') + '\nunmount: ' + str(error)
            # Unmounting returns before the daemon finishes its drain (Linux fusermount3
            # does not wait for it), so give it time to exit on its own and print its
            # drain statistics; SIGTERM is only for a daemon that is really stuck.
            if server is not None:
                try:
                    server.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    failure = failure or 'filesystem daemon did not exit within 30 s of unmount'
            if server is not None and server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
                try:
                    server.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
                    server.wait(timeout=5)
            if server is not None and server.returncode != 0:
                failure = failure or 'filesystem daemon exited %s' % server.returncode
            log.seek(0)
            daemon_log = log.read()[-8000:]
            unmounted = mount_line(mountpoint) is None
    if not unmounted:
        raise RuntimeError('mount cleanup failed; retained owned directory %s\n%s' % (root, daemon_log))
    shutil.rmtree(root)
    if failure:
        raise RuntimeError(failure + '\n' + daemon_log)
    stats = [line for line in daemon_log.splitlines() if line.startswith('FUSE_SPIKE_STATS ')]
    if not stats:
        raise RuntimeError('missing daemon drain statistics\n' + daemon_log)
    requests, handles, conversations, inodes = map(int, stats[-1].split()[1:])
    if not requests or handles or conversations or inodes:
        raise RuntimeError('daemon failed resource drain: ' + stats[-1])
    result.update(requests=requests, live_handles=handles,
                  live_conversations=conversations, live_inodes=inodes,
                  pre_drain_stats=[line for line in daemon_log.splitlines()
                                   if line.startswith('FUSE_SPIKE_PRESTATS')][-1:],
                  unmounted=True, daemon_log=daemon_log)
    result['sync_counts'] = parse_sync_counts(daemon_log)
    verify_mounted_sync_counts(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['preflight', 'build', 'smoke', 'adapter', 'mount-smoke'])
    parser.add_argument('--faber', type=Path, default=ROOT / 'target/debug/faber')
    parser.add_argument('--backend', choices=['fskit', 'kernel'])
    parser.add_argument('--release', action='store_true')
    parser.add_argument('--no-build', action='store_true')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    try:
        build_seconds = None
        if args.action != 'preflight' and not args.no_build:
            build_seconds = build(args.faber.resolve(), args.release)
        if args.action != 'preflight':
            verify_build(args.faber.resolve(), args.release)
        if args.action == 'preflight':
            result = preflight()
        elif args.action == 'mount-smoke':
            result = mount_smoke(args.release, args.backend)
        elif args.action == 'adapter':
            result = adapter(args.release)
        elif args.action == 'build':
            result = dict(status='built', mounted=False, performance_acceptance='not_run')
        else:
            profile = 'release' if args.release else 'debug'
            binary = NATIVE / ('target/%s/fuse-filesystem-spike' % profile)
            with tempfile.TemporaryDirectory(prefix='faber-fuse-smoke-') as backing:
                stdout, _, seconds = run([binary, backing], 30)
                result = json.loads(stdout)
                verify_smoke_verdict(result)
                verify_smoke_backing(Path(backing))
            result.update(run_seconds=seconds, binary_sha256=digest(binary))
        result.update(preflight=preflight(), build_seconds=build_seconds,
                      source_commit=run(['git', 'rev-parse', 'HEAD'], 5)[0].strip(),
                      working_tree_dirty=bool(run(['git', 'status', '--porcelain', '--untracked-files=normal'], 5)[0]),
                      handler_sha256=digest(HERE / 'src/handler.fab'),
                      native_source_sha256=digest(NATIVE / 'src/lib.rs'),
                      compiler_sha256=digest(args.faber) if args.faber.is_file() else None,
                      profile='release' if args.release else 'debug',
                      driver_sha256=digest(Path(__file__)))
        if args.action != 'preflight':
            result.update(source_identity(args.faber.resolve()))
        text = json.dumps(result, indent=2, sort_keys=True) + '\n'
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text)
        print(text, end='')
        return 0
    except (RuntimeError, OSError, ValueError) as error:
        result = dict(status='failed', error=str(error),
                      mounted=None if args.action == 'mount-smoke' else False,
                      action=args.action, backend=args.backend or preflight()['default_backend'],
                      preflight=preflight(), performance_acceptance='not_run')
        text = json.dumps(result, indent=2, sort_keys=True) + '\n'
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text)
        print(text, end='')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
