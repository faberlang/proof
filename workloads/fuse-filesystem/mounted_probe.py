"""Client operations run in a bounded subprocess to contain a stalled mount.

Covers the directory-backed operation set through the mounted filesystem:
nested mkdir, create/write/read/fstat, lookup/getattr of arbitrary names,
truncate, rename within and across directories with an open descriptor that
keeps working, unlink of an open file, rmdir ENOTEMPTY and success, and
directory enumeration with continuation offsets (forced by small getdents64
buffers on Linux), an explicit ENOSYS for an unsupported operation, and — on
Linux — the named mounted synchronization-order families the driver's verdict
requires: write+file fsync, parent fsync after create, both parents after
rename, and the pinned file and its parent after unlink.
"""
import ctypes
import ctypes.util
import errno
import json
import os
from pathlib import Path
import stat as stat_module
import struct
import sys

mount = Path(sys.argv[1])
operations = []


def step(name):
    operations.append(name)


def expect_missing(path):
    try:
        os.stat(path)
    except OSError as error:
        assert error.errno == errno.ENOENT, (path, error)
        return
    raise AssertionError('%s still exists' % path)


# Nested directories, including a create inside a nested directory.
os.mkdir(mount / 'd1')
os.mkdir(mount / 'd1' / 'sub')
os.mkdir(mount / 'd2')
step('mkdir')

fd = os.open(mount / 'd1' / 'f.txt', os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o644)
try:
    assert os.pwrite(fd, b'hello', 0) == 5
    assert os.pwrite(fd, b'XY', 1) == 2
    assert os.pread(fd, 5, 0) == b'hXYlo'
    metadata = os.fstat(fd)
    assert metadata.st_size == 5
    assert metadata.st_uid == os.getuid()
    assert metadata.st_gid == os.getgid()
finally:
    os.close(fd)
step('create write offset_write read fstat close')

# lookup/getattr for arbitrary names, nested paths included.
assert stat_module.S_ISREG(os.stat(mount / 'd1' / 'f.txt').st_mode)
assert os.stat(mount / 'd1' / 'f.txt').st_size == 5
assert stat_module.S_ISDIR(os.stat(mount / 'd1').st_mode)
assert stat_module.S_ISDIR(os.stat(mount / 'd1' / 'sub').st_mode)
expect_missing(mount / 'd1' / 'missing')
expect_missing(mount / 'missing' / 'nested')
step('lookup getattr nested enoent')

# SETATTR size: shrink, then extend with zeros.
fd = os.open(mount / 'd1' / 'f.txt', os.O_RDWR)
os.truncate(mount / 'd1' / 'f.txt', 3)
assert os.fstat(fd).st_size == 3
assert os.pread(fd, 8, 0) == b'hXY'
os.truncate(mount / 'd1' / 'f.txt', 5)
assert os.pread(fd, 8, 0) == b'hXY\0\0'
step('truncate shrink extend')

# Rename inside one directory; the open descriptor keeps working.
os.rename(mount / 'd1' / 'f.txt', mount / 'd1' / 'g.txt')
assert os.pwrite(fd, b'!', 5) == 1
assert os.pread(fd, 6, 0) == b'hXY\0\0!'
expect_missing(mount / 'd1' / 'f.txt')
assert os.stat(mount / 'd1' / 'g.txt').st_size == 6
step('rename same dir open descriptor survives')

# Rename across directories.
os.rename(mount / 'd1' / 'g.txt', mount / 'd2' / 'moved.txt')
assert os.pread(fd, 6, 0) == b'hXY\0\0!'
expect_missing(mount / 'd1' / 'g.txt')
assert os.stat(mount / 'd2' / 'moved.txt').st_size == 6
step('rename across directories')

# Unlink under an open descriptor: the pinned file stays readable, a new
# open sees ENOENT, and closing the last descriptor is what drops it.
reader = os.open(mount / 'd2' / 'moved.txt', os.O_RDONLY)
os.unlink(mount / 'd2' / 'moved.txt')
assert os.pread(reader, 6, 0) == b'hXY\0\0!'
expect_missing(mount / 'd2' / 'moved.txt')
os.close(fd)
assert os.pread(reader, 6, 0) == b'hXY\0\0!'
os.close(reader)
step('unlink open descriptor survives')

# rmdir: ENOTEMPTY until empty, then success.
os.mkdir(mount / 'd2' / 'full')
with open(mount / 'd2' / 'full' / 'keep.txt', 'wb') as kept:
    kept.write(b'keep')
try:
    os.rmdir(mount / 'd2' / 'full')
    raise AssertionError('rmdir of a non-empty directory succeeded')
except OSError as error:
    assert error.errno == errno.ENOTEMPTY, error
os.rmdir(mount / 'd1' / 'sub')
expect_missing(mount / 'd1' / 'sub')
os.rmdir(mount / 'd1')
step('rmdir notempty empty')


def libc_handle():
    name = ctypes.util.find_library('c') or 'libc.so.6'
    return ctypes.CDLL(name, use_errno=True)


def getdents_names(path, chunk):
    """Read a directory in small getdents64 rounds to force continuation."""
    libc = libc_handle()
    call = getattr(libc, 'getdents64', None)
    if call is not None:
        call.restype = ctypes.c_int
        call.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]
        fetch = lambda directory, buffer, size: call(directory, buffer, size)
    else:
        syscall = libc.syscall
        syscall.restype = ctypes.c_long
        fetch = lambda directory, buffer, size: syscall(217, directory, buffer, size)
    directory = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    rounds = 0
    try:
        names = []
        buffer = ctypes.create_string_buffer(chunk)
        while True:
            count = fetch(directory, buffer, chunk)
            assert count >= 0, os.strerror(ctypes.get_errno())
            rounds += 1
            if count == 0:
                return names, rounds
            offset = 0
            raw = buffer.raw
            while offset < count:
                _ino, _off, reclen, _type = struct.unpack_from('<QqHB', raw, offset)
                name = raw[offset + 19:offset + reclen].split(b'\0', 1)[0]
                names.append(name.decode())
                offset += reclen
    finally:
        os.close(directory)


# Directory enumeration with continuation offsets. The daemon caps one
# readdir reply at 128 entries, so a 160-entry directory forces the kernel to
# continue from the offsets the replies carry; the small getdents64 buffers
# exercise the client side of the same offsets.
big = mount / 'd2' / 'big'
os.mkdir(big)
expected = ['f%03d' % index for index in range(160)]
for name in expected:
    descriptor = os.open(big / name, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o644)
    os.close(descriptor)
if sys.platform == 'linux':
    names, rounds = getdents_names(big, 120)
    assert rounds > 1, 'getdents64 finished in one round; continuation untested'
    children = sorted(name for name in names if name not in ('.', '..'))
    assert set(names) >= {'.', '..'}, names
else:
    # No getdents64 symbol: enumerate without proving buffer continuation.
    children = sorted(entry.name for entry in os.scandir(big))
assert children == sorted(expected), children
assert len(children) == len(set(children))
step('opendir readdir continuation' + (' getdents' if sys.platform == 'linux' else ''))

# A bounded Linux-only persistence-order trace. Each successful os.fsync is a
# completed mounted FUSE request; this records call order, not power-loss proof.
synchronization_trace = []
if sys.platform == 'linux':
    sync_a = mount / 'sync-a'
    sync_b = mount / 'sync-b'
    os.mkdir(sync_a)
    os.mkdir(sync_b)
    root_fd = os.open(mount, os.O_RDONLY | os.O_DIRECTORY)
    fd_a = os.open(sync_a, os.O_RDONLY | os.O_DIRECTORY)
    fd_b = os.open(sync_b, os.O_RDONLY | os.O_DIRECTORY)
    os.fsync(root_fd)
    synchronization_trace.append('mkdir sync-a sync-b; fsync mount root')

    sync_file = sync_a / 'trace.bin'
    sync_fd = os.open(sync_file, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    assert os.pwrite(sync_fd, b'durable', 0) == 7
    os.fsync(sync_fd)
    synchronization_trace.append('write sync-a/trace.bin; fsync file')
    step('mounted_write_file_fsync')
    os.fsync(fd_a)
    synchronization_trace.append('fsync sync-a after create')
    step('mounted_create_parent_fsync')

    moved_file = sync_b / 'trace.bin'
    os.rename(sync_file, moved_file)
    assert os.pread(sync_fd, 7, 0) == b'durable'
    synchronization_trace.append('rename sync-a/trace.bin to sync-b/trace.bin')
    os.fsync(fd_a)
    synchronization_trace.append('fsync sync-a after rename')
    os.fsync(fd_b)
    synchronization_trace.append('fsync sync-b after rename')
    step('mounted_rename_parent_fsync')

    os.unlink(moved_file)
    assert os.pwrite(sync_fd, b'!', 7) == 1
    os.fsync(sync_fd)  # the open file descriptor remains valid after unlink
    synchronization_trace.append('unlink then write and fsync pinned file')
    os.fsync(fd_b)
    synchronization_trace.append('fsync sync-b after unlink')
    step('mounted_unlink_pinned_fsync')
    assert os.pread(sync_fd, 8, 0) == b'durable!'
    os.close(sync_fd)
    os.close(fd_a)
    os.close(fd_b)
    os.rmdir(sync_a)
    os.rmdir(sync_b)
    os.fsync(root_fd)
    os.close(root_fd)
    synchronization_trace.append('rmdir sync-a sync-b; fsync mount root')
step('mounted synchronization ordering trace' if sys.platform == 'linux' else
      'mounted synchronization trace not run on this platform')

# Unsupported operations are explicit errors, not silence.
if sys.platform == 'linux':
    try:
        os.symlink('target', mount / 'd2' / 'link')
        raise AssertionError('symlink unexpectedly succeeded')
    except OSError as error:
        assert error.errno == errno.ENOSYS, error
    step('enosys symlink')

print(json.dumps(dict(status='pass', operations=operations,
                      continuation='getdents64' if sys.platform == 'linux' else 'scandir',
                      synchronization_trace=synchronization_trace,
                      synchronization_evidence=(
                          'successful mounted sync calls and their program order only; '
                          'no restart-recovery or physical-durability evidence'
                          if sys.platform == 'linux' else 'not_run_non_linux'))))
