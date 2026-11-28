# Filesystem metadata and persistence contract

This is the intended acceptance contract for the directory-backed Linux FUSE
package, refining the [goal's functional boundary](../../docs/factory/fuse-filesystem/GOAL.md#functional-boundary).
It is **not a claim that the prototype establishes physical durability**. The
implementation now routes file and directory synchronization through Faber;
callback and Linux mounted traces are present, but fresh execution receipts are
still required. No Faber language, runtime, wire operation outside this package,
filesystem implementation, or benchmark threshold is changed. The mount exposes
the implemented directory-backed operation set.

[semantics-traces.json](semantics-traces.json) pairs each numbered clause below
with a concrete expected-result trace, existing evidence, and an explicitly
open proof obligation. It describes the package's implemented operation set and
its remaining metadata/persistence evidence gaps without introducing new wire
operations.

## Reading status and evidence

- **Required / unimplemented** means goal work still owed, not a scope exclusion.
- **Intentionally unsupported** means outside this contract, with a specified
  rejection; it must not be silently accepted. An unimplemented rejection is
  still a gap. Unknown protocol operations are a separate `ENOSYS` case.
- **Partial** means the implementation/evidence covers only the stated subset.
  Source inspection is not a passing execution trace.
- **Oracle** means an independent model assertion, **callback** means the C ABI
  through compiled Faber, and **mounted Linux** means the kernel-visible result.
  A pass at one surface does not prove another.

The [oracle's explicit exclusions](reference/oracle.py) remain in force: it has
flat regular-file names and positional I/O, not directories, metadata,
permissions, durability, or concurrent mutation. Its `fsync -> ENOSYS` test is
an exclusion check, not the intended mounted fsync contract. Extending that
model and implementing the companion operations are future work.

The checked-in [Linux callback receipt](receipts/linux-callback-2026-10-30.json)
and [Linux mounted receipt](receipts/linux-mounted-2026-10-30.json) pass on hub
with libfuse3 3.18.3, debug profile. The mounted probe checks `hXYlo`, size,
uid/gid, reopen, unmount, and resource drain. It does **not** assert mode, times,
open-access enforcement, append, concurrent writes, or synchronization. Receipts
are historical, source-hashed evidence, not fresh runs or performance results.

## Fixture and comparison assumptions

Use disposable private backing trees with no out-of-band mutation. The initial
acceptance identity is a single unprivileged user (client and daemon uid/gid
match); privileged ownership cases run separately and must record credentials.
This is not a multi-user impersonation/security claim. Seed only regular files
and directories with ordinary `0777` permission bits, no ACLs or special bits.
All comparison arms must use the same semantics and error preconditions.

The intended timestamp profile is **noatime**, on both the FUSE mount and its
backing filesystem, for all arms. A harness must verify/record that setup, not
assume a mount option on FUSE disables backing atime updates. The current Linux
receipt instead records `relatime`, so it cannot prove this profile. Clocks may
step and timestamp precision may be coarser than nanoseconds; compare against
recorded clock bounds and backing timestamp granularity, not strict increases.

## Metadata

### S01 Modes and umask

**Intended — required.** Creation uses `S_IFREG | (requested_mode & 0777 &
~client_umask)` for regular files and `S_IFDIR | (requested_mode & 0777 &
~client_umask)` for directories. Type comes from the operation, not caller mode
bits. Apply the client umask exactly once: Linux may already supply a masked
mode; if an unmasked-mode capability is used, consume the request-context umask.
The daemon's process umask must not mask it a second time. Getattr and the
create reply agree with the resulting backing mode. With umask `0027`, file
`0666 -> 0640`, directory `0777 -> 0750`; a daemon umask `0077` must not change
those results. The root reflects the configured backing root, not a fictitious
mode. Permission checks use `default_permissions` and accurate attributes.
Special mode bits and chmod are intentionally unsupported (S11).

**Current — partial.** `adapter/fuse.c` fabricates root `0755` and create-reply
file `0644`, ignoring the requested mode. Native `OpenOptions` creates with its
default mode subject to the daemon umask; subsequent file stat reports the real
backing mode. Directory creation is unimplemented. **Missing proof:** `META-MODE-01`,
including create/stat agreement, permission denial, and distinct client/daemon
umasks; no existing mounted mode assertion.

### S02 Initial ownership

**Intended — required.** A new file or directory is owned by the requesting uid
and gid in the single-user fixture; root reports backing-root ownership. No
setgid-directory inheritance is promised in this ordinary-mode profile. Never
report fabricated ownership that disagrees with backing metadata.

**Current — partial.** Native creation inherits the daemon's effective identity
and host group rules. Root/create replies use process `getuid/getgid`; file
stat uses backing uid/gid. The Mac ownership follow-up is supported, but no
request-context creation policy exists. **Missing proof:** `META-OWNER-01` adds
directory/root assertions; the mounted Linux smoke proves only file uid/gid
for equal client/daemon identities.

### S03 Ownership changes

**Intended — required.** uid/gid-only changes on regular files and directories
preserve omitted fields and bytes; reflect the backing result on success.
Values `0..4294967294` are valid identifiers; omission means unchanged, not a
wire `-1`/`4294967295` assignment. Enforce Linux ownership authorization for the
fixture identity: an unprivileged owner may retain uid and select an authorized
group, but assigning an unrelated uid fails `EPERM`; privileged changes are a
separate fixture. Return backing errors, never pretend ownership changed.

**Current — partial.** UID/GID-only SETATTR for inode 2 reaches Faber validation
and native path `chown`. The adapter fills omitted fields from stat; it does not
forward client credentials. Root/directory changes are absent. Callback smoke
checks assignment of the existing owner and rejection of a negative uid, not
privilege enforcement. **Missing proof:** `META-CHOWN-01` tests partial fields,
errors, directory updates, and privileged/nonprivileged paths.

### S04 Timestamp source and representation

**Intended — required.** Getattr returns authoritative backing `atime`, `mtime`,
`ctime` seconds/nanoseconds, rounded only to actual backing precision, for files,
directories, and root. Creation sources all three from the backing host's
realtime clock within the operation's clock bounds. Do not synthesize a zero,
monotonic-clock time, or a new time during stat. Birth time is not promised.

**Current — unimplemented.** The C stat structure is zeroed; file stat transfers
only uid/gid/mode/size, and no timestamps cross the bridge. The oracle excludes
metadata. **Missing proof:** `META-TIME-01` compares mounted/backing timestamps
and create-time bounds at recorded precision.

### S05 Timestamp update rules

**Intended — required.** In the noatime fixture, read, stat, lookup, readdir,
open without truncation, close, and sync leave timestamps unchanged. A positive
write updates file mtime/ctime (including same-byte overwrites); a zero-byte
write changes neither size nor times. A size-changing truncate updates
mtime/ctime and preserves atime. An ownership change updates ctime, not
mtime/atime. Successful create/mkdir/unlink/rmdir and name-changing rename update
mtime/ctime of each affected parent; cross-directory rename affects both
parents. A moved inode's ctime and an unlinked/replaced inode's ctime/link count
follow the Linux backing operation; open handles still report that inode's
metadata. Same-path rename is a no-op. No strict time ordering is assumed across clock
steps or operations in one timestamp tick. Explicit timestamp setting is
intentionally unsupported (S11).

**Current — partial backing effects only.** Native positional I/O/chown may
change backing times, but mounted replies expose none. There is no noatime
setup, truncate, or namespace mutation implementation. **Missing proof:**
`META-TIME-02` exercises these rules with a controlled clock/precision-aware
comparison; operation-set work supplies the mutations.

## Open, write, and visibility

### S06 Access flags

**Intended — required.** Preserve `O_RDONLY`, `O_WRONLY`, and `O_RDWR` per handle.
Read through a write-only handle and write/truncate through a read-only handle
fail `EBADF` without effects; invalid `O_ACCMODE` fails `EINVAL`. Kernel mode
denials are `EACCES`. `O_CLOEXEC` is client-descriptor state, not filesystem
policy. Regular-file `O_NONBLOCK` adds no guarantee. `O_SYNC`, `O_DSYNC`, and
client `O_DIRECT` are intentionally unsupported until separately implemented;
reject with `EOPNOTSUPP`, not silently weaker buffered behavior. FUSE
`direct_io` is a cache policy, not proof of client `O_DIRECT` support.

**Current — unimplemented enforcement.** C ignores `fi->flags`; native opens
are always read-write. The mounted read-only reopen proves reading only, not
write denial. **Missing proof:** `IO-ACCESS-01`, callback checks as well as mounted
checks (the kernel can mask a missing daemon check).

### S07 Create, exclusive open, and truncate flags

**Intended — required.** `O_CREAT|O_EXCL` on an existing name fails `EEXIST`
without altering it; ordinary open preserves bytes. `O_CREAT` without `O_EXCL`
opens an existing file. `O_TRUNC` on a writable regular-file open truncates to
zero before success, updates times as S05, and is visible to other handles.
This contract rejects read-only `O_TRUNC` with `EINVAL`. Standalone truncate and
directory handles remain the companion operation set's responsibility.

**Current — partial.** Native create is always `create_new`; open neither
receives flags nor truncates. Duplicate create is checked by callback smoke,
not the full mounted open matrix. **Missing proof:** `IO-CREATE-01`.

### S08 Append

**Intended — required.** Each daemon write request on an `O_APPEND` handle
selects EOF and writes its returned byte count atomically with respect to other
writes on that inode, across handles. The supplied callback offset does not
override append. Two full writes `AA` and `BB` to an empty file produce `AABB`
or `BBAA`, never lost/interleaved bytes. This is a Linux append profile, including
Linux's append behavior for positional writes to an append descriptor; do not
use such a descriptor to prove ordinary offset writes. No multi-request or
multi-file transaction is promised.

**Current — unimplemented.** Flags are discarded; `write_at` uses the requested
offset on non-append backing descriptors. **Missing proof:** `IO-APPEND-01`
requires both callback concurrency and mounted append clients.

### S09 Overlapping writes

**Intended — required.** Writes to one inode, including append and truncate,
are serializable at daemon-request granularity across handles. A successful
short write serializes only the returned prefix; report its actual count.
Overlapping completed requests have a last-writer order, not torn mixtures
within each request; disjoint completed ranges are both preserved. This is not
atomicity of an application write split into multiple FUSE requests, nor crash
atomicity. For `......`, writes `(0,AAAA)` and `(2,BBBB)` yield only `AABBBB` or
`AAAABB` when both return four.

**Current — partial.** A global native descriptor-table mutex encloses each
backing `write_at`, and the Linux session is single-threaded, but there is no
concurrent-write proof. Eight callback readers do not prove this clause.
**Missing proof:** `IO-OVERLAP-01` with independent handles, disjoint controls,
and short-I/O injection.

### S10 Positional I/O, lifetime, and cache visibility

**Intended — required.** Non-append reads/writes use explicit offsets; EOF is a
short/empty read, holes/extension read as zero, and a zero-byte write past EOF
does not extend. Short I/O counts and OS errors must be preserved. Open handles
pin the inode across rename/unlink; closing one cannot invalidate another.
After a write/metadata operation returns, later operations through other
handles observe it, under the declared cache profile and without external
backing mutations. Warm-cache runs need equivalent invalidation/timeout policy
and correct visibility, not just fast stale replies.

**Current — partial.** File offset/EOF/zero-write and reader/drain callback
checks exist; the flat oracle additionally tests truncate and rename/unlink
lifetime. The candidate has no namespace mutations or inode pinning proof.
C sets `direct_io=1`, zero attribute timeout, and zero-initialized entry timeouts;
there is no proven warm-cache profile. **Missing proof:** `IO-VISIBILITY-01` ports
existing oracle assertions to the companion callbacks/mounted Linux and adds
cross-handle visibility and controlled short I/O.

## Errors and exclusions

### S11 Intentionally unsupported operations

**Intended — excluded, rejection required.** Hard links, symlinks/readlink,
nonregular `mknod`, xattrs/ACLs, chmod/special mode bits, explicit utimens, and
locking requests reaching the daemon return `EOPNOTSUPP` (Linux `ENOTSUP` is the
same value). Do not advertise locking/mmap/passthrough capabilities or benchmark
kernel emulation as implemented Faber operations; mmap consistency and locking
semantics are not promised. Other required contract behavior remains partial or
unimplemented (including full timestamps, access-flag enforcement, append, and
several metadata clauses); those gaps are not exclusions.

**Current — partial rejection, not this errno contract.** SETATTR rejects any
family other than uid/gid with `ENOSYS`; most excluded callbacks are unregistered,
although the required sync callbacks are now registered. Libfuse/kernel treatment
may translate errors or emulate a missing callback; absence is not proof of an
explicit Faber rejection.
**Missing proof:** `ERR-UNSUPPORTED-01` checks typed callback rejection and the
actual mounted Linux errno for each excluded family.

### S12 Request and backing errors

**Intended — required.** Unknown bridge op returns `ENOSYS`; malformed known
requests (negative offset/length, over 1 MiB request, nonbyte payload) return
`EINVAL`; stale/invalid handles return `EBADF`; missing names `ENOENT`, exclusive
duplicate create `EEXIST`. After structural validation, propagate backing
`EACCES`, `EPERM`, `ENOSPC`, `EIO`, etc., without a success count. Companion
namespace operations retain Linux `ENOTDIR`, `EISDIR`, `ENOTEMPTY`, and type/error
behavior; do not redefine them via this metadata contract.

**Current — partial.** Faber/ABI validation and backing errno forwarding exist,
with callback assertions for the listed malformed/name/handle cases. Namespace
and injected backing failure coverage is absent. **Missing proof:**
`ERR-REQUEST-01`, sharing the companion's directory/type-error tests.

## Synchronization and persistence

Successful ordinary I/O is buffered completion only. Close/release, forget,
flush, clean unmount, and reopen are **not** substitutes for explicit sync.
The obligations below define synchronization ordering and evidence limits. The
sync operations are implemented in this package, but fresh build-machine runs
remain pending and no physical-durability result is claimed.

### S13 File fsync

**Intended — required.** `fsync(file)` waits for backing file data and inode
metadata synchronization and propagates its error before replying. It works on
an open handle even after rename/unlink. It does not synchronize the name's
parent directory. A later overwrite is not covered by an earlier sync.

**Current — implemented, execution proof pending.** The FUSE fsync callback
passes its datasync flag through Faber, which validates the file handle and
selects full sync versus data sync. Native code calls `File::sync_all` or
`File::sync_data` on the pinned open descriptor and returns the OS error.
Callback assertions cover both modes and synchronization after unlink while the
file handle remains open. They have not been executed in this checkout; the
`SYNC-FILE-01` callback smoke and mounted trace still must run on the build
machine. This establishes no parent-directory sync and no physical persistence
claim.

### S14 File fdatasync

**Intended — required.** FUSE fsync with the datasync flag must perform backing
data synchronization, including size/allocation metadata necessary to retrieve
those bytes. It need not persist unrelated ownership/timestamps, and does not
persist directory entries. Calling the stronger fsync is valid if declared and
matched in the comparator; silently performing no sync is not.

**Current — implemented, execution proof pending.** Faber validates the
flag and selects the native data-sync effect; native calls `File::sync_data`
for datasync and propagates its OS error. Callback assertions exercise the
flag, but no fresh run or injected-error result is available yet.
`SYNC-DATA-01` still needs a mounted growth assertion and error-injection proof.
The stronger `sync_all` path remains available for ordinary fsync. Neither mode
syncs a parent directory.

### S15 Create and removal directory durability

**Intended — required.** Durable file creation requires writing and syncing the
file, then syncing its parent directory after entry creation. Durable mkdir
also requires syncing the new directory and its parent; if ancestors are newly
created, synchronize the affected chain. Durable unlink/rmdir requires syncing
the affected parent after removal. Directory fsync must synchronize the backing
directory, not a regular file or a no-op. File fsync alone promises no durable
name; an unsynced negative case must not require actual loss on restart.

**Current — synchronization primitive implemented; complete namespace sequence
proof pending.** Directory handles now retain native directory descriptors and
fsyncdir calls `sync_all` on that descriptor. The datasync bit is validated but
does not weaken a directory sync. The Linux mounted probe issues file fsync
before parent fsync after create, then fsyncs both distinct parent directories
after cross-directory rename. It records successful call order only and has not
been run here. `SYNC-ENTRY-01` still needs the Linux run and mkdir/removal
obligation assertions. Directory-sync error propagation follows the native OS
result; no restart or power-loss durability is established.

### S16 Same-directory rename durability

**Intended — required.** Rename has the companion's atomic namespace semantics.
For a durable destination containing new data: sync the source file's data
first, rename, then fsync the common parent once after rename. This also covers
replacement/removal of an existing destination entry. Old open destination
handles retain the replaced inode until close. File sync alone is not a durable
rename, and no cross-file transaction is implied.

**Current — operations and sync primitive implemented; same-directory
replacement trace remains open.** The Linux mounted probe records cross-directory
rename followed by synchronization of each distinct parent. The callback smoke
also checks a directory descriptor remains syncable after rename and removal.
Neither trace has been executed here, and no identity-aware replacement/failure
trace establishes crash recovery or physical durability. `SYNC-RENAME-01` still
requires same-directory replacement with source-file and common-parent sync
ordered around rename. File sync alone still does not establish durable name
state.

### S17 Cross-directory rename durability

**Intended — required.** After syncing source data as needed, rename `A/x` to
`B/y`, then sync **both A and B** after the rename, even when replacing `B/y`.
Either parent-sync order is acceptable; success for the durable sequence
requires both. One parent or file fsync alone is insufficient. For moved
directories with no newly modified contents, both parent obligations still
apply; separately modified/new directory contents also require their own sync.
No across-filesystem rename is promised; return backing `EXDEV`.

**Current — partial.** The Linux mounted probe source records cross-directory
rename followed by syncing each distinct parent descriptor. This source trace
has not been run. `SYNC-CROSS-01` still requires replacement, moved-directory,
and parent-failure cases; neither the source nor a future passing sync-call
trace proves physical durability.

### S18 Sync errors and limits of recovery evidence

**Intended — required.** Sync failures (`EIO`, `ENOSPC`, etc.) fail that sync and
the claimed durable sequence; no later successful close erases the failure.
An unsupported backing directory sync must be reported, not called durable.
Receipts separate (1) observed sync API/order/error behavior, (2) daemon
kill/restart/remount recovery with the OS still running, and (3) actual
crash/power-loss survival under a declared backing filesystem/device/cache
model. Only (3) can establish that survival claim; even (1) is conditional on
the host stack honoring sync. Restart tests and clean unmounts are not power-loss
proof, and no such claim is currently made.

**Current — partial.** The native effect returns `sync_all`, `sync_data`, and
directory `sync_all` OS failures through Faber to the caller; source inspection
shows no unconditional success path. No deterministic OS-error injection has
been added or run. `SYNC-FAILURE-01` still needs deterministic error injection
and separately labelled daemon-restart recovery. The mounted trace records
successful request ordering only; it does not test restart recovery. No crash or
power-loss survival is claimed.

## Static table validation and deferred execution

`semantics-traces.json` uses repository-root-relative paths. Markdown fragments
name headings; source/test fragments are literal text locators, not web anchors;
receipt fragments locate recorded keys or values. `evidence.kind` separates
source inspection, oracle assertions, and historical execution receipts.
`missing_test` is an open obligation, never a passing result.

From the repository root, this lightweight check only parses documentation and
resolves local evidence references; it neither compiles nor runs filesystem tests:

```sh
python3 - <<'PY'
import json
import re
from pathlib import Path

base = Path('workloads/fuse-filesystem')
table = json.loads((base / 'semantics-traces.json').read_text())
doc = (base / 'semantics.md').read_text()
traces = table['traces']
assert table['schema_version'] == 1 and table['path_base'] == 'repository_root'
assert len({t['id'] for t in traces}) == len(traces)
assert {t['clause_id'] for t in traces} == set(re.findall(r'^### (S\d+) ', doc, re.M))
for t in traces:
    assert t['id'] in doc and t['steps'] and t['missing_test']
    assert t['disposition'] in {'required', 'intentionally_unsupported'}
    assert t['implementation_status'] in {'partial', 'unimplemented'}
    assert t['proof_surfaces'] and set(t['proof_surfaces']) <= {'oracle', 'callback', 'mounted_linux'}
    assert t['evidence']
    for ref in [t['clause']] + [e['ref'] for e in t['evidence']]:
        name, sep, fragment = ref.partition('#')
        path = Path(name)
        assert path.is_file(), ref
        text = path.read_text()
        if sep and path.suffix == '.md':
            headings = re.findall(r'^#+ (.+)$', text, re.M)
            anchors = {re.sub(r'[^a-z0-9 -]', '', h.lower()).replace(' ', '-') for h in headings}
            assert fragment in anchors, ref
        elif sep:
            assert fragment in text, ref
print(f'{len(traces)} unique traces; all clauses and evidence references resolve')
PY
```

**Left for the build machine:** existing narrow oracle tests
(`cd workloads/fuse-filesystem && PYTHONPATH=.:tests python3 -m unittest
test_contract.ReferenceTraceTests`), callback smoke (`python3 workloads/fuse-filesystem/run.py smoke --out
workloads/fuse-filesystem/out/semantics-callback.json`), and on prepared Linux
mounted smoke (`python3 workloads/fuse-filesystem/run.py mount-smoke --out
workloads/fuse-filesystem/out/semantics-mounted.json`). These existing probes
only reproduce their documented subset; they cannot pass missing table traces.
Implement the named missing tests alongside the companion operations before
claiming those clauses, then run only their focused oracle/callback/mounted
surfaces. No broad corpus sweep or benchmark is needed for this document change.
