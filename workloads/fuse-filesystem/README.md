# Faber FUSE filesystem spike

Initial implementation, 2026-10-30. The laptop rung proves a real C caller can
enter a generated Faber conversation handler, perform backing-file effects, and
receive replies. Subsequent macFUSE/FSKit and Linux/kernel mounted smokes pass
with checked-in receipts. These are narrow correctness checkpoints, not full
operation coverage, durability, or performance acceptance. Goal:
[GOAL.md](../../docs/factory/fuse-filesystem/GOAL.md).

The intended metadata, open/write, error, and persistence contract is in
[semantics.md](semantics.md), with concrete expected-result traces and explicit
implementation/proof gaps in [semantics-traces.json](semantics-traces.json).
Required-but-unimplemented behavior is separate from intentionally unsupported
operations. The filesystem operations and synchronization paths described there
are implemented in this worktree. The earlier callback receipts recorded for
the 2026-11-22 sources (`receipts/studio01-callback-2026-11-22.json`, run on
Apple M5 Max and accepted by the operator; the Apple M5 Max run over identical source
hashes is `receipts/studio-callback-2026-11-22.json`) prove the operation
families over their recorded hashes only. The daemon now also reports
per-family synchronization counts (`sync_counts`, the `FUSE_SPIKE_SYNC` line):
file/directory ok and err counts taken at the native OS call, so a receipt can
tie successful client fsyncs to Faber's effects. The fresh callback receipt
over the current sources, `receipts/studio02-callback-2026-11-27.json`, carries
them: status pass, full drain, `[file ok 3, file err 0, dir ok 4, dir err 0]`.
It ran on macOS, where
the smoke accepts 0, EINVAL or ENOTSUP for directory sync, so it proves the
fsyncdir path ran, not that a directory sync succeeded — that awaits a Linux
callback or mounted run. The mounted Linux
synchronization-order trace still needs a Linux host, and the documentation does
not infer physical durability from a passing sync call.

The separate [resource contract](RESOURCES.md) and
[resource-contract.json](resource-contract.json) freeze a 16-client repeated-cycle
memory plateau and resource-drain policy, with a pure Python evaluator and
synthetic tests. Required sampling/lifecycle hooks are still missing; no real
candidate resource result or full filesystem acceptance is established.

## Current rungs

| Surface | State |
| --- | --- |
| Faber request validation and generated Rust route adapter | Checked and compiled on the laptop |
| C -> Rust -> Faber -> native backing effect -> reply | Callback smoke passes on Apple M5 Max over the current sources with Faber-path `sync_counts` (`receipts/studio02-callback-2026-11-27.json`; the earlier 2026-11-22 receipts `receipts/studio01-callback-2026-11-22.json`, operator-accepted, and `receipts/studio-callback-2026-11-22.json` cover the prior hashes), covering both synchronization families; the verdict now also requires the counts |
| Missing/duplicate files, offset writes, EOF, malformed requests, stale handles | Covered by the prior callback receipt; the fresh 2026-11-22 receipt adds live, stale, malformed and post-unlink synchronization handle cases |
| Eight concurrent readers with independent handles; handle/conversation drain | Covered by prior callback receipt; the fresh 2026-11-22 receipt also drains the new native directory handles to zero |
| Independent reference model and benchmark result-contract checker | Focused Python tests |
| macFUSE libfuse3 adapter | Compiles and passes mounted create/write/read/reopen/unmount on FSKit |
| Linux libfuse3 adapter (kernel backend) | Earlier directory-operation smoke receipts pass on hub (Arch, fuse3 3.18.3, debug); the mounted synchronization-order trace has not yet been run — the old `hub-orch/fuse-verify` route is retired, so a Linux host runs `run.py mount-smoke` directly from `workloads/fuse-filesystem`. The 2026-11-22 studio attempt is recorded as refused by preflight (`receipts/studio-mounted-attempt-2026-11-22/`): this macOS host has no libfuse3 development files and no FUSE mount support, so the trace still needs a Linux host |
| File/directory synchronization | Faber-validated fsync/fdatasync and pinned-directory fsyncdir are implemented; the smoke reports per-family `sync_counts` taken at the native OS call and its verdict requires at least one successful file sync with no file error, and the Apple M5 Max receipt over the current sources carries `[3, 0, 4, 0]` with a full drain. Successful directory sync on macOS is unproven (the assertions accept EINVAL/ENOTSUP there); the mounted Linux ordering trace is still pending, and physical durability is unproven |
| Broader mounted operation set, metadata/persistence contract proofs | Pending; see `semantics.md` and `semantics-traces.json` (a successful sync request establishes API completion/order only) |
| Native baselines and performance targets | Pending on Linux; no measured acceptance ratios |

The package now exposes a directory-backed operation set. Requests use
`[operation, a, b, c, payload...]`; replies use `[errno, result, payload...]`.
Operations 1–20 cover create/read/write/release, inode lookup and metadata,
namespace mutation, directory handles/enumeration, resource stats and teardown.
Operation 21 syncs an open file (`b=0` selects `sync_all`, `b=1` selects
`sync_data`); operation 22 syncs an open directory with full `sync_all`. Faber
validates handle and flag shape before selecting native effects. Native code
synchronizes the actual pinned descriptor and returns OS errors. The oracle does
not model these calls.

`src/handler.fab` is the policy source. `native/` embeds the emitted Rust module
without modifying it and registers its generated serving adapter through the
existing runtime API. The backing host dispatcher performs mechanical file and
directory effects against the private backing tree and holds opaque pinned
file/directory descriptor tables. Its replies are one structured value frame,
explicitly materialized and converted by Faber.
`adapter/callback.c` is a real C caller used by the laptop smoke;
`adapter/fuse.c` is the low-level Linux/macFUSE adapter using that ABI. On
macOS it selects libfuse3's portable stat ABI and links the Rust runtime's native iconv dependency.

The prototype currently lacks append semantics. Requested create modes have their FUSE file-type bits stripped by the adapter
before permission/special bits are forwarded to Faber; client umask is not
forwarded, and the native creation mode is subject to the daemon umask. Later
file stat reports the actual backing mode.
The mounted path supports uid/gid assignment and reports backing-file
ownership/mode; other SETATTR families currently return ENOSYS, which is not the
complete intended unsupported-error contract. See `semantics.md` for the precise
boundary. The reference model
already covers some of those later semantics; a reference-model pass is not a
candidate implementation pass. The Linux loop is initially single-threaded.

Known costs to measure next: conversation/thread creation per request, a second
worker for native effects (needed to avoid replying while the runtime holds its
conversation mutex), integer-list byte encoding, runtime value copies, and a
serialized descriptor-table lock. No zero-copy or competitive-performance claim
is made. The printed callback timing includes the C boundary, buffer allocation,
conversation work, and reply checks; it is not a FUSE IOPS or p99 measurement.

## Laptop reproduction

From the repository root, build the worktree compiler, then run:

```sh
cargo build -p faber
python3 workloads/fuse-filesystem/run.py preflight
python3 workloads/fuse-filesystem/run.py smoke --out workloads/fuse-filesystem/out/laptop-smoke.json
```

The driver checks/emits the Faber source, builds the standalone native crate,
uses a fresh temporary backing directory, and checks the resulting file bytes.
The smoke verdict must be an unmounted pass with zero live handles, inodes and
conversations, and with both synchronization families
(`file_fsync_fdatasync_after_unlink`, `fsyncdir_pinned_rename_unlink`) among
the reported operations, so a receipt proves the sync assertions ran and
drained, not just that the earlier operation set passed. The smoke also reports
`sync_counts` — [file ok, file err, directory ok, directory err] counted at the
native OS call — and the verdict requires at least one successful file
synchronization and no file error; malformed and stale requests are rejected by
Faber before the effect and never move the counts. The file-fsync
assertions require errno 0 everywhere; the fsyncdir assertions require errno 0
only on Linux and accept EINVAL/ENOTSUP elsewhere (macOS), so a macOS receipt
shows the fsyncdir path ran, not that directory sync succeeded.
It bounds compiler commands, native build, and smoke separately and kills the
owned process group on timeout. Generated Rust and binaries are ignored. The
native Cargo lockfile is committed. `--release` selects an optimized native
build; `--no-build` requires matching recorded source, compiler, and binary
hashes. This makes stale generated output fail rather than pass silently.

Receipts distinguish `mounted: false` and `performance_acceptance: not_run`,
record source/compiler/binary identities, host/profile, request counts, and
resource drain. All source hashes must be matched when reusing a receipt.
Build/startup is separate from the small callback sample.

For the independent reference/checker tests:

```sh
cd workloads/fuse-filesystem
PYTHONPATH=. /opt/homebrew/bin/python3 -m unittest discover -s tests -p 'test_*.py'
```

Python 3.10+ is the intended harness interpreter; use an equivalent installed
Python on Linux. `reference/oracle.py` covers positional reads/writes, zero-byte
writes, truncation, and open-handle lifetime across rename/unlink.

## Mounted smoke (macFUSE or Linux)

The laptop now has macFUSE 5.5.0 and pkg-config `fuse3` 3.18.3. Its FSKit
extension must be enabled in System Settings: General -> Login Items & Extensions
-> By Category -> File System Extensions -> macFUSE. FSKit requires no Recovery
Mode change. Linux still needs libfuse3 development files and `/dev/fuse` access.
Preflight indicates eligibility to try a mount, not confirmed extension enablement.

From the repository root:

```sh
python3 workloads/fuse-filesystem/run.py mount-smoke --out workloads/fuse-filesystem/out/mount.json
```

Darwin defaults to `--backend fskit`; Linux defaults to `kernel`. The driver builds
the adapter, creates fresh private backing/mount directories, waits at most ten
seconds for an actual mount-table entry, runs client operations in a bounded
subprocess, verifies backing bytes, unmounts, and checks daemon resource counts.
It resolves macOS temporary-directory aliases before mount detection. An unmount
failure preserves the owned directory rather than deleting through a mount.
Failure output is saved when `--out` is supplied. Debug protocol logs can be
requested with `FUSE_SPIKE_DEBUG=1`.

The mounted probe exercises namespace operations, create/write/read/fstat,
close/reopen, and a bounded Linux-only synchronization-order trace. On Linux it
fsyncs a written file and its parent after creation, then renames across two
directories and fsyncs both parents. It also writes and fsyncs the still-open
file after unlink. The client reports those calls as named synchronization
families (`mounted_write_file_fsync`, `mounted_create_parent_fsync`,
`mounted_rename_parent_fsync`, `mounted_unlink_pinned_fsync`), and the mounted
verdict requires them in a Linux client result, mirroring the callback smoke:
a Linux mounted receipt proves the ordering trace ran beside the drain checks,
and a non-Linux mounted receipt cannot claim synchronization evidence. Faber-path
evidence for that trace is the daemon's `FUSE_SPIKE_SYNC` line, recorded in the
receipt as `sync_counts`: file/directory ok and err counts taken at the native
OS call. A Linux mounted verdict requires at least two successful file and six
successful directory synchronizations (`MOUNTED_MIN_SYNC`) with no error of
either family — the exact minimum the probe issues — and a missing count line
on Linux fails the run; off-Linux counts are recorded but never claimed. The
trace records successful mounted requests and program order only; it does not
prove restart recovery or physical durability. The
unmounted callback synchronization assertions have the operator-accepted
Apple M5 Max receipt over the 2026-11-22 sources
(`receipts/studio01-callback-2026-11-22.json`, beside
the Apple M5 Max run over identical source hashes,
`receipts/studio-callback-2026-11-22.json`) and the fresh receipt over the
current sources with `sync_counts`
(`receipts/studio02-callback-2026-11-27.json`, `[3, 0, 4, 0]`, full drain);
they ran on macOS, so successful
directory sync remains unproven there, and the Linux mounted ordering trace
has not been run — the retired `hub-orch/fuse-verify` route no longer exists,
and the package now lives only under `workloads/fuse-filesystem`. The
mounted trace was attempted on Apple M5 Max on 2026-11-22 and refused before any
build or mount (`receipts/studio-mounted-attempt-2026-11-22/`): preflight finds
no libfuse3 development files and no FUSE mount support there, so the run
itself still requires a Linux host with `/dev/fuse`.
Historical
passing mounted runs have `mounted: true`, `unmounted: true`, and zero live
resources, but predate synchronization:
`receipts/macfuse-mounted-2026-10-30.json` and
`receipts/linux-mounted-2026-10-30.json`. They prove only their recorded hashes
and probe assertions. The adapter reports request, file/directory handle,
conversation, and inode counts at shutdown, and now also the per-family
`FUSE_SPIKE_SYNC` synchronization counts.

For the Linux mounted trace on a host with libfuse3 development files and
`/dev/fuse` (hub, Arch with fuse3 3.18.3), from the repository root:

```sh
cargo build -p faber
python3 workloads/fuse-filesystem/run.py smoke --out workloads/fuse-filesystem/receipts/linux-callback-<date>.json
python3 workloads/fuse-filesystem/run.py mount-smoke --out workloads/fuse-filesystem/receipts/linux-mounted-sync-<date>.json
```

The callback run executes the Linux directory-sync assertions (`dir_err == 0`),
and the mounted run must carry `sync_counts` meeting the minimums above; a
receipt written from a tree with uncommitted changes records
`working_tree_dirty: true` and is still valid evidence of the run itself.

For a manual foreground mount in private disposable directories:

```sh
python3 workloads/fuse-filesystem/run.py adapter
workloads/fuse-filesystem/out/fuse-filesystem BACKING_DIR MOUNTPOINT fskit
```

The `adapter` action builds without mounting. The kernel backend is optional and
requires its own OS setup; the harness does not change security settings. This
is a prototype, not a general-purpose mount service. macFUSE smoke is a
portability milestone; the Linux comparison matrix remains pending. A successful
fsync callback demonstrates that the mounted request completed after the native
OS synchronization call; neither that result nor a clean unmount demonstrates
restart recovery or power-loss survival.

## Benchmark contract

`benchmark.json` freezes initial workload shapes, 1/4/16 clients, and two cache
profiles. Thresholds remain 80% sequential throughput, 70% random/metadata/etc.
rates, and p99 <=2x `passthrough_ll` at matched offered load. Synchronized-write
rate is diagnostic; its p99 gate still applies. Direct storage is a control,
and `passthrough_hp` is the stronger diagnostic comparison.

Linux dependency/source pins are explicitly `UNRESOLVED`; no baseline exists
on this host. The blind-written [Linux baseline bootstrap](baseline/README.md)
provides a checksummed user-level build and a three-arm native plumbing smoke
for hub; its release-checksum placeholders must be authenticated and pinned
before it can run. No build or smoke result is claimed by those files.
`reference/checker.py` validates supplied matrix rows, repetitions,
ratios and resolved environment pins. `row_results_passed` only describes row
checks; `matrix_contract_passed` additionally requires resolved pins. Neither
field proves that real measurements or a FUSE mount occurred. Missing rows,
invalid/zero baselines, bad correctness, and unmet targets are failures. A full
acceptance receipt must additionally contain the mounted correctness, workload,
resource, raw measurement, and baseline evidence required by the goal.

The first runnable throughput slice is documented in
[SEQUENTIAL_READ_BENCHMARK.md](SEQUENTIAL_READ_BENCHMARK.md). It runs only the
single-client `sequential_read_1m` / `daemon_exercising` row against four
hub-prepared arms; the runner does not mount or build. It reports rates and
Faber/`passthrough_ll` throughput ratio only. Matched-load p99, resources,
remaining rows, and full acceptance explicitly remain not run.
