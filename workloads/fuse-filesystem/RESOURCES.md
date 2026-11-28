# Frozen memory plateau and resource drain contract

**Design contract, not a candidate result.** [resource-contract.json](resource-contract.json)
freezes `fuse-resource-v1` before any candidate resource measurements. It refines
[GOAL.md lines 133–136 and 157–163](../../docs/factory/fuse-filesystem/GOAL.md)
and complements, without weakening, the [metadata/persistence contract](semantics.md).
No language, C, Rust, Faber, mount runner, or benchmark implementation is changed.
Synthetic records establish evaluator behavior only. **No real candidate resource
result or full filesystem acceptance is established.** Historical zero-handle
shutdown smokes are not evidence for this contract.

The JSON is the numeric authority; this document defines the quantities and
work. Changes require a new contract revision frozen before another candidate
run, with rationale. Never fit limits to an observed candidate, drop bad cycles,
restart between cycles, or relabel a leak as cache retention.

## Scope, fixture, and repeated work

This is one Linux, single-process daemon stress profile with **16 concurrent
clients**, not the throughput/latency matrix or its five-repetition requirement.
All daemon threads are charged; service child processes are forbidden. The
sampler/generator runs outside the daemon. Use prebuilt binaries and a disposable
private backing tree; no out-of-band mutation during the run. Record source,
binary/build, host/kernel/storage, credentials, mount/backing options, sampler
version, fixture identity/seed, correctness checks and raw samples. Source/build
identity strings in evaluator input refer to that independently retained evidence;
the evaluator does not authenticate it.

Seed before starting the daemon, with ordinary modes and the noatime/single-user
assumptions of `semantics.md`:

- `data/00` … `data/15`: sixteen 64 MiB regular files (1 GiB total), byte `0x5a`.
- `meta/00` … `meta/99`: 100 directories, each containing files `000` … `099`
  (10,000 empty regular files).
- `large/000000` … `large/099999`: 100,000 empty regular files in one directory.
- Only these objects and their parents; no links, sparse substitution, scratch
  leftovers or external writers. Seed/ordering identifier is `1` (no RNG).

Use the JSON's `daemon_exercising` profile: bypass the FUSE file-data cache,
zero entry/attribute/negative timeouts, no writeback cache or kernel passthrough.
Verify effective options and actual dispatch counts. **Do not drop backing or
host caches**, unmount, collect garbage forcibly, or trim the allocator between
cycles. A matched warm-cache resource profile and other concurrency/fixture
scales need separate future contracts; this one cannot accept them by substitution.

Every cycle runs these phases in order, with all 16 clients and a barrier between
phases. Partition metadata paths by `(directory * 100 + file) % 16` and directory
creation by `directory % 16`; clients use their own data file.

1. Open all 16 data files before starting. Per client, overwrite the whole file
   sequentially with 64 one-MiB writes, then verify it with 64 one-MiB reads.
   Next perform 256 alternating 4 KiB reads/writes (`j=0..255`, even means read),
   at offset `((j * 104729 + client * 8191) % 16384) * 4096`. Write/verify `0x5a`.
   Close every handle. Aggregate: 1,024 writes and 1,024 reads of 1 MiB; 2,048
   writes and 2,048 reads of 4 KiB. Short transfers must be completed/verified;
   the aggregate counts describe logical requests, not backing syscalls.
2. For each seeded metadata file: stat, open read-only, close; exclusively create
   sibling `<name>.tmp`, write one `0x5a` byte, rename to `<name>.moved`, unlink
   **while still open**, read/verify the byte through that handle, then close.
   After all paths finish, mkdir/rmdir one `scratch` child in each metadata
   directory. Assert no leftovers and unchanged seeded names/bytes.
3. All clients opendir `large` and meet a barrier with 16 directory handles open.
   Each enumerates to EOF using a 4,096-byte read buffer and continuation cookies,
   verifying exactly the 100,000 seeded names once, excluding `.`/`..`; then close.

Thus the same bounded working set is revisited, while temporary inode and
unlinked-open lifetimes are exercised. `work_completed` must equal the JSON
summary in **every** cycle, including warmup. Count at least 6,144 additional
daemon-dispatched requests per cycle (the logical data I/O alone); the count is
not a replacement for the generator's operation/byte/correctness evidence.
Unsupported operations, workload errors, timeouts or an unverified fixture mean
incomplete evidence, not successful resource acceptance.

## Timing and baseline

Preinitialize any permanent worker pool **before** baseline; no lazy persistent
pool growth or baseline redefinition after warmup is allowed. Start sampling
only once mounted and quiescent, before any workload. The three initial baseline
snapshots target relative monotonic times **0, 500, 1,000 ms** (first exactly 0,
others with **±20 ms** scheduler tolerance). All resource counts must be identical
across them, within their JSON baseline caps. Baseline RSS
`B` is the **maximum** of these three RSS values, each at most **128 MiB**.
An unstable/missing baseline is incomplete evidence; an over-cap baseline is a
bound failure. The baseline is not the minimum later observed candidate value.

Run **3 warmup + 12 measured** work/drain cycles, consecutively, in that order.
No omissions, extra cycles or selected windows. Each cycle has:

- A start snapshot, before issuing requests, strictly after the previous drain
  (first cycle after the last baseline sample), with baseline live counts. Sample
  throughout work nominally every **100 ms**, at gaps of **at most 120 ms**,
  including a work-end snapshot. At least two work samples, positive duration,
  maximum **600,000 ms** of work; all clients have
  stopped issuing and closed handles when work ends. Drain begins there; release,
  forget and outstanding worker teardown may still be pending.
- Exactly **51 drain snapshots**. The first is at work end exactly; snapshots
  1–49 target work end + `100, 200, …, 4,900 ms`, each with **±20 ms** tolerance.
  Snapshot 50 targets **4,980 ms ±20 ms**, scheduled early so its actual timestamp
  cannot exceed the **5,000 ms deadline**. Use actual timestamps, never fabricated
  scheduled times. This freezes scheduler tolerance rather than leaving it to
  the sampler or accepting a measurement taken after the deadline.
  The last **3** must each be at the original live-resource baseline, and span
  **at least 160 ms** of actual time (nominally 180 ms). The **5-second deadline
  includes this stability confirmation**; a single lucky zero or cleanup only
  at unmount is insufficient. Drain does not issue synthetic forgets or erase
  real references: wait for actual release/forget
  and teardown. If the kernel retains references, report the failed bound; do not
  silently exclude them. Collect the entire drain even if idle is reached early.
- The next work-start snapshot is strictly later than the prior drain deadline.
  Warmup has the same peak, idle and drain bounds; it is excluded only from the
  memory plateau calculation.

A missing deadline snapshot is incomplete evidence, not an observed leak. A
valid above-baseline counter at a required idle point is an actual bound failure.
Counts are coherent snapshots: instrument lifecycle accounting under its locks
or an equivalent snapshot protocol, not inconsistent unrelated reads. Millisecond
timestamps are integers from one monotonic clock, not wall-clock times.

## Accounting and fixed bounds

All memory is **bytes**, `MiB = 1,048,576`; counts and timestamps are nonnegative
integers (not booleans, floats, nulls, estimates, deltas or rates).

| Metric | Meaning / idle rule |
| --- | --- |
| `daemon_rss_bytes` | Main daemon Linux `/proc/PID/status` `VmRSS * 1024`, including allocator arenas, stacks, anonymous and mapped-file resident pages; shared resident pages charged in full. Not virtual size, client RSS or host cache size. |
| `daemon_peak_rss_bytes` | Cumulative `VmHWM * 1024` from daemon launch, never decreasing and never below RSS. Includes startup conservatively; captures transient RSS peaks between polls. |
| `descriptors` | All daemon `/proc/PID/fd` entries, including stdio, FUSE device, backing-root and permanent runtime fds. External observer adds none. Pre-work baseline 3–16; exact return, peak <= baseline + 64. |
| `file_handles` | Live logical regular-file handles, including unlinked files, not just descriptor-table entries. Baseline 0; peak 64. |
| `inode_pins` | Distinct non-root inode records with any live handle, lookup or in-flight pin, including unlinked inodes; baseline 0, peak 131,072. |
| `lookup_references` | Sum of outstanding explicit FUSE `nlookup` multiplicities, including any explicit root references, balanced by real forget/batch-forget; baseline 0, peak 262,144. |
| `directory_handles` | Live opendir/readdir handle/continuation state through releasedir, including backing directory streams; baseline 0, peak 16. |
| `conversations` | All live serving and native-effect conversations, not cumulative starts; baseline 0, peak 128. |
| `workers` | All live request/effect/serving worker threads, including threads not yet exited after replying and preinitialized pool workers; baseline 0–32, exact return, peak <= baseline + 128. |
| `threads` | Entire daemon `/proc/PID/task` count, including runtime threads, not only labeled workers; baseline 1–36, exact return, peak <= baseline + 256. At least one non-worker thread, so workers < threads. |
| `inflight_requests` | Accepted requests not fully completed/replied/cancelled; baseline 0, peak 128. |
| `child_processes` | All live daemon service descendants; 0 throughout. Clients/sampler are not descendants. |
| `cached_inodes` | Unpinned non-root inode cache records only; initially 0, may retain at most 16,384, including during work. |
| `cached_directory_entries` | Unpinned name/enumeration cache entries only; initially 0, may retain at most 131,072, including during work. |
| `daemon_requests` | Cumulative dispatched requests, monotonically nondecreasing, with the per-cycle minimum above. No idle equality requirement. |

The single permanent root inode record is excluded from inode/cache counts;
only its **implicit** permanent reference is excluded from lookup counts. Explicit
root lookup references still count. Every other pin belongs in the live counters.
Entries that own descriptors, handles, lookup references or workers are **not**
unpinned cache retention. Cache memory
still belongs to RSS. Counter peak caps apply to every supplied snapshot; unlike
RSS's lifetime high-water mark they do not claim sub-poll count peaks were captured.

RSS peak (both current RSS and high-water mark) <= **512 MiB**. At every cycle
start and each of the last three drain points, RSS <= **192 MiB** and <= `B +
64 MiB`. For measured cycles 1–12, let `I_i` be the median RSS of that cycle's last
three drain snapshots. Require **all three** plateau tests, inclusively:

1. `max(I) - min(I) <= 8 MiB` across all 12 measured cycles.
2. Positive ordinary least-squares slope <= **262,144 bytes/cycle**. With
   `x=0..11`, compare `n*sum(x*I)-sum(x)*sum(I)` to
   `262144 * (n*sum(x*x)-sum(x)^2)` exactly (no rounding); negative slopes pass.
3. `median(last 3 I) - median(first 3 I) <= 4 MiB` (negative changes pass).

Rationale: 16 one-MiB concurrent requests need 16 MiB of payload alone; a 512 MiB
peak leaves room for several encoding/copy buffers, thread stacks and allocator
arenas, without allowing memory proportional to all transferred bytes. The
64 MiB retained allowance permits bounded arenas/metadata caches after close.
The cache caps permit a full name index but force eviction rather than retaining
all 110,016 file inode objects. The 8 MiB range tolerates page/arena churn; the
256 KiB/cycle trend and 4 MiB end-window limits prevent a smooth half-MiB/cycle
leak from hiding inside that range. Three warmups amortize initialization;
twelve cycles provide an explicit finite-window trend check, not a proof against
arbitrarily slow or delayed leaks. These are engineering budgets, not estimates
inferred from a candidate or throughput claims.

Record `/proc/meminfo` `Cached`, `SReclaimable`, and `Shmem` (KiB * 1024) as
`host_cached_bytes`, `host_sreclaimable_bytes`, `host_shmem_bytes` at every point.
These are **host-wide diagnostics**, not reliable attribution to the backing
filesystem or daemon. They include unrelated activity and kernel/backing cache;
they neither consume the daemon RSS allowance nor excuse its growth. No bound
on kernel page/dentry/inode caches or total system memory is established here.
Missing diagnostics are still incomplete required evidence. Do not subtract
host cache changes from RSS to manufacture a plateau.

## Evaluator input, output, and focused proof

Pure stdlib evaluator: `reference/resources.py`. JSON input is one object:

- `schema_version: 1`, `contract_id: "fuse-resource-v1"`,
  `fixture_id: "resource-tree-v1"`, `profile_id: "daemon_exercising"`.
- `evidence_kind`: `"synthetic"` or `"candidate"`; nonempty `source_identity`,
  `build_identity`, `host_identity`; `correctness_pass: true`.
- `counter_sources`: an object keyed by **every** metric above plus the three
  host diagnostics. Each value is `{"available": true, "source": "hook/path and version"}`.
  Missing/unavailable instrumentation cannot be represented as a measured zero.
- `baseline`: three flat sample objects. Each has `t_ms` and **every** memory,
  resource, cumulative and diagnostic field specified in the JSON; no extra sample
  fields. Never omit counters or impute unavailable ones.
- `cycles`: exactly 15 objects with `index` (1-based), `kind` (`warmup` for 1–3,
  `measured` for 4–15), `work_completed` (exact JSON `work_per_cycle` object),
  `work_end_ms`, `work` (sample array), `drain` (sample array). Work's last point
  and drain's first point both have timestamp `work_end_ms`.

Additional top-level provenance may be retained but cannot override policy.
`tests/test_resources.py:synthetic_receipt` is an executable example of this
schema, **not a measurement fixture to submit as candidate evidence**.

From repository root (build machine; no compiler, mount, or broad suite needed):

```sh
(cd workloads/fuse-filesystem && PYTHONPATH=. python3 -m unittest discover -s tests -p 'test_resources.py')
python3 workloads/fuse-filesystem/reference/resources.py /path/to/receipt.json
```

Exit/status: **0 / `pass`** only for complete supplied evidence with no bound
violations; **1 / `failed_bounds`** for observed violations; **2 /
`incomplete_evidence`** for missing, invalid or insufficient evidence without an
observed violation. Output keeps separate `violations` and `incomplete` lists,
`evidence_complete`, `resource_bounds_passed`, and exact plateau intermediates.
A known violation takes precedence even if other evidence is incomplete; both
lists remain visible. Neither synthetic nor user-labeled candidate input is
authenticated by this pure checker. A pass describes supplied records only,
not mounted correctness, full performance, persistence or system-memory acceptance.

## Instrumentation handoff — currently missing

Source inspection, not execution evidence:

- `adapter/fuse.c` prints `FUSE_SPIKE_STATS requests handles conversations` only
  after the session loop/unmount, using bridge getters. `run.py` requires requests
  > 0 and zero handles/conversations for the tiny smoke. These are not baseline,
  cycle, timestamp, peak or deadline samples.
- Native `live_handles()` counts its backing `File` table; it is not a general
  logical file-handle/inode lifecycle inventory. Live conversations have an ABI
  getter; the request counter is cumulative. None is currently sampled as a
  coherent timestamped resource snapshot during work/drain.
- No inode/lookup inventory: `forget` currently discards `ino` and `nlookup` and
  sends a generic request. Root/file inode numbers are fabricated. No meaningful
  pin, unlinked-open or cache eviction accounting exists.
- Directory operations/handles, namespace mutations and their resource hooks are
  absent (see `semantics.md`). Do not fill their counters with zeros to accept an
  unsupported workload.
- No exported live native/serving worker count or joined-worker completion hook;
  native effects spawn threads. No `/proc` descriptor/thread/RSS/high-water/cache
  sampler, descendant inventory, baseline capture, 100 ms schedule or drain
  deadline/confirmation implementation exists.
- No implementation of this seeded stress generator, phase barriers, raw sample
  receipt collection, or measured resource run exists. Mount options, workload
  correctness, source identities and real sampling need independent verification
  before candidate evidence can be evaluated.

Implement those hooks/sampler/generator in later engineering work. This blind
contract/evaluator change neither implements them nor turns existing smoke or
synthetic evidence into acceptance.
