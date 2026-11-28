# Secondary parallel exact-dot pass

This pass keeps the serial Rust/Numba evidence intact and examines existing
parallel execution surfaces without changing the language, compiler or runtime.
Inputs and required outputs are the same bounded int32 matrix/vector and exact
int64 row sums. Binary-directory transport (`shape.txt`, `a.i32`, `b.i32`) avoids
interpreting millions of text parses; its bytes are checked against the original
deterministic text fixture. File I/O and input preparation precede warm timing.

## Execution routes

- **Shared CPU device MIR:** product lanes execute through actual CPU worker
  pools at budgets 1/2/4/8. Grouped row reduction is a whole-call operation on
  one worker in the current interpreter engine. Each timed call includes new
  scratch/output tensors, dispatch, synchronization/readback and fresh host
  output materialization. This is an interpreted device route, not native Rust.
- **Shared logical partitions:** 1/2/4 partitions divide contiguous workgroups
  across the same CPU worker pool. Partitions do not multiply the worker budget.
- **Native row slabs:** existing `async generator` lowering emits Rust OS
  producer threads. The program pre-slices A by contiguous rows, starts all
  producers before consuming their one-list results, and includes fresh owned
  input copies, thread creation, completion waits and concatenation in timing.
  These source-level row slabs are ordinary lists, distinct from device-storage
  slab layouts. One extra async coordinator may busy-yield; producer count is
  source-verified, while native thread IDs/QoS are unobserved. Native-only scaling
  therefore makes no matched-priority ratio to the utility Numba baseline.
- **Private worker endpoints/processes:** the two-endpoint four-worker smoke
  topology opens, but this rank-two/grouped-int64 workload is refused before a
  useful result: no verified private-partition execution plan. Both local-store
  and separate-process attempts remain invalid, with no ratio. [Issue #25](https://github.com/faberlang/radix/issues/25)
  records the exact limitation and review proposal.
- **Owned device-storage slabs:** allocation/placement support is not evidence
  this kernel can bind one for execution. The current spanning-runtime test
  reports `slab_buffer_in_launch` before child execution. No slab launch is
  presented as a passing benchmark.

## Matched Numba baseline

`baseline.py` uses serial inner products and `prange` over independent rows,
with contiguous int32 inputs, explicit int64 multiplication/accumulation/output,
`fastmath=False`, and a requested Numba pool size. It records the actual pool,
threading layer and native worker identities in an untimed probe. For shared
CPU comparisons, both the Faber runtime and observed Numba compute threads
report macOS utility QoS 17 / relative priority 0. Small batches may expose fewer
useful tasks than the configured pool. Main/coordinator policies remain product
managed; there is no CPU affinity or reserved quiet-host claim.

## Commands

Use the existing pinned Python environment and release compiler from this checkout.

```sh
target/performance/numba-integer-dot/venv/bin/python bench-gpu/numba-integer-dot/parallel/bench.py --size medium --threads 4
target/performance/numba-integer-dot/venv/bin/python bench-gpu/numba-integer-dot/parallel/bench.py --size medium --threads 4 --partitions 2
target/performance/numba-integer-dot/venv/bin/python bench-gpu/numba-integer-dot/parallel/bench.py --size large --threads 4 --processes 2 --windows 2
# Native producer route: build medium or large, then use the printed artifact path.
target/performance/numba-integer-dot/venv/bin/python bench-gpu/numba-integer-dot/build-rust --package bench-gpu/numba-integer-dot/parallel/native/large
target/performance/numba-integer-dot/venv/bin/python bench-gpu/numba-integer-dot/parallel/native_scale.py --size large --workers 4 --executable <printed-artifact-path>
# Functional case crossing signed-int32 sum limits:
target/performance/numba-integer-dot/venv/bin/python bench-gpu/numba-integer-dot/parallel/wide_verify.py
PYTHONDONTWRITEBYTECODE=1 target/performance/numba-integer-dot/venv/bin/python -m unittest discover -s bench-gpu/numba-integer-dot/parallel -p '*_test.py'
```

CPU smoke/medium cells use three fresh processes per competitor and five warm
windows (15 samples each). Large cells use two fresh processes and two warm
windows (four samples each) because one interpreted solve takes seconds. Every
warmup and timed output vector is checked completely. Stats footer framing,
worker/partition/thread/image facts, utility priorities, successful launches,
actual Numba pool and QoS are validated. Timings come from program `SAMPLE`
intervals; diagnostic function times are not benchmark inputs. The Faber stats
flag is enabled and recorded. Process-wall and observed stdout-delivery times
are diagnostic; this secondary pass does not call them cold-start latency.

Each session records AC/battery state at both endpoints, CPU/load/RSS, source,
compiler, command, all samples and failures. Everything is exploratory because
there is no reserved quiet window. Slow results remain in the reports. Cluster
RSS, if a cluster route becomes executable, is coordinator-only unless separately
instrumented; no aggregate worker-memory claim is made.

[CPU_RESULTS.md](CPU_RESULTS.md) contains shared CPU scaling and partition results.
[cluster-diagnosis.md](cluster-diagnosis.md) explains the private-plan refusals.
[native-notes.md](native-notes.md) records native builds and functional checks;
native scaling results follow in their own report. Full raw data stays in the
worktree's ignored `target/performance/numba-integer-dot/parallel/` tree; compact
receipts, complete output transcripts and evidence are archived by closeout.
