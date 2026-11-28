# Heat2d parallel execution modes

**Status:** CPU-device route discovery, with one bounded in-process private
cluster correctness smoke. No performance benchmark was run.

## Execution identity

There are three different CPU routes in this checkout. Their names are easy to
confuse, so receipts must name the engine actually used.

| Route | What executes | Parallel budget |
| --- | --- | --- |
| Existing heat2d packages (`faber`, `faber-lanes`, `faber-flat`, and related variants) | Generated Rust package executable. `faber-lanes` uses host lane loops and `TensorLoopAccess`; those loops are not device kernels. The existing host-lane measurements are serial. | No `faber run --threads` effect on the generated executable. |
| `faber run --device cpu` | The release or debug **Faber CLI** runs device-form MIR through `CpuLaneEngine` and the MIR runner, chunk by chunk. The CPU image token is not machine code. `CpuRuntime::compile` resolves entry callbacks and caches them by module key. | One persistent CPU worker pool with `--threads N`; CPU partitions share that pool and one store. |
| `faber run --cluster ... --device cpu` | A native Faber worker process or in-process local worker owns private CPU stores and receives the portable CPU image. It still resolves and interprets device MIR through `CpuLaneEngine`; “native worker” describes the worker executable/runtime, not native-compiled kernels. | Cluster topology assigns threads to partitions. The CLI `--threads` and `--partitions` must equal the topology totals. |
| Generated Rust release executable | Separately built generated Rust from `faber build` / the performance harness. This is native code, but the current control is single-threaded and is not a CPU-device or cluster run. | One thread in the existing kernel-clusters comparison. |

The distinguishing implementation evidence is in
[`cpu_engine.rs`](../../crates/faber/src/package/device/cpu_engine.rs:1),
[`runtime.rs`](../../crates/radix-device-cpu/src/runtime.rs:644),
[`worker.rs`](../../crates/faber/src/package/cluster/worker.rs:439), and
[`native.rs`](../../crates/radix-device-cpu/src/native.rs:1). The worker calls
`runtime.compile` on the imported CPU image; `CpuLaneEngine` resolves that image
to device-form MIR callbacks. The separate native chunk ABI documents a future
callable-JIT executor, not a wired machine-code kernel path.

Build the product CLI in release mode before using any device route:

```sh
cargo build --release -p faber
```

The same `target/release/faber` executable starts any `spawn_local` worker, so
both coordinator and children use the same release build. Release mode reduces
host-side interpreter/runtime overhead; it does not turn CPU device MIR into
generated Rust. Record the CLI build identity separately from generated Rust
artifact identity.

## What the current heat2d packages exercise

The scalar and host-lane packages remain generated-Rust routes. A separate
package, `faber-parallel/`, now declares `@kernel` initialization, update, and
reduction functions. Its source implements this heat2d contract. The receipt
`target/heat2d/parallel-package/cpu-worker-verification.json` records full-output
matches at one and four workers with two partitions. It reports CPU device MIR
execution, not generated native Rust, and collected no timings.

The established `benchmark.py` variant table still has no CPU-device or cluster
route. `parallel_benchmark.py` supplies a separate direct CPU-device driver;
it does not exercise a private cluster. The Numba parallel implementation exists in
[`parallel.py`](baseline/parallel.py) and
[`parallel_worker.py`](baseline/parallel_worker.py),
and the secondary driver has completed the six-cell large-grid matrix plus
medium/smoke comparisons with complete outputs and observed worker QoS. The
original exploratory proof receipt above used the debug CLI; retained parent
release proofs and measured release identities are in receipts/parallel-secondary/.

The kernel-clusters exemplar is useful as a route recipe, but its one-dimensional
recurrence is different: `(left + 2*center + right) / 4`, not this scenario's
two-dimensional four-neighbor `floor(sum / 4)`. It cannot serve as heat2d
contract evidence.

## Worker and partition mapping

For a direct CPU-device run, `--threads N` is the total worker count. The
`--partitions P` value divides each launch into `P` contiguous logical ranges;
it does not multiply the worker budget. The CPU runtime targets at most four
chunks per worker and schedules them over its one pool. Increasing `P` changes
range boundaries and scheduling overhead, not thread count or memory copies.

For a private cluster, every configured partition has its own thread count and
memory budget. The CLI checks that the sum of partition threads equals
`--threads`, and the number of partition records equals `--partitions`. A
cluster with two workers, one partition per worker, and two threads per
partition has total budget four. This differs from one shared CPU pool with
four threads: the cluster has two private stores and worker endpoints.

Private lane partitions own contiguous ranges. The runtime exchanges the
compiler-proven read halo, overlaps interior work with halo transfer, then runs
the boundary ranges. For a flattened row-major heat2d kernel, the widest
neighbor offset would be the row width, so the expected halo radius is that
width if the compiler admits and records those offsets. This is an inference
from the current range planner. The heat2d kernel form and its width-dependent
read proof have not been compiled or admitted here; do not assume this proof is
available.

## Bounded CPU matrix

Keep the search small. First compare worker budgets with one partition, then
hold the budget at four while changing partition count.

| Total CPU threads | Partitions | Purpose |
| ---: | ---: | --- |
| 1 | 1 | Serial device-MIR baseline |
| 2 | 1 | Two-worker scaling point |
| 4 | 1, 2, 4 | Worker scaling and partition overhead at a fixed budget |
| 8 | 1 | Upper bounded scaling point |
| 4 | 2 endpoints | Optional same-host, two-worker loopback cluster; two threads per worker |

For every competitor, keep the same total compute-thread budget in the paired
cell. In particular, use `NUMBA_NUM_THREADS=N` for Numba's parallel baseline.
The existing Numba worker requires that variable and checks the observed pool
size. Do not expand this into the full threads-by-partitions Cartesian product.

## Per-step sum and synchronization

Each timestep depends on the previous field, so the next update cannot start
until the prior update is complete. In a kernel formulation, keep the update
and sum as explicit stages and materialize one exact sum before appending it.

The CPU engine source comment says reduction/scan follow-ups are no-ops because
the runner computes the whole operation in the first call. The current
heat2d CPU-device stats receipt instead reports six reduction workgroups plus a
combine stage for the tested 9×13 case. Treat that runtime receipt as observed
behavior and reconcile the source comment before drawing performance
conclusions. Each timestep still has a dependency barrier between update,
reduction, scalar observation, and the next update.

The private cluster code has a separate `SumI32` path: it requests one partial
from each owned partition, adds the partials in `i64`, then stores the result in
the `i32` destination. The requests are issued in partition order. The bounded
private-cluster smoke below was refused before kernel work, so this cluster
reduction path has not been proven for the heat2d package.

Zero-valued boundary cells make a full-field sum equal to the required
interior-only sum, provided every update writes all four edges back to zero.
Retain the exact integer checker for every intermediate sum and final cell.

## Commands and topology shapes

The current direct CPU-device candidate runs with the release CLI and an explicit
worker/partition budget:

```sh
XDG_CACHE_HOME=target/heat2d/cache target/release/faber run \
  --device cpu --threads 4 --partitions 2 \
  bench-gpu/numba-heat2d/faber-parallel -- 9 13 3
```

Run the same package with `(threads, partitions)` equal to `(1,1)`, `(2,1)`,
`(4,1)`, `(4,2)`, `(4,4)`, and `(8,1)`. The WIP direct-device receipt covers
`(1,2)` and `(4,2)` for correctness; `parallel_benchmark.py` is the separate
driver for the fixed-budget timing matrix.

The private in-process topology smoke is generated and invoked by:

```sh
python3 bench-gpu/numba-heat2d/parallel_cluster.py
```

It creates a fresh topology under
`target/heat2d/parallel-private-cluster-smoke/`: `local: true`,
`spawn_local: false`, two private endpoints, one partition per endpoint, and
two threads per partition. The test-certificate fixture files only satisfy the
identity fields validated by the config reader; this route does not open TLS,
bind sockets, or spawn worker processes. Stats and full output remain under the
same target directory. The run admitted `2 worker endpoints / 2 partitions / 4
CPU workers`, then refused the heat2d rank-two kernel with
`E_DEVICE_UNSUPPORTED: kernel has no verified private-partition execution
plan`. It is an admission-failure receipt, not a cluster correctness pass.

A loopback subprocess topology would instead need:

| Field | Two-worker, four-thread value |
| --- | --- |
| top-level `local` | `false` |
| top-level `spawn_local` | `true` |
| workers | 2 worker records |
| worker endpoints | Distinct `127.0.0.1:<free-port>` addresses |
| partition rows | Worker 1: `{id: 0, threads: 2, budget_bytes: positive}`; worker 2: `{id: 1, threads: 2, budget_bytes: positive}` |
| identities | Fresh job/session/incarnation IDs, matching membership, and valid coordinator/worker TLS identity files |
| CLI counts | `--threads 4 --partitions 2` |

That route would start transient worker children and reap them at run close, but
it remains deferred. The existing kernel-clusters harness generates and
receipt-checks only its fixed `faber-three-by-two` shape (three processes, six
partitions, 18 threads); it does not provide a two-worker, four-thread route.
Keep process/loopback cluster evidence separate from the in-process smoke.

`local: true` uses `LocalClient` over private stores. It is a useful placement
comparison, but it does not exercise socket transport or worker-process
cleanup. A direct CLI run has no whole-run deadline; the local smoke wrapper
applies a 90-second subprocess timeout.

These exact existing side-study commands show the CLI wiring, but run the
different 1D diffusion workload and are not heat2d proof:

```sh
./scripta/kernel-clusters-bench/bench verify --implementation faber-cpu-6 \
  --size oracle --faber target/release/faber
./scripta/kernel-clusters-bench/bench verify --implementation faber-three-by-two \
  --size oracle --faber target/release/faber --cluster-config <valid-three-worker-topology.json>
```

The `faber-three-by-two` helper refreshes IDs and loopback ports, sets
`spawn_local = true`, and runs the release CLI under a process-group timeout.
It starts and reaps worker children during preparation. The shipped recipe and
topology acceptance remain tied to its fixed three-by-two, 18-thread route.

## Scheduling fairness

The CPU worker pool applies reduced priority on each actual worker thread:
Utility QoS on macOS and `nice + 10` on Linux. The runtime records the observed
priority per worker, so retain that receipt. This applies to direct CPU runs
and to CPU worker runtimes in a cluster.

`baseline/parallel_worker.py` now sets and verifies Utility QoS on every actual
Numba compute thread through `parallel_priority.py`, using an untimed Numba
prange probe and native pthread queries. Requested and observed policies,
thread IDs, and preparation time are recorded. `--qos default` leaves policies
unchanged as an explicitly unmatched reference. Faber's coordinator and Numba's
main thread have different roles, so compute-thread matching does not establish
identical whole-process scheduling. Pool/probe preparation is outside call
timers; solver JIT remains in the first complete-call sample.

## Remaining scenario-only work

1. The direct CPU matrix and medium/smoke secondary comparisons are complete.
   Continue treating interpreted device MIR separately from generated Rust AOT.
2. Current private-cluster admission refuses the rank-two heat2d kernel with
   `kernel has no verified private-partition execution plan`. Keep the failure
   receipt and return for a separate compiler/runtime scope decision; do not
   bypass admission.
3. No loopback worker topology or multi-host claim is authorized or proven.
   Keep source changes inside `bench-gpu/numba-heat2d/**`; this note
   authorizes no compiler, runtime, backend, language, or shared harness
   expansion.

## Evidence read

- `bench-gpu/README.md`: workload equivalence, measurement, resource-budget,
  quiet-window and provenance rules.
- `bench-gpu/numba-heat2d/README.md`: the heat2d arithmetic contract, host
  lane candidate, current correctness boundaries, and unrun parallel work.
- `crates/faber/src/commands/run.rs`, `crates/faber/src/package/mir/mod.rs`,
  `crates/radix-device-cpu/src/{runtime.rs,pool.rs}`, and
  `crates/faber/src/package/device/cpu_engine.rs`: CPU CLI routing, pool and
  partition budgets, priority, and interpreter execution.
- `crates/faber/src/package/cluster/{client.rs,local.rs,worker.rs}` and
  `crates/faber/src/package/cluster/runtime/{admission.rs,launch.rs,lifecycle.rs}`:
  local/private vs spawned-worker placement, partitioned sums, halos, child
  cleanup, and worker receipts.
- `scripta/kernel-clusters-bench/README.md` and
  `scripta/kernel-clusters-bench/kbench/{faber_driver.py,kernels.py,priority.py}`:
  release CLI use, fixed topology shapes, Numba thread QoS control, and proof
  receipts. Its diffusion math remains a separate workload.


## Latest private-cluster probe

`faber-parallel-flat/` now contains an explicitly fixed 9×13 geometry, not a
claim of general-size support. It computes real values for arbitrary requested
step counts and rejects other geometries. It passes release checks and direct
CPU oracle cases for zero, three and four steps. Private zero-step initialization
passes the full field oracle and both partitions complete nonempty ranges
(59/58 lanes). At three steps the runtime refuses reuse with incompatible
private-layout facts. Four private steps were not attempted. No cluster timing
or complete heat-solve performance pass is claimed. The earlier failed generic
forms are preserved under `rejected/`, not silently treated as successes.
