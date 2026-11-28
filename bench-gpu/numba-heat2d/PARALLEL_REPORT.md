# Heat2d: secondary parallel CPU pass

This pass measures real CPU worker and partition execution separately from the serial generated-Rust comparison. It does not replace or aggregate with the serial AOT results.

Faber uses the **release-built Faber CLI** and its **interpreted device-MIR CPU engine**. Numba uses its compiled parallel CPU engine. The current local/private cluster worker also uses the MIR CPU engine; the word native in its worker ABI is not proof of machine-code kernels.

All captured power states were **AC**. These runs remain exploratory: no reserved quiet-host window. Thread budgets and observed compute-worker Utility QoS match; coordinator roles and scheduling are not claimed identical.

| CPU workers | Faber logical partitions | Faber warm median ms | Numba warm median ms | Faber relative to its 1-worker baseline |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 6210.232 | 0.982375 | 1.000× |
| 2 | 1 | 4895.194 | 0.618084 | 1.269× |
| 4 | 1 | 2420.469 | 0.543771 | 2.566× |
| 8 | 1 | 4066.081 | 1.283459 | 1.527× |
| 4 | 2 | 4542.278 | 0.759625 | 1.367× |
| 4 | 4 | 4593.118 | 0.845541 | 1.352× |

The four-worker, one-partition Faber configuration was the fastest tested, at roughly 2.6× its one-worker time-to-result throughput. Eight workers and additional partitions did not help in these windows. Numba also favored four workers in this bounded search. Baseline timing varied between adjacent batches, so these are observations, not a causal attribution of overhead to one scheduler component.

The absolute device-MIR results are seconds rather than the milliseconds of the serial release-AOT application. This identifies a different execution-engine cost; it does not establish a general Faber language performance ratio. Native compiled CPU kernel execution would be a separate implementation task, not a new syntax feature assumed to exist.

## Coverage and measurement boundary

Each resource row has two fresh processes per engine and two warm calls per process, plus one cold call. All 72 complete cold/warm outputs in the six large-grid rows were independently checked. Additional medium and smoke paired runs at four workers/two partitions checked another 24 full outputs. Eight release edge-case proofs and six separate runtime-budget diagnostics establish output, worker, partition and observed Faber Utility QoS facts outside timed runs.

Every solve includes allocation/reset/initialization, every timestep and exact i64 sum, synchronization/readback, and complete final-result materialization. Printing and output checking are outside timers. Numba QoS probe JIT/pool preparation is outside the first complete-call timer and separately recorded; production-solver JIT remains in that cold call. Warm calls use the initialized pools.

Faber runtime diagnostics report the requested worker counts and partition ranges, plus `macos-qos=17,relative=0` for each worker. Numba runs an untimed per-thread probe, explicitly sets Utility and queries every native pthread afterward; missing workers or mismatched QoS fail the run. `--qos default` is an explicitly unmatched reference, not the setting used in this table.

## Decomposition and cluster limits

The kernels express rank-two lanes. CPU partitions divide contiguous workgroup ranges over one shared-store worker pool; partitions do not multiply threads. This is the tested shared logical-partition/slab-like decomposition, not physical multi-host distribution.

A fresh in-process private topology with two endpoints, two threads each and two private stores was attempted separately. It was refused before kernel work with `E_DEVICE_UNSUPPORTED: kernel has no verified private-partition execution plan`. The refusal and exact topology helper are retained; no cluster performance or correctness pass is claimed for it. A fixed-shape 9×13 rank-one package passes release checks and direct CPU oracle cases at 0/3/4 steps. Its private initialization passes the full oracle and completes 59/58 lanes across both partitions. At three steps the private route refuses buffer reuse with incompatible private layout facts; four private steps were not attempted. This is an actual runtime refusal, not a passing full cluster solve. Failed generic prototypes are preserved separately and are not evidence that rank-one kernels are impossible. No socket workers, remote machines or physical multi-host runs were used.

## Reproduction

```sh
cargo build --release --locked -p faber
bench-gpu/numba-heat2d/baseline/setup.sh
target/heat2d/venv/bin/python bench-gpu/numba-heat2d/parallel_benchmark.py --size large --threads 4 --partitions 1
target/heat2d/venv/bin/python bench-gpu/numba-heat2d/parallel_cluster.py
```

Omit `--threads/--partitions` to run the fixed six-cell sweep, or select a cell to keep command durations small. The driver requires target/release/faber and never silently uses the debug CLI. It records interpreter engine identity, executable/source hashes, counts, actual Numba metadata, power/load, cold/warm distributions and process RSS. Stats diagnostics are outside the timed runs.

The release CLI was built in measured stages: foundation 15.278 s and product 68.815 s. Immutable data and diagnostic receipts are under `receipts/parallel-secondary/`. Serial reports and results remain unchanged.
