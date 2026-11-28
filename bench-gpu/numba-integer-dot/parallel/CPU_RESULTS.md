# CPU parallel execution results

**Historical completed pass.** The newer integrated-source refresh is paused and incomplete; see [PAUSED.md](PAUSED.md).

This is the secondary CPU-device MIR pass for exact integer row dots. It is not the native Rust async-generator probe and does not replace the scenario's Rust application results. No language-wide score is computed.

## Selected receipts

I selected only receipts with source commit `8c585e96cf7458247c4a6b77af3ca6c8deaee2cb`, `summary.classification = exploratory`, and every process/output validation marked valid. The integrated source recorded by those receipts is `bb04f79810f4bbd450ec9a1f86850df9eee6cd0a`. Earlier source commits, partial probes, and invalid private-cluster runs are excluded from the timing tables.

The cells cover smoke (4×33), medium (16×8191), and large (64×131072), with shared CPU placement, one logical partition, and worker budgets 1, 2, 4, and 8. Smoke and medium use 3 fresh processes × 5 windows = 15 samples per competitor per cell. Large uses 2 fresh processes × 2 windows = 4 samples per competitor per cell. Two extra medium cells use 4 threads with 2 and 4 logical partitions, also 15 samples per competitor.

Every initial and warm output vector was checked in full against the arbitrary-precision oracle through the existing complete-output protocol helpers. The selected receipts contain 408 complete vectors and 7,104 checked integer outputs. All 152 before/after power snapshots report AC. Each snapshot retains host load, CPU, OS, thermal, memory, process, priority, and QoS metadata. The host was Apple M5 Max / macOS 27.0.1 arm64 with 18 logical CPUs. There was no reserved quiet-host window, so results remain exploratory.

Faber medians are for the **interpreted CPU-device MIR** route; Numba medians are for the native `prange` baseline. Values below are median warm interval in microseconds. Each interval covers complete scratch/output allocation, product work, grouped reduction, device synchronization/readback, and a fresh host result. Inputs are resident before warm windows; compilation and initial warmup are outside them.

| Size | CPU threads | Faber CPU-MIR median (µs) | Numba native `prange` median (µs) | Samples per competitor |
| --- | ---: | ---: | ---: | ---: |
| Smoke | 1 | 276.958 | 13.541 | 15 |
| Smoke | 2 | 275.458 | 17.541 | 15 |
| Smoke | 4 | 294.166 | 45.375 | 15 |
| Smoke | 8 | 345.666 | 95.625 | 15 |
| Medium | 1 | 160,410.875 | 27.833 | 15 |
| Medium | 2 | 145,265.625 | 27.791 | 15 |
| Medium | 4 | 94,814.750 | 39.000 | 15 |
| Medium | 8 | 88,084.834 | 81.167 | 15 |
| Large | 1 | 10,130,978.730 | 748.875 | 4 |
| Large | 2 | 9,005,767.792 | 387.021 | 4 |
| Large | 4 | 5,801,534.250 | 226.167 | 4 |
| Large | 8 | 5,205,116.333 | 264.104 | 4 |

Speedups below are within each implementation, relative to that implementation's one-thread median at the same size (`t1 median / tN median`). Values below 1 mean the higher thread budget was slower.

| Size | Faber t2 / t4 / t8 | Numba t2 / t4 / t8 |
| --- | --- | --- |
| Smoke | 1.005× / 0.942× / 0.801× | 0.772× / 0.298× / 0.142× |
| Medium | 1.104× / 1.692× / 1.821× | 1.002× / 0.714× / 0.343× |
| Large | 1.125× / 1.746× / 1.946× | 1.936× / 3.311× / 2.836× |

The large medians have only four samples per competitor and should be treated cautiously. Smoke has only four independent rows; its Numba `prange` pool can have more workers than row tasks. CPU pool sizes and worker priorities were verified, but the receipts do not show that every configured worker stayed busy.

### Medium partitions at four threads

| Logical partitions | Faber CPU-MIR median (µs) | Numba native `prange` median (µs) | Samples per competitor |
| --- | ---: | ---: | ---: |
| 1 | 94,814.750 | 39.000 | 15 |
| 2 | 88,040.541 | 35.750 | 15 |
| 4 | 88,768.375 | 35.458 | 15 |

The partition count divides workgroups into logical ranges over one shared CPU worker pool; it does not add CPU workers. The p2/p4 cells retain the same global four-thread budget. Their medians are observations, not a partition-speed claim.

## Execution and correctness limits

Faber's product lane kernel is workgroup-scheduled, but `sum_rows` is reported by the device checker as one sequential whole-call CPU worker. The CPU engine interprets device-form MIR; it does not execute these kernels as generated native Rust. Faber worker pools matched the requested counts and reported `macos-qos=17,relative=0` for every configured worker. Numba reported `parallel=true`, `fastmath=false`, matched `numba_threads_after_warmup` to the request, and `qos_matching.status=matched` in every selected run.

Private-local and private-process cluster smoke receipts are invalid before any useful numeric output. The cluster config opens, then a kernel is refused with `E_DEVICE_UNSUPPORTED: kernel has no verified private-partition execution plan`; this is tracked by [issue #25](https://github.com/faberlang/radix/issues/25). The matrix package's rank-two multiply lane and grouped i64 row reduction are outside the current private plan. The canonical dot's ungrouped i64 reduction is also outside the current private reducer, which admits only i32 source/destination sums. No private-cluster result is included above.

Logical row/workgroup chunks and CPU partitions are not storage slabs. A slab binding receives the typed runtime refusal `E_DEVICE_UNSUPPORTED` / `refusal=slab_buffer_in_launch` before any child call (`crates/radix-device-core/src/span_slab_test.rs::a_launch_that_binds_a_slab_is_refused_before_any_child_runs`).

The separate native async-generator row-slab probe has correctness checks only and no performance samples; it is not combined with these CPU-MIR measurements.

## Receipt locations

Raw receipts and transcripts remain under `target/performance/numba-integer-dot/parallel/runs/`. The parent closeout archive groups are `evidence/2026-11-01-parallel/shared/{smoke,medium,large}/tN-p1/`, `evidence/2026-11-01-parallel/partitions/medium-t4-p{2,4}/`, and `evidence/2026-11-01-parallel/blockers/{private-local,private-process}/`.
