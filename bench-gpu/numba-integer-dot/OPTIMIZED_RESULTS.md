# Optimized backend results - 2026-11-01

The selected route is Faber's existing release Rust backend with the original fused program. Its exploratory warm median was 2.26x, 14.24x, and 14.66x faster than debug CLIF for smoke, medium, and large inputs. Rust remained 3.40x, 13.97x, and 15.74x slower than serial Numba, respectively. The host had no reserved quiet window, so these are not final performance claims.

## Warm call time

Each value is the median of 21 timed calls, followed by the minimum and maximum. A call includes the complete dot function and new output allocation; it excludes input parsing, compilation, warmup, printing, and correctness checks. Inputs stay resident.

| Size (batch x length) | Release Rust AOT | Debug CLIF | Serial Numba | CLIF / Rust | Rust / Numba |
| --- | ---: | ---: | ---: | ---: | ---: |
| Smoke (4 x 33) | 1.417 us (1.000-4.917) | 3.209 us (3.000-3.833) | 0.417 us (0.333-1.917) | 2.26x | 3.40x |
| Medium (16 x 8191) | 178.125 us (163.459-189.541) | 2.537 ms (2.414-2.579) | 12.750 us (11.750-21.208) | 14.24x | 13.97x |
| Large (64 x 131072) | 11.350 ms (10.984-11.664) | 166.427 ms (164.659-186.808) | 0.721 ms (0.707-0.747) | 14.66x | 15.74x |

The Numba column uses the baseline paired with the Rust case; the debug controls retain their own separately interleaved Numba samples in their receipts. Every output was checked against the independent exact-output oracle. The Numba baseline used serial `njit`, `fastmath` disabled, and one compute thread; its timing includes the Python dispatcher.

## Preparation, startup, and memory

The Rust application was compiled ahead of measurement, so AOT build time is excluded. Debug CLIF and Numba first-result runs include JIT compilation; their cold timings have different boundaries, so no cold ratios are reported. In the large case, median time to the first complete result in a separate zero-window process was 2.533 s for Rust AOT (2.378-2.727 s), 2.472 s for debug CLIF (2.391-2.513 s), and 0.286 s for Numba (0.286-0.290 s). These figures include process launch, input parsing, and output.

The largest recorded large-case peak RSS across each route's three warm and three first-result processes was 2,783,739,904 bytes for Rust AOT, 1,280,819,200 bytes for debug CLIF, and 146,243,584 bytes for Numba. For Numba, the memory figure is the maximum across both interleaved baseline sets; the startup figure uses the Rust-paired baseline. Peak RSS includes startup and parsing. Rust used about 2.17x the memory of debug CLIF and 19.0x the memory of Numba.

All 72 workload process executions were on AC power at both start and finish (144 AC snapshots). Every receipt classifies its results as exploratory because no quiet host window was reserved. Each case used three warm processes per competitor, seven timed windows per warm process, and three separate no-window first-result processes per competitor.

## Identity and scope

All six receipts use scenario source commit `c0e622147e45259801cf00b6afd9a30206210017`, integration commit `569b9ab67fbaa095af433147569dab876834342c`, and the same Faber source hash (`faber/src/main.fab`: `896d12377a117d0fb10b519afae99230379baddf77501eb074ae3b536e26bac1`). The release compiler SHA-256 is `ecccb33a64c2f581dde283210e999c9f99ce6f61ccaafe1d4052d920db87630e`; the Rust executable SHA-256 is `5805db3ca7c318a0d5696d6211be7ac81643db6b42e0381a8705435d1639b7c2`. The debug compiler SHA-256 is `0e61d338a88d6849143983ae4abd40088ec713374536d0dfbea17ff6d8952ac0`.

The final six-case replay passed 324 output vectors containing 9,072 integers, including 252 timed calls. No Faber source, compiler, runtime, or language change was made for this comparison. The bounded scalar rewrites were not selected; their evidence and the profile are in [PROFILING.md](PROFILING.md). The separate typed-host and CPU-kernel proposal is [issue #22](https://github.com/faberlang/radix/issues/22).

Per-case reports and receipts are archived under `evidence/2026-11-01-optimized/{rust,debug-clif}/{smoke,medium,large}/`, with the prepared build and profile evidence in sibling subdirectories.


Reproduce the primary path from this checkout root after setting up the pinned environment:

```sh
cargo build --release -p faber
target/performance/numba-integer-dot/venv/bin/python bench-gpu/numba-integer-dot/benchmark.py --size large
```

The benchmark automatically prepares a release Rust artifact and records that build separately. Repeat with `--size smoke` and `--size medium`. For the historical control, build `cargo build -p faber` and use `--backend clif-jit --compiler target/debug/faber`.

- Selected route: [smoke](evidence/2026-11-01-optimized/rust/smoke/report.md), [medium](evidence/2026-11-01-optimized/rust/medium/report.md), [large](evidence/2026-11-01-optimized/rust/large/report.md).
- Debug controls: [smoke](evidence/2026-11-01-optimized/debug-clif/smoke/report.md), [medium](evidence/2026-11-01-optimized/debug-clif/medium/report.md), [large](evidence/2026-11-01-optimized/debug-clif/large/report.md).

## Same-source replay - 2026-11-03

A fresh paired run of the original fused program used the same compiler and
scenario source for both sizes (checkout source `2bcaee9b69e788b2c3044497a956ce5c9c256569`,
release compiler SHA-256 `fca3d7ef71918ef6f41d13377e87e15537b5d70745b32db9cb35b13b9922237c`).
Each competitor ran three interleaved processes with seven timed windows apiece;
all 21 samples per competitor are retained without filtering. Every warmup and
timed result vector matched the independent arbitrary-precision oracle in full.

| Size | Faber median (min-max) | Numba median (min-max) | Faber / Numba | Change vs prior ratio | Power | 1-minute load across runs |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Medium (16 x 8191) | 173.250 us (166.750-188.250) | 12.625 us (11.417-13.333) | 13.72x | -8.1% vs 14.93x | AC throughout | 7.0464 down to 6.6421 |
| Large (64 x 131072) | 11.015 ms (10.463-11.843) | 692.083 us (685.750-730.417) | 15.92x | +4.0% vs 15.30x | AC throughout | 6.2949 down to 5.6377 |

Both runs are exploratory: no quiet host window was reserved. Each process's
power and load snapshots, complete timing samples, full-vector oracle, source
hashes, compiler identity and environment details are in the [medium receipt](evidence/2026-11-03-bounded-list/medium/receipt.json)
and [large receipt](evidence/2026-11-03-bounded-list/large/receipt.json), with
human-readable [medium report](evidence/2026-11-03-bounded-list/medium/report.md)
and [large report](evidence/2026-11-03-bounded-list/large/report.md). The
receipts mark every run valid and preserve every sample; they do not support a
final performance claim.
