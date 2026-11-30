# `05-gemv` Metal Benchmark Audit Notes

**Date:** 2026-11-29  
**Host:** Apple M5 Max (128 GB unified memory, ~614 GB/s theoretical DRAM bandwidth), `AC Power`, `powermode 2`  
**Compiler:** `faberlang/radix` `27aea32cdb` (release build; runtime-shaped GEMV lowering landed in `faberlang/radix#5753` / `#5736`)  
**Baselines:** `mlx 0.32.4`, `torch 2.8.0` (MPS), `numpy 2.5.4`

## Summary

The `medium` and `large` ratios against `mlx_idiomatic.py` measure two different physical regimes and should not be conflated:

- **`medium` (`960×960`, 2,000 reps) — dispatch/submission bound (NOT a 3.9× kernel win):** `W` is 3.69 MB (L2/SLC cache-resident). `twin/mlx_idiomatic.py` calls `mx.async_eval(y)` inside the 2,000-step Python loop, paying ~11.5 µs/rep of Python + MLX graph-flush overhead (`28.75–29.05 ms`). Batching 20 ops per `mx.async_eval` drops MLX to **6.15 ms** (~1,199 GB/s), which is ~17% faster than Faber's **7.45 ms** (~990 GB/s). The `0.26×` ratio is a genuine host-submission/low-overhead-loop advantage over idiomatic Python MLX, not a 3.9× faster Metal shader.
- **`large` (`49,152×960`, 200 reps) — DRAM bandwidth bound (genuinely faster than MLX and MPS):** `W` is 188.74 MB per rep (`37.75 GB` total across 200 reps), blowing past cache. Faber Metal sustains **581 GB/s** (**~95%** of M5 Max peak DRAM bandwidth), beating both batched MLX (**538 GB/s**, ~8% slower) and PyTorch MPS (**527 GB/s**, ~10% slower).

## 1. Linear Rep-Scaling Check (No Elided Dispatches)

Verified directly via `faber run --device metal bench-gpu/05-gemv/faber/gemv`:

### `large` (`m=49152, k=960`, 188.74 MB/rep)

| Reps | Timed windows (`window_ns`) | Median | Scaling vs 100 reps |
| ---: | --- | ---: | ---: |
| 100 | `33.97 ms`, `33.81 ms`, `33.41 ms` | 33.81 ms | 1.00× |
| 200 | `64.65 ms`, `65.09 ms`, `65.18 ms` | 65.09 ms | 1.93× |
| 400 | `129.72 ms`, `130.37 ms`, `131.49 ms` | 130.37 ms | 3.86× |

### `medium` (`m=960, k=960`, 3.69 MB/rep)

| Reps | Timed windows (`window_ns`) | Median | Scaling vs 1,000 reps |
| ---: | --- | ---: | ---: |
| 1,000 | `4.06 ms`, `3.68 ms`, `4.10 ms` | 4.06 ms | 1.00× |
| 2,000 | `6.93 ms`, `7.55 ms`, `6.82 ms` | 6.93 ms | 1.71× (1.92× vs 3.68 ms) |
| 4,000 | `13.57 ms`, `14.05 ms`, `13.49 ms` | 13.57 ms | 3.34× (3.69× vs 3.68 ms) |

## 2. Harness vs Batched MLX Comparison

### `medium` (`960×960 × 2,000`, 7.37 GB total read, L2/SLC cache-resident)

| Implementation | Time | Effective BW | Ratio vs Faber | Notes |
| --- | ---: | ---: | ---: | --- |
| MLX batched (`async_eval` every 20 ops) | 6.15 ms | 1,199 GB/s | 0.83× | Removes per-step Python `async_eval` overhead |
| **Faber Metal** (`do device`, `.gemv_aligned`) | **7.45 ms** | **990 GB/s** | **1.00×** | Native Rust command-buffer encoding, in-place `y` |
| MLX idiomatic (`twin/mlx_idiomatic.py`) | 28.75 ms | 256 GB/s | 3.86× | `mx.async_eval(y)` every step (~11.5 µs/step host overhead) |
| PyTorch MPS (`twin/torch_mps.py`) | 66.58 ms | 111 GB/s | 8.94× | ~30 µs/step MPS dispatch overhead |

### `large` (`49,152×960 × 200`, 37.75 GB total read, DRAM-bandwidth-bound)

| Implementation | Time | Effective DRAM BW | % of ~614 GB/s peak | Oracle |
| --- | ---: | ---: | ---: | :---: |
| **Faber Metal** (`.gemv_aligned`) | **64.98 ms** | **581 GB/s** | **~95%** | PASS |
| MLX batched (`async_eval` every 20 ops) | 70.18 ms | 538 GB/s | ~88% | — |
| PyTorch MPS (`twin/torch_mps.py`) | 71.62 ms | 527 GB/s | ~86% | PASS |
| MLX idiomatic (`twin/mlx_idiomatic.py`) | 76.90 ms | 491 GB/s | ~80% | PASS |

### `smoke` (`531×407 × 1`, ragged `K % 4 != 0` fallback `.gemv`)

- Faber Metal: **0.249 ms** (**0.76×** MLX `0.327 ms`, **0.70×** PyTorch MPS `0.357 ms`), oracle **PASS**.
- Faber CPU (`--device cpu`): matches Metal's sentinel bit-for-bit (`2.34375`).

## 3. Why Faber Matches/Beats MLX on DRAM-Bound `f32` GEMV

Unlike `04-gemm` (compute-bound, where MLX's hand-tuned `simdgroup_matrix` schedule beats Faber 3.05× on `large`), `f32` GEMV has an arithmetic intensity of 0.5 FLOP/byte and is purely memory-bandwidth-bound:

1. KIR's `.gemv_aligned` class (selected at launch via `round_down(K, 4) == K`) emits a single-stage, zero-barrier, zero-shared-memory kernel (4 rows per 128-lane workgroup, 1 SIMD group per row) using coalesced 128-bit `packed_float4` loads on `W` with the 3.84 KB `x` vector cached in L1/constant cache.
2. Faber's `do device` loop reuses a single pre-allocated output buffer `y` across all 200 reps with no per-rep allocation or graph-node construction, whereas `w @ x` in MLX allocates a fresh 196 KB output buffer and builds/evaluates a graph node on each rep.
