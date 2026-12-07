# EXL3 Multi-GPU Owned-Slab Trellis Linear Projection (`exl3-trellis-slab`)

Single-source portable Faber implementation of an **EXL3 (`K=4`, `MUL1`) 4.000 bpw trellis-quantized linear projection** at frontier hidden width (**`K = 16,384`**), compiling unchanged to **CPU**, **Apple Metal**, and **NVIDIA CUDA/PTX** with single-flag multi-GPU scaling (`--partitions 1|2|4|8`).

- **Source:** [`main.fab`](main.fab)
- **Independent Python oracle:** [`reference.py`](reference.py)

---

## What It Demonstrates

1. **Exact EXL3 / QTIP procedural codebooks (`65,536` states each):**
   - Implements all three ExLlamaV3 procedural codebooks (`3INST`, `MCG`, `MUL1`) into native `tensor<u16, [65536]>` buffers and verifies their raw IEEE-754 `f16` bit-pattern FNV-1a digests on every run against [`reference.py`](reference.py).
   - `decode_mul1_f16` uses a SWAR 4-byte sum (`((lo + hi) * 65537) >> 16`) and exact `0x4B000000` FP32 bit-cast + FMA rounded to `f16` (`0/65,536` bit differences vs the reference bit formula).
2. **Exact 4.000 bpw 16-weight tail-biting row trellis + Kronecker block-128 FWHT:**
   - Pre-transforms the 16,384-element activation vector with a race-free two-pass Kronecker Walsh-Hadamard transform (`H_8 ⊗ H_16` across 128 blocks of 128).
   - Unpacks 16 overlapping 16-bit trellis states from 2 `u32` words (64 bits) with zero branching and zero warp divergence.
3. **Warp-coalesced 32-row super-tile layout (`align_rows = 32`):**
   - `partials` (`rows * 16` elements) groups lanes into 32-row super-tiles: `b = (row / 32) * 512 + kp * 32 + (row & 31)`. Every 32-thread warp shares the exact same Split-K slice `kp = (b / 32) & 15`, giving a **1× uniform L1 broadcast** on `x_had` instead of 16-way cache-line scattering.
   - `w_slab` (`rows * 2048` `u32`s = `8 KB/row`, up to `8.59 GB/layer` at `rows = 1,048,320`) interleaves each warp's 64 trellis blocks across the 32 warp lanes (`w_slab[warp * 4096 + blk * 64 + lid]` and `+ 32`), so every warp load reads **32 consecutive `u32` words (one exact 128-byte cache line)**.
   - Multi-layer scaling runs `layers` independent weight banks (`1..256`), from `33.6 MB` (`4096 × 1`) up to hundreds of gigabytes of 4-bit weights (`1,048,320 × layers`).
4. **Zero-readback verification (`mismatches 0`):**
   - Independently recomputes the full 16,384-element FWHT-128 activation on the host (NaN-safe) and verifies `23` seam rows per retained output bank (`y_first` for layer `0` and `y` for the final layer — `r = 0`, `r = rows - 1`, and `k * rows / 8 ± 1` for `k = 1..7`, giving `seam_checks 46` for `layers >= 2` and `23` for `layers == 1`) in `f64` without copying any weight slab back to the host. Exits non-zero on any mismatch.

---

## Running

CLI operands: `<n> <rows> <layers>`
- `n`: timed passes inside `do device`
- `rows`: output rows, must be a multiple of `256` in `[256, 1048320]` (`1,048,320` rows = `17.18B` 4-bit params = `8.59 GB` 4-bit / `34.35 GB` FP16-eq per layer)
- `layers`: number of independent weight banks in `[1, 256]`

```bash
# 1. Verify default contract against independent Python oracle
diff -u <(python3 inference/exl3-trellis-slab/reference.py --rows 4096 --layers 2) \
        <(faber run --device metal inference/exl3-trellis-slab/main.fab -- 2 4096 2)

# 2. CPU correctness smoke
faber run --device cpu inference/exl3-trellis-slab/main.fab -- 1 512 2

# 3. Single-GPU stress runs (Metal or CUDA)
faber run --device metal inference/exl3-trellis-slab/main.fab -- 4 262144 1
faber run --device cuda  inference/exl3-trellis-slab/main.fab -- 4 262144 3

# 4. Multi-GPU scaling (identical .fab source)
faber run --device cuda --partitions 8 --stats-file /tmp/stats.json \
      inference/exl3-trellis-slab/main.fab -- 12 1048320 8

# 5. Offline 8-partition planner audit & PTX emission
faber check --device cuda --partitions 8 inference/exl3-trellis-slab/main.fab
faber emit --target ptx-text inference/exl3-trellis-slab/main.fab
```

Measure steady-state per-pass latency by taking the slope of `device.gpu_busy_ns` (or `device.execution_ns`) across paired `--stats-file` runs (`n_lo` vs `n_hi`) to subtract compilation and weight-bank initialization.

---

## Measured Results (`mismatches = 0` across all runs)

### Current Warp-Coalesced Layout (`faber 1.32.0`, 2026-12-06)

Paired `device.gpu_busy_ns` delta runs (`n_lo` vs `n_hi`), exact IEEE-754 `f16` `MUL1` weights:

| Device | Config (`rows × layers`) | Params | 4-bit Weights | FP16-Equiv | `ms/pass` | Real BW | % Peak | FP16-Equiv BW |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **NVIDIA RTX 5070** (`SM 12.0`, `672 GB/s` GDDR7, CUDA) | `262,144 × 3` | `12.9B` | `6.45 GB` | `25.77 GB` | **`17.92 ms`** | **`359.7 GB/s`** | **`53.5%`** | **`1,438.1 GB/s`** |
| **NVIDIA RTX 5070** (`SM 12.0`, `672 GB/s` GDDR7, CUDA) | `524,288 × 1` | `8.6B` | `4.30 GB` | `17.18 GB` | **`11.82 ms`** | **`363.6 GB/s`** | **`54.1%`** | **`1,453.7 GB/s`** |
| **Apple M5 Max** (Metal, AC Power, `546 GB/s`) | `262,144 × 1` | `4.3B` | `2.15 GB` | `8.59 GB` | **`5.45 ms`** | **`394.2 GB/s`** | **`72.2%`** | **`1,576.9 GB/s`** |

- **Warp-coalescing + uniform-`K` speedup on RTX 5070:** **`3.22×–3.25×` faster** than the prior uncoalesced stride-128 layout (`57.73 ms` / `111.7 GB/s` → `17.92 ms` / `359.7 GB/s` on `262,144 × 3`; `38.46 ms` → `11.82 ms` on `524,288 × 1`).
- **Pure memory ceiling reference on the same RTX 5070** (synthetic `u32` XOR read kernel in Faber CUDA): **`611.6 GB/s` (`91.0%` of GDDR7)** for warp-coalesced stride-1 vs `246.1 GB/s` (`36.6%`) for stride-128 scalar.

### Earlier Large-Scale Baselines (Pre-Warp-Coalescing Layout)

Recorded prior to the warp-coalesced layout upgrade (and prior to 32-bit `mul.lo.u32` narrowing and zero-halo under-budget `owned-slab` promotion), kept here as historical multi-GB / multi-GPU reference points until re-measured:

#### Apple M5 Max Unified Memory Scale Sweep (Metal, AC Power, `powermode 2`, earlier `faber 1.32.0`)

| Config (`rows × layers`) | Params | 4-bit Weights | FP16-Equiv | `ms/pass` | Real BW | % Peak | FP16-Equiv BW |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `4,096 × 1` (`corpus-ramp` default) | `67M` | `33.6 MB` | `134.2 MB` | `0.114 ms` | `294.3 GB/s` | `54%` | `1,174.2 GB/s` |
| `262,144 × 1` | `4.3B` | `2.15 GB` | `8.59 GB` | `4.61 ms` | **`466.6 GB/s`** | **`85%`** | **`1,865.4 GB/s`** |
| `1,048,320 × 1` | `17.2B` | `8.59 GB` | `34.35 GB` | `23.95 ms` | `358.8 GB/s` | `66%` | `1,434.6 GB/s` |
| `1,048,320 × 4` | `68.7B` | `34.37 GB` | `137.4 GB` | `87.75 ms` | `391.7 GB/s` | `72%` | `1,565.9 GB/s` |
| `1,048,320 × 8` | **`137.4B`** | **`68.74 GB`** | **`274.8 GB`** | `194.41 ms` | `353.6 GB/s` | `65%` | `1,413.5 GB/s` |

#### 8× NVIDIA B300 SXM6 PC Strong-Scaling Baseline (`288.4 GB` HBM3e × 8 = `2.31 TB`, `NV18` NVLink 5, `SM 10.3`)

Paired `device.execution_ns` delta runs on the **pre-coalescing stride-128 layout** (see caveats below):

| Config (`rows × layers`) | `--partitions` | `ms/pass` | Real BW | FP16-Equiv BW | Scaling vs `P=1` | NVLink Peer/pass | Aggregate VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1,048,320 × 8` (`68.7 GB` / `137.4B` params) | `1` | `276.8 ms` | `248.3 GB/s` | `0.99 TB/s` | `1.00×` | `0 B` | `70.9 GB` |
| `1,048,320 × 8` (`68.7 GB` / `137.4B` params) | `2` | `132.1 ms` | `520.4 GB/s` | `2.08 TB/s` | `2.10×` | `0.57 GB` | `141.9 GB` |
| `1,048,320 × 8` (`68.7 GB` / `137.4B` params) | `4` | `73.9 ms` | `930.1 GB/s` | `3.72 TB/s` | `3.75×` | `1.71 GB` | `283.7 GB` |
| `1,048,320 × 8` (`68.7 GB` / `137.4B` params) | `8` | `58.9 ms` | **`1.17 TB/s`** | **`4.67 TB/s`** | `4.84×` | `3.99 GB` | `567.4 GB` |
| `1,048,320 × 20` (`171.8 GB` / `343.5B` params) | `8` | `142.4 ms` | **`1.21 TB/s`** | **`4.83 TB/s`** | — | `9.98 GB` | **`1.39 TB`** |

---

## Caveats & Known Limitations

1. **8× B300 baseline numbers are pre-optimization:**
   - The 8× B300 sweep above ran on the earlier uncoalesced stride-128 (`kp = b & 15`) layout before the `3.2×` warp-coalesced upgrade, before 32-bit `mul.lo.u32` PTX narrowing, and before zero-halo under-budget `owned-slab` promotion.
   - As a result, single-B300 throughput in that baseline (`248.3 GB/s`, ~3.1% of `8,000 GB/s` HBM3e) was bottlenecked by 16-way L1 `x_had` cache-line scattering and ~40 scalar INT32 ops/weight (64-bit emulated multiplies/masks), while `P=2..8` ran in replicated mode (`567.4 GB` / `1.39 TB` aggregate VRAM and `3.99–9.98 GB/pass` of NVLink `partials` sync). Re-benchmarking multi-GPU scaling with the warp-coalesced layout and updated compiler passes is pending.
2. **Compiler support required for warp-tiled multi-GPU `owned-slab`:**
   - Proving `(b / 32) * 4096 + bounded` (`w_slab`) and `(n / 32) * 512 + bounded` (`partials`) as zero-halo `owned-slab` windows with `align_rows = 32` requires a `faber` build with warp-tiled read-window analysis and under-budget zero-halo slab placement. Older builds fall back to `replica` placement under `--partitions N` while still gaining the full `3.2×` single-GPU CUDA speedup.
3. **Remaining compiler codegen headroom (CUDA PTX & Metal MSL):**
   - **CUDA PTX** (`faber emit --target ptx-text`): `exl3_owned_slab_part` compiles with `39` registers, `0 B` local spills, `100%` occupancy, `37× mul.lo.u32`, and `61× add.u32`, but still emits `72× and.b64` masks, per-iteration loop-invariant `lane` recomputation and `i32` overflow checks inside generic `unsafe` loops, and scalar `ld.global.f32` loads for `x_had`.
   - **Apple Metal MSL:** Newer `faber 1.32.0` builds currently run ~15% slower on M5 Max (`394–398 GB/s` vs `466.6 GB/s` on earlier `1.32.0`) due to 64-bit `long`/`ulong` integer widening on `u32` arithmetic and `noinline` fault-check helper calls emitted inside generic `unsafe` inner loops.
4. **Synthetic deterministic weights & single-tensor `i32` limit:**
   - Weights are synthesized on-device via a closed-form 32-bit hash (no external model checkpoints, zero PCIe weight upload/readback).
   - Each `w_slab` tensor stays within signed `i32` indexing (`rows <= 1,048,320` → `2,146,959,360` `u32` elements = `8.59 GB/layer`); larger total weight footprints scale via `<layers>` (`1..256`).
5. **Bit-exact `f16` codebook rounding vs hoisted `f32`:**
   - `decode_mul1_f16` rounds every decoded weight to exact IEEE-754 `f16` so outputs match the ExLlamaV3 `MUL1` codebook bit-for-bit. An experimental variant that hoists `MUL1_K_INV` and `MUL1_K_BIAS_32` out of the inner loop in `f32` reached `407.6 GB/s` (`60.7%` GDDR7 / `1.63 TB/s` FP16-eq) on RTX 5070 (~9% faster), but is not used here to preserve exact `f16` weight semantics.
6. **Row alignment:**
   - `rows` must be a multiple of `256` in `[256, 1048320]` so 8-way partition cuts always land on exact 32-row warp-tile boundaries.
