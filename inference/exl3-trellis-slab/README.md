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
   - Under `--partitions P`, the compiler proves `w_slab`, `partials`, and `y` as zero-halo `owned-slab` tensors with `align_rows = 32`: each GPU holds exactly `1/P` of the weights and partials (`1.00×` aggregate VRAM) with `0 B/pass` of inter-GPU weight or partial traffic; only the 64 KB `x_had` activation vector is synchronized across partitions.
   - Multi-layer scaling runs `layers` independent weight banks (`1..256`), from `33.6 MB` (`4096 × 1`) up to hundreds of gigabytes of 4-bit weights (`1,048,320 × layers`).
4. **Zero-readback verification (`mismatches 0`):**
   - Independently recomputes the full 16,384-element FWHT-128 activation on the host (NaN-safe) and verifies `23` seam rows per retained output bank (`y_first` for layer `0` and `y` for the final layer — `r = 0`, `r = rows - 1`, and `k * rows / 8 ± 1` for `k = 1..7`, giving `seam_checks 46` for `layers >= 2` and `23` for `layers == 1`) in `f64` without copying any weight slab back to the host. Exits non-zero on any mismatch.

---

## Running

`exl3-trellis-slab` imports its EXL3 codebooks, block-128 FWHT, and owned-slab
Split-K kernels from `gradus:quant/exl3` ([`faberlang/gradus`](https://github.com/faberlang/gradus),
at or after PR #437). Check out `gradus` alongside `proof` (`../gradus/src`) or
pass `--library-home <parent-dir-of-gradus>`.

CLI operands: `<n> <rows> <layers>`
- `n`: timed passes inside `do device`
- `rows`: output rows, must be a multiple of `256` in `[256, 1048320]` (`1,048,320` rows = `17.18B` 4-bit params = `8.59 GB` 4-bit / `34.35 GB` FP16-eq per layer)
- `layers`: number of independent weight banks in `[1, 256]`

```bash
# 1. Verify default contract against independent Python oracle
diff -u <(python3 inference/exl3-trellis-slab/reference.py --rows 4096 --layers 2) \
        <(faber run --device metal --library-home .. inference/exl3-trellis-slab/main.fab -- 2 4096 2)

# 2. CPU correctness smoke
faber run --device cpu --library-home .. inference/exl3-trellis-slab/main.fab -- 1 512 2

# 3. Single-GPU stress runs (Metal or CUDA)
faber run --device metal --library-home .. inference/exl3-trellis-slab/main.fab -- 4 262144 1
faber run --device cuda  --library-home .. inference/exl3-trellis-slab/main.fab -- 4 262144 3

# 4. Multi-GPU scaling (identical .fab source)
faber run --device cuda --partitions 8 --library-home .. --stats-file /tmp/stats.json \
      inference/exl3-trellis-slab/main.fab -- 12 1048320 8

# 5. Offline 8-partition planner audit & PTX emission
faber check --device cuda --partitions 8 --library-home .. inference/exl3-trellis-slab/main.fab
faber emit --target ptx-text --library-home .. inference/exl3-trellis-slab/main.fab
```

**Measurement methodology:** Measure steady-state per-pass latency by taking the slope across paired `--stats-file` runs (`n_lo` vs `n_hi`, subtracting compilation, cold clock ramp, and one-time `init_trellis_slab` initialization):
- Single-device (`P = 1`): paired delta of timed-loop per-kernel hardware timestamps (`device.entries` for `fwht128_*`, `exl3_owned_slab_part`, and `exl3_owned_slab_combine`).
- Multi-GPU (`P ≥ 2`): paired delta of end-to-end `device.execution_ns`.
- Reported decode `tok/s` (`1000 / ms_per_pass`) is **projection-only batch=1 decode throughput** (excludes attention KV-cache, sampling, and host tokenization).

---

## Measured Cross-Hardware Ladder (`faber 1.32.0`, 2026-12-07)

All results below were measured on the **exact unchanged [`main.fab`](main.fab)** with exact IEEE-754 `f16` `MUL1` weights and **`mismatches = 0`** across every run.

### 1. Common Ladder Rung (`65,536 × 1` · `1.07B` params · `537 MB` 4-bit · `2.15 GB` FP16-eq, `P = 1`)

| Hardware | Backend | `ms/pass` | Decode `tok/s` (proj-only) | Real BW | FP16-Equiv BW |
| --- | --- | ---: | ---: | ---: | ---: |
| **Apple M1** (`8`-core GPU, `8 GB` unified) | Metal | `16.271 ms` | `61.5 tok/s` | `33.0 GB/s` | `132.0 GB/s` |
| **Apple M5 Max** (`32`-core GPU, `36 GB` unified, 2-unit avg) | Metal | `1.513 ms` | `661.1 tok/s` | `355.1 GB/s` | `1.42 TB/s` |
| **NVIDIA GeForce RTX 5070** (`48` SM, `12 GB` GDDR7) | CUDA | `1.490 ms` | `671.2 tok/s` | `360.6 GB/s` | `1.44 TB/s` |
| **NVIDIA A100-SXM4-80GB** (`80 GiB` HBM2e) | CUDA | `1.666 ms` | `600.2 tok/s` | `322.4 GB/s` | `1.29 TB/s` |
| **NVIDIA RTX PRO 4500 Blackwell** (`82` SM, `32 GB` GDDR7) | CUDA | `1.108 ms` | `902.5 tok/s` | `484.9 GB/s` | `1.94 TB/s` |
| **NVIDIA B300 SXM6 PC** (`275 GiB` HBM3e) | CUDA | **`0.667 ms`** | **`1,499.6 tok/s`** | **`805.6 GB/s`** | **`3.22 TB/s`** |

### 2. Single-Device Capacity Ladder (`P = 1`)

| Hardware | Config (`rows × layers`) | Params | 4-bit Weights | FP16-Equiv | `ms/pass` | Decode `tok/s` | Real BW | FP16-Equiv BW |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Apple M1** (`8`-core, `8 GB`, Metal) | `262,144 × 1` | `4.29B` | `2.15 GB` | `8.59 GB` | `63.963 ms` | `15.6 tok/s` | `33.6 GB/s` | `134.3 GB/s` |
| **Apple M5 Max** (`32`-core, `36 GB`, Metal, 2-unit avg) | `262,144 × 1` | `4.29B` | `2.15 GB` | `8.59 GB` | `5.818 ms` | `171.9 tok/s` | `369.3 GB/s` | `1.48 TB/s` |
| **Apple M5 Max** (`32`-core, `36 GB`, Metal, 2-unit avg) | `262,144 × 2` | `8.59B` | `4.30 GB` | `17.18 GB` | `12.018 ms` | `83.2 tok/s` | `357.6 GB/s` | `1.43 TB/s` |
| **Apple M5 Max** (`32`-core, `36 GB`, Metal, 2-unit avg) | `1,048,320 × 1` | `17.18B` | `8.59 GB` | `34.35 GB` | `23.379 ms` | `42.8 tok/s` | `367.5 GB/s` | `1.47 TB/s` |
| **Apple M5 Max** (`32`-core, `36 GB`, Metal, 2-unit avg) | `1,048,320 × 2` | `34.35B` | `17.18 GB` | `68.70 GB` | `46.651 ms` | `21.4 tok/s` | `368.4 GB/s` | `1.47 TB/s` |
| **NVIDIA RTX 5070** (`12 GB` GDDR7, CUDA) | `262,144 × 1` | `4.29B` | `2.15 GB` | `8.59 GB` | `5.911 ms` | `169.2 tok/s` | `363.5 GB/s` | `1.45 TB/s` |
| **NVIDIA RTX 5070** (`12 GB` GDDR7, CUDA) | `262,144 × 2` | `8.59B` | `4.30 GB` | `17.18 GB` | `11.897 ms` | `84.1 tok/s` | `361.2 GB/s` | `1.44 TB/s` |
| **NVIDIA RTX 5070** (`12 GB` GDDR7, CUDA) | `524,288 × 1` | `8.59B` | `4.30 GB` | `17.18 GB` | `11.880 ms` | `84.2 tok/s` | `361.7 GB/s` | `1.45 TB/s` |
| **NVIDIA RTX 5070** (`12 GB` GDDR7, CUDA) | `262,144 × 3` | `12.88B` | `6.45 GB` | `25.77 GB` | `17.900 ms` | `55.9 tok/s` | `360.1 GB/s` | `1.44 TB/s` |
| **NVIDIA RTX 5070** (`12 GB` GDDR7, CUDA) | `262,144 × 4` | `17.18B` | `8.59 GB` | `34.35 GB` | `23.931 ms` | `41.8 tok/s` | `359.1 GB/s` | `1.44 TB/s` |
| **NVIDIA RTX PRO 4500 Blackwell** (`32 GB` GDDR7, CUDA) | `262,144 × 2` | `8.59B` | `4.30 GB` | `17.18 GB` | `8.945 ms` | `111.8 tok/s` | `480.4 GB/s` | `1.92 TB/s` |
| **NVIDIA RTX PRO 4500 Blackwell** (`32 GB` GDDR7, CUDA) | `262,144 × 4` | `17.18B` | `8.59 GB` | `34.35 GB` | `19.153 ms` | `52.2 tok/s` | `448.7 GB/s` | `1.79 TB/s` |
| **NVIDIA A100-SXM4-80GB** (`80 GiB` HBM2e, CUDA) | `262,144 × 4` | `17.18B` | `8.59 GB` | `34.35 GB` | `21.152 ms` | `47.3 tok/s` | `406.3 GB/s` | `1.62 TB/s` |
| **NVIDIA A100-SXM4-80GB** (`80 GiB` HBM2e, CUDA) | `1,048,320 × 4` | `68.70B` | `34.37 GB` | `137.4 GB` | `82.249 ms` | `12.2 tok/s` | `417.9 GB/s` | `1.67 TB/s` |
| **NVIDIA B300 SXM6 PC** (`275 GiB` HBM3e, CUDA) | `1,048,320 × 4` | `68.70B` | `34.37 GB` | `137.4 GB` | `39.107 ms` | `25.6 tok/s` | **`878.8 GB/s`** | **`3.51 TB/s`** |
| **NVIDIA B300 SXM6 PC** (`275 GiB` HBM3e, CUDA) | `1,048,320 × 8` | `137.41B` | `68.74 GB` | `274.8 GB` | `78.261 ms` | `12.8 tok/s` | **`878.3 GB/s`** | **`3.51 TB/s`** |

- **Warp-coalescing + uniform-`K` speedup on RTX 5070:** **`3.22×–3.25×` faster** than the prior uncoalesced stride-128 layout (`57.73 ms` / `111.7 GB/s` → `17.90 ms` / `360.1 GB/s` on `262,144 × 3`).
- **Pure memory ceiling reference on RTX 5070** (synthetic `u32` XOR read kernel in Faber CUDA): **`611.6 GB/s` (`91.0%` of `672 GB/s` GDDR7)** for warp-coalesced stride-1 vs `246.1 GB/s` (`36.6%`) for stride-128 scalar.

### 3. Multi-GPU Zero-Halo `owned-slab` Scaling & Single-GPU VRAM Overflow

#### 8× NVIDIA B300 SXM6 PC (`8 × 275 GiB` HBM3e, `NV18` NVLink 5, `SM 10.3`)

| Config (`rows × layers`) | Params / 4-bit Size | `--partitions` | `ms/pass` | Decode `tok/s` | Real BW | FP16-Equiv BW | Scaling vs `P=1` | NVLink Peer/pass | Aggregate VRAM (per-GPU) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1,048,320 × 4` (`68.7B`) | `34.37 GB` | `1` | `39.107 ms` | `25.6 tok/s` | `878.8 GB/s` | `3.51 TB/s` | `1.00×` | `0 B` | `36.58 GB` |
| `1,048,320 × 4` (`68.7B`) | `34.37 GB` | `8` | `6.800 ms` | **`147.1 tok/s`** | **`5.05 TB/s`** | **`20.21 TB/s`** | `5.75×` | `461.0 KB` | `36.59 GB` (`4.57 GB`) |
| `1,048,320 × 8` (`137.4B`) | `68.74 GB` | `1` | `78.261 ms` | `12.8 tok/s` | `878.3 GB/s` | `3.51 TB/s` | `1.00×` | `0 B` | `70.93 GB` |
| `1,048,320 × 8` (`137.4B`) | `68.74 GB` | `2` | `50.316 ms` | `19.9 tok/s` | `1.37 TB/s` | `5.46 TB/s` | `1.56×` | `66.1 KB` | `70.93 GB` (`35.47 GB`) |
| `1,048,320 × 8` (`137.4B`) | `68.74 GB` | `4` | `17.158 ms` | `58.3 tok/s` | `4.01 TB/s` | `16.02 TB/s` | `4.56×` | `198.3 KB` | `70.93 GB` (`17.73 GB`) |
| `1,048,320 × 8` (`137.4B`) | `68.74 GB` | `8` | **`12.595 ms`** | **`79.4 tok/s`** | **`5.46 TB/s`** | **`21.82 TB/s`** | **`6.21×`** | **`462.8 KB`** | **`70.94 GB` (`8.87 GB`)** |
| `1,048,320 × 20` (`343.5B`) | `171.84 GB` | `8` | `34.926 ms` | **`28.6 tok/s`** | **`4.92 TB/s`** | **`19.67 TB/s`** | — | `468.2 KB` | `173.99 GB` (`21.75 GB`) |
| `1,048,320 × 40` (**`687.0B` overflow**) | **`343.68 GB`** (`1.37 TB` FP16-eq) | `8` | **`54.232 ms`** | **`18.4 tok/s`** | **`6.34 TB/s`** | **`25.34 TB/s`** | **`7.21×`** | **`477.1 KB`** | **`345.75 GB` (`43.22 GB`)** |

- **Zero-halo `owned-slab` verification (`2× NVIDIA A100-SXM4-80GB`, `NV12` NVLink):**
  - Under-budget sharding verified at `4.30 GB` (`peak = 4.853 GB` at `P=1` vs `4.854 GB` = `2.43 GB/GPU` at `P=2`; `65.7 KB/pass` peer traffic; `0 B/pass` weight/partial sync; `mismatches = 0`).
  - **Single-GPU VRAM overflow (`> 80 GiB`):** `1,048,320 × 12` (**`206.1B` params / `103.10 GB` 4-bit / `412.4 GB` FP16-eq**) executed cleanly across `P = 2` (`52.64 GB/GPU`, `105.28 GB` aggregate, `66.4 KB/pass` peer traffic, `mismatches = 0`).
- **Single-B300 HBM3e overflow (`> 275 GiB`):** `1,048,320 × 40` (**`687.0B` params / `343.68 GB` 4-bit / `1.37 TB` FP16-eq**) executed cleanly across `P = 8` (`43.22 GB/GPU`, `345.75 GB` aggregate, **`6.34 TB/s`** real / **`25.34 TB/s`** FP16-eq, `7.21×` scaling over `P=1`, `mismatches = 0`).

### 4. Optimization Impact vs Pre-Coalescing `8× B300` Baseline (`137.4B` / `68.74 GB`, `P = 8`)

| Metric | Pre-Optimization (uncoalesced, replicated) | Current (warp-coalesced, zero-halo `owned-slab`) | Change |
| --- | ---: | ---: | ---: |
| Latency / Decode `tok/s` | `58.9 ms` (`17.0 tok/s`) | **`12.60 ms` (`79.4 tok/s`)** | **`4.68×` faster** |
| Real BW / FP16-Equiv BW | `1.17 TB/s` / `4.67 TB/s` | **`5.46 TB/s` / `21.82 TB/s`** | **`4.67×` higher** |
| NVLink peer traffic / pass | `3.99 GB/pass` | **`462.8 KB/pass`** (`0 B` weights/partials) | **`8,621×` less** |
| Aggregate VRAM (`P = 8`) | `567.4 GB` (`8.0×` replicated) | **`70.94 GB` (`8.87 GB/GPU`, `1.00×`)** | **`8.00×` less** |

*(Historical pre-coalescing single-device M5 Max `546 GB/s` 40-core reference from earlier `faber 1.32.0`: `4.3B` `4.61 ms` / `466.6 GB/s`, `68.7B` `87.75 ms` / `391.7 GB/s`, `137.4B` `194.41 ms` / `353.6 GB/s`.)*

---

## Caveats & Known Limitations

1. **INT32 trellis-decode ALU ceiling on high-bandwidth GPUs:**
   - Single-GPU throughput scales directly with SM / INT32 ALU count across the Blackwell family: RTX 5070 (`48` SM, `672 GB/s` GDDR7) sustains `361 GB/s`, RTX PRO 4500 Blackwell (`82` SM, `672 GB/s` GDDR7) reaches `485 GB/s`, and B300 SXM6 (`8,000 GB/s` HBM3e) plateaus at `879 GB/s` (~11% of HBM3e peak).
   - While `exl3_owned_slab_part` compiles with `0` spills and 128-byte coalesced loads, the per-weight `decode_mul1_f16` bit-extraction and SWAR unpack loop remains INT32-ALU-bound on datacenter HBM3e parts, leaving substantial compiler/PTX codegen headroom (e.g., tighter 32-bit bitfield extraction, instruction-level unrolling, and vectorized `x_had` loads).
2. **Host-side buffer initialization overhead at terabyte scale:**
   - Allocating and zero-initializing very large multi-layer owned-slab banks (`layers = 128`, `1.10 TB` 4-bit) currently incurs substantial serial host-side setup overhead prior to entering `do device`. Steady-state timings above subtract one-time initialization via paired `n_lo` / `n_hi` runs.
3. **Synthetic deterministic weights & single-tensor `i32` limit:**
   - Weights are synthesized on-device via a closed-form 32-bit hash (no external model checkpoints, zero PCIe weight upload/readback).
   - Each `w_slab` tensor stays within signed `i32` indexing (`rows <= 1,048,320` → `2,146,959,360` `u32` elements = `8.59 GB/layer`); larger total weight footprints scale via `<layers>` (`1..256`).
4. **Bit-exact `f16` codebook rounding vs hoisted `f32`:**
   - `decode_mul1_f16` rounds every decoded weight to exact IEEE-754 `f16` so outputs match the ExLlamaV3 `MUL1` codebook bit-for-bit. An experimental variant that hoists `MUL1_K_INV` and `MUL1_K_BIAS_32` out of the inner loop in `f32` reached `407.6 GB/s` on RTX 5070 (~9% faster), but is not used here to preserve exact `f16` weight semantics.
5. **Row alignment:**
   - `rows` must be a multiple of `256` in `[256, 1048320]` so 8-way partition cuts always land on exact 32-row warp-tile boundaries.
