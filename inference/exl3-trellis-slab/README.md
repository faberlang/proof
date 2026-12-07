# EXL3 Multi-GPU Owned-Slab Trellis Linear Projection (`exl3-trellis-slab`)

Single-source portable Faber implementation of an **EXL3 (`K=4`, `MUL1`) 4.000 bpw trellis-quantized linear projection** at frontier hidden width (**`K = 16,384`**), compiling **unchanged** from an **8 GB Apple M1 Mac Mini (Metal)** through **Apple M5 Max** and **NVIDIA RTX 5070** to an **8× NVIDIA B300 SXM6** cluster (`2.30 TB` HBM3e, `--device cuda --partitions 8`).

- **Zero source changes across hardware & partition counts:** One `.fab` entry point ([`main.fab`](main.fab)) importing device-neutral codecs and Split-K kernels from `gradus:quant/exl3` scales across **420× real memory bandwidth** (`36.0 GB/s` on M1 Mac Mini → `15.11 TB/s` real / `60.43 TB/s` FP16-eq on 8× B300) and **3,580× parameter count** (`1.07B` → **`3.85 Trillion` live parameters**, `1.926 TB` 4-bit weights) via one CLI flag (`--partitions 1|2|4|8`).
- **Instruction-level parity with `nvcc -O3` and competitive with official ExLlamaV3 v1.7.0:**
  - **Apple M5 Max (Metal):** **`405.1 GB/s` real (`1.62 TB/s` FP16-eq, `98.8%` of 410 GB/s peak)** — where CUDA-only `nvcc` and ExLlamaV3 cannot run at all.
  - **NVIDIA RTX 5070 (CUDA, GDDR7):** **`627.8 GB/s` real (`2.51 TB/s` FP16-eq, `93.4%` of 672 GB/s peak)** — **`99.9%` of hand-written `nvcc -O3`**, **`97.7%` of ExLlamaV3 v1.7.0** on square `16K × 16K`, and **`1.11×–1.47×` faster than ExLlamaV3** on wide slabs (`65K–1M` rows).
  - **8× NVIDIA B300 SXM6 (CUDA, HBM3e):** **Beats hand-written multi-GPU `nvcc -O3` (explicit NVLink P2P) by `+1.4%–2.9%` at every scale (`1 → 2 → 4 → 8`, `68.7B → 3.85T`)** and achieves **`85.6%–93.0%` of official CUDA-only tensor-core ExLlamaV3 v1.7.0 (`17.63 TB/s` real / `70.51 TB/s` FP16-eq)** with zero vendor MMA assembly, zero PyTorch/NCCL, and only `461–560 KB/pass` of NVLink traffic while streaming up to `1.926 TB/pass` (`3.4M : 1` weight-to-interconnect ratio).
- **Verified on every run (`mismatches = 0`):** Verifies all `65,536` states of all three ExLlamaV3 codebooks (`3INST`, `MCG`, `MUL1`) bit-for-bit, all `16,384` FWHT-128 activation elements, and `23` seam rows per retained output bank (`46` for `layers >= 2`) against an independent host `f64` oracle without reading multi-GB weight slabs back over PCIe.

**Files & Run Records:**
- **Faber source:** [`main.fab`](main.fab) (imports `gradus:quant/exl3`)
- **Independent Python oracle:** [`reference.py`](reference.py)
- **Multi-GPU CUDA C++ (`nvcc -O3`, NVLink P2P) baseline:** [`reference/exl3_nvcc_ref.cu`](reference/exl3_nvcc_ref.cu)
- **Official ExLlamaV3 v1.7.0 (`ext.exl3_gemm`, NCCL TP) baseline:** [`reference/bench_exllamav3.py`](reference/bench_exllamav3.py)
- **Structured JSON run archive (`2026-12-07`):** [`runs/2026-12-07/`](runs/2026-12-07) (`metal_apple_silicon.json`, `rtx5070_3way.json`, `b300_8x_faber.json`, `b300_8x_baselines.json`)

---

## What It Demonstrates

1. **Exact EXL3 / QTIP procedural codebooks (`65,536` states each):**
   - Implements all three ExLlamaV3 procedural codebooks (`3INST`, `MCG`, `MUL1`) into native `tensor<u16, [65536]>` buffers and verifies their raw IEEE-754 `f16` bit-pattern FNV-1a digests on every run against [`reference.py`](reference.py).
   - `decode_mul1_f16` uses `vector<u8, [4]>.dot4(ONES_U8)` (lowering to PTX `dp4a.u32.u32` fused with the `0x4B000000` bias on CUDA and byte-wise integer accumulation on Metal) plus FMA rounded to exact IEEE-754 `f16` (`0/65,536` bit differences vs the reference bit formula).
2. **Exact 4.000 bpw 16-weight tail-biting row trellis + Kronecker block-128 FWHT:**
   - Pre-transforms the 16,384-element activation vector with a race-free two-pass Kronecker Walsh-Hadamard transform (`H_8 ⊗ H_16` across 128 blocks of 128).
   - Unpacks 16 overlapping 16-bit trellis states from 2 `u32` words (64 bits) using funnel shifts (`shf.r.wrap.b32` on CUDA) and vectorized `LDG.E.128` activation loads with zero branching, zero spills (`32` registers/thread, `141` unspanned / `144` spanned `sm_103a` hot-loop SASS instructions — matching `nvcc -O3`'s `141` instructions at `40` registers), and zero warp divergence.
3. **Warp-coalesced 32-row super-tile layout (`align_rows = 32`):**
   - `partials` (`rows * 16` elements) groups lanes into 32-row super-tiles: `b = (row / 32) * 512 + kp * 32 + (row & 31)`. Every 32-thread warp shares the exact same Split-K slice `kp = (b / 32) & 15`, giving a **1× uniform L1 broadcast** on `x_had` instead of 16-way cache-line scattering.
   - `w_slab` (`rows * 2048` `u32`s = `8 KB/row`, `8.59 GB/layer` at `rows = 1,048,320`) interleaves each warp's 64 trellis blocks across 32 warp lanes (`w_slab[warp * 4096 + blk * 64 + lid]` and `+ 32`), so every warp load reads **32 consecutive `u32` words (one exact 128-byte cache line)**.
   - Under `--partitions P`, the compiler proves `w_slab`, `partials`, and `y` as zero-halo `owned-slab` tensors with `align_rows = 32`: each GPU holds exactly `1/P` of the weights and partials (`1.00×` aggregate VRAM) with `0 B/pass` of inter-GPU weight or partial traffic; only the 64 KB `x_had` activation vector is synchronized across partitions.
4. **Zero-readback verification (`mismatches 0`):**
   - Independently recomputes the full 16,384-element FWHT-128 activation on the host (NaN-safe) and verifies `23` seam rows per retained output bank (`y_first` for layer `0` and `y` for the final layer — `r = 0`, `r = rows - 1`, and `k * rows / 8 ± 1` for `k = 1..7`, giving `seam_checks 46` for `layers >= 2` and `23` for `layers == 1`) in `f64` without copying weight slabs back to the host. Exits non-zero on any mismatch.

---

## Measured Cross-Hardware Scaling (`faber 1.32.0`, 2026-12-07)

All Faber results below run the unchanged [`main.fab`](main.fab) with exact IEEE-754 `f16` `MUL1` weights and **`mismatches = 0`** across every run (CUDA runs on `2ebf43aa` importing `gradus:quant/exl3`; Apple Silicon Metal runs on `0cc8ca25` — the subsequent spanned-PTX change did not alter Metal codegen).

**Measurement methodology:**
- Steady-state per-pass latency is measured by taking the slope across paired `--stats-file` runs (`n_lo` vs `n_hi`), subtracting one-time compilation, cold clock ramp, and on-device `init_trellis_slab` initialization.
- **`loop_gpu`** is per-GPU hardware kernel execution time per pass (summed `device.entries` delta across all loop kernels divided by `delta * partitions`), directly comparable to CUDA event timing in `nvcc` and ExLlamaV3.
- **`exec`** is full end-to-end device execution delta (`device.execution_ns / delta`), including host multi-GPU launch dispatch and synchronization barriers.
- Reported decode `tok/s` (`1000 / ms_per_pass`) is **projection-only batch=1 decode throughput** (excludes attention KV-cache, sampling, and host tokenization).

### 1. Cross-Hardware Scaling Ladder: Mac Mini M1 → 8× NVIDIA B300 SXM6 (Zero Source Changes)

| Hardware | Backend | `P` | Config (`rows × layers`) | Live Params | 4-bit Weights | FP16-Equiv | `loop_gpu` (`tok/s`) | Real BW | FP16-Equiv BW | vs M1 |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Apple M1** (`8`-core, `8 GB`) | Metal | `1` | `65,536 × 1` | `1.07B` | `537 MB` | `2.15 GB` | `14.920 ms` (`67.0`) | `36.0 GB/s` | `144.0 GB/s` | `1.0×` |
| **Apple M1** (`8`-core, `8 GB`) | Metal | `1` | `262,144 × 1` | `4.29B` | `2.15 GB` | `8.59 GB` | `59.958 ms` (`16.7`) | `35.8 GB/s` | `143.3 GB/s` | `1.0×` |
| **Apple M5 Max** (`32`-core, `36 GB`) | Metal | `1` | `65,536 × 1` | `1.07B` | `537 MB` | `2.15 GB` | `1.377 ms` (`726.2`) | `390.1 GB/s` | `1.56 TB/s` | `10.8×` |
| **Apple M5 Max** (`32`-core, `36 GB`) | Metal | `1` | `524,288 × 1` | `8.59B` | `4.30 GB` | `17.18 GB` | `10.608 ms` (`94.3`) | **`405.1 GB/s`** *(98.8% peak)* | **`1.62 TB/s`** | `11.3×` |
| **Apple M5 Max** (`32`-core, `36 GB`) | Metal | `1` | `1,048,320 × 2` | `34.35B` | `17.18 GB` | `68.70 GB` | `44.775 ms` (`22.3`) | `383.8 GB/s` | `1.53 TB/s` | `10.7×` |
| **NVIDIA RTX 5070** (`12 GB` GDDR7) | CUDA | `1` | `65,536 × 1` | `1.07B` | `537 MB` | `2.15 GB` | `0.877 ms` (`1,139.9`) | `612.3 GB/s` | `2.45 TB/s` | `17.0×` |
| **NVIDIA RTX 5070** (`12 GB` GDDR7) | CUDA | `1` | `1,048,320 × 1` | `17.18B` | `8.59 GB` | `34.35 GB` | `13.686 ms` (`73.1`) | **`627.8 GB/s`** *(93.4% peak)* | **`2.51 TB/s`** | `17.4×` |
| **1× NVIDIA B300 SXM6** (`275 GiB`) | CUDA | `1` | `1,048,320 × 16` | `274.8B` | `137.47 GB` | `549.6 GB` | `69.112 ms` (`14.5`) | **`1.99 TB/s`** | **`7.95 TB/s`** | `55.3×` |
| **2× NVIDIA B300 SXM6** (`550 GiB`) | CUDA | `2` | `1,048,320 × 40` | `687.0B` | `343.68 GB` | `1.37 TB` | `86.805 ms` (`11.5`) | **`3.96 TB/s`** | **`15.83 TB/s`** | `110.0×` |
| **4× NVIDIA B300 SXM6** (`1.10 TiB`) | CUDA | `4` | `1,048,320 × 80` | `1.37T` | `687.36 GB` | `2.75 TB` | `88.160 ms` (`11.3`) | **`7.80 TB/s`** | **`31.18 TB/s`** | `216.7×` |
| **8× NVIDIA B300 SXM6** (`2.20 TiB`) | CUDA | `8` | `1,048,320 × 80` | `1.37T` | `687.36 GB` | `2.75 TB` | `45.485 ms` (`22.0`) | **`15.11 TB/s`** | **`60.43 TB/s`** | **`419.7×`** |
| **8× NVIDIA B300 SXM6** (`2.20 TiB`) | CUDA | `8` | `1,048,320 × 128` | `2.20T` | `1.10 TB` | `4.40 TB` | `72.876 ms` (`13.7`) | **`15.09 TB/s`** | **`60.34 TB/s`** | **`419.2×`** |
| **8× NVIDIA B300 SXM6** (`2.20 TiB`) | CUDA | `8` | `1,048,320 × 224` | **`3.85T`** | **`1.92 TB`** | **`7.70 TB`** | **`127.592 ms` (`7.84`)** | **`15.08 TB/s`** | **`60.31 TB/s`** | **`418.9×`** |

---

### 2. Three-Way Head-to-Head on NVIDIA RTX 5070 (`672 GB/s` GDDR7, `K = 16,384`, `m = 1`, `MUL1`)

Compared against hand-written CUDA C++ ([`reference/exl3_nvcc_ref.cu`](reference/exl3_nvcc_ref.cu), `nvcc -O3 -arch=sm_120`, explicit `__dp4a`, `__funnelshift_r`, `float4`) and official **ExLlamaV3 v1.7.0** ([`reference/bench_exllamav3.py`](reference/bench_exllamav3.py), `ext.exl3_gemm`, `K=4`, `MUL1`). Full JSON record: [`runs/2026-12-07/rtx5070_3way.json`](runs/2026-12-07/rtx5070_3way.json).

| Shape (`rows × layers`, real size) | `nvcc -O3` | **Faber (`gradus:quant/exl3`)** | Official ExLlamaV3 v1.7.0 (`shape=0` auto) | Official ExLlamaV3 v1.7.0 (best forced `shape=3`) | Faber vs `nvcc` | Faber vs ExLlamaV3 (best) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`16K × 16`** (`2.15 GB`, 16-layer LLM) | `3.565 ms` (`602.7 GB/s`) | **`3.695 ms` (`581.5 GB/s`)** | `3.609 ms` (`595.4 GB/s`) | `3.98 ms` (`540 GB/s`) | **`96.5%`** | **`97.7%`** |
| **`16K × 32`** (`4.30 GB`, 32-layer LLM) | `7.131 ms` (`602.6 GB/s`) | **`7.381 ms` (`582.1 GB/s`)** | `7.217 ms` (`595.4 GB/s`) | `7.96 ms` (`540 GB/s`) | **`96.6%`** | **`97.8%`** |
| **`65K × 1`** (`537 MB`, `1.07B`) | `0.868 ms` (`619.0 GB/s`) | **`0.877 ms` (`612.3 GB/s`)** | `1.285 ms` (`417.9 GB/s`) | `0.975 ms` (`550.7 GB/s`) | **`99.0%`** | **`1.11×` faster** (`1.47×` vs auto) |
| **`262K × 1`** (`2.15 GB`, `4.29B`) | `3.429 ms` (`626.6 GB/s`) | **`3.441 ms` (`624.5 GB/s`)** | `5.045 ms` (`425.9 GB/s`) | `3.907 ms` (`550.0 GB/s`) | **`99.7%`** | **`1.14×` faster** (`1.47×` vs auto) |
| **`262K × 2`** (`4.30 GB`, `8.59B`) | `6.856 ms` (`626.8 GB/s`) | **`6.875 ms` (`625.0 GB/s`)** | `10.096 ms` (`425.6 GB/s`) | `7.903 ms` (`543.8 GB/s`) | **`99.7%`** | **`1.15×` faster** (`1.47×` vs auto) |
| **`1M × 1`** (`8.59 GB`, `17.18B`) | `13.673 ms` (`628.4 GB/s`) | **`13.686 ms` (`627.8 GB/s`)** | `20.160 ms` (`426.2 GB/s`) | *`cudaErrorIllegalAddress`* | **`99.9%`** | **`1.47×` faster** |

*Fairness note:* Official `ext.exl3_gemm` applies both input (`suh`) and output (`svh`) Hadamard transforms (`svh=None` fails inside `coop_autotune.cu`), whereas `main.fab` applies input Hadamard (`suh` + block-128 FWHT) only; output Hadamard on a 1D `16,384`-element `f16` vector adds `~0.005 ms` (`<0.2%`). On `16K × 16K × 16`, Faber's `0.130 ms` gap vs `nvcc` is `~4 µs` of host dispatch overhead per launch across 32 tiny `0.11 ms` launches.

---

### 3. Three-Way Multi-GPU Scaling on 8× NVIDIA B300 SXM6 (`2.30 TB` HBM3e, `NV18` NVLink 5)

All three implementations run `1 → 2 → 4 → 8` GPUs and HBM3e overflow up to **`3.85 Trillion` live parameters (`1.926 TB` 4-bit weights = `7.70 TB` FP16-eq)**:
- **Faber (`gradus:quant/exl3`):** Unchanged [`main.fab`](main.fab) with `--partitions P` (zero multi-GPU code; [`runs/2026-12-07/b300_8x_faber.json`](runs/2026-12-07/b300_8x_faber.json)).
- **`nvcc -O3`:** Hand-written multi-GPU CUDA C++ ([`reference/exl3_nvcc_ref.cu`](reference/exl3_nvcc_ref.cu), `-O3 -arch=sm_100a`, explicit `cudaSetDevice`, `cudaDeviceEnablePeerAccess`, `cudaMemcpyPeerAsync`, `std::thread`; [`runs/2026-12-07/b300_8x_baselines.json`](runs/2026-12-07/b300_8x_baselines.json)).
- **Official ExLlamaV3 v1.7.0:** `ext.exl3_gemm` (`MUL1`, `shape=0`) via `torch.distributed` NCCL ([`reference/bench_exllamav3.py`](reference/bench_exllamav3.py), `1,048,576` rows `+0.024%` to satisfy ExLlamaV3's `N_per_gpu % 256 == 0` tile constraint; [`runs/2026-12-07/b300_8x_baselines.json`](runs/2026-12-07/b300_8x_baselines.json)).

| Workload (`K = 16,384`, `MUL1`) | `P` | **Faber (`loop_gpu`)** | **Faber (`exec`)** | **`nvcc -O3`** *(NVLink P2P)* | **ExLlamaV3 v1.7.0** *(NCCL + Tensor Core)* | Faber vs `nvcc` | Faber vs ExLlamaV3 | VRAM / GPU | NVLink Peer/pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`34.4 GB`** (`68.7B`, `4L`) | `1` | `17.29 ms` (**`1.99 TB/s`**) | `17.26 ms` (`1.99`) | `17.78 ms` (`1.93 TB/s`) | `15.52 ms` (`2.22 TB/s`) | **`102.9%`** | `89.8%` | `36.58 GB` | `0 KB` |
| | `2` | `8.69 ms` (**`3.95 TB/s`**) | `8.49 ms` (`4.05`) | `8.95 ms` (`3.84 TB/s`) | `7.94 ms` (`4.33 TB/s`) | **`103.0%`** | `91.4%` | `18.29 GB` | `65.9 KB` |
| | `4` | `4.42 ms` (**`7.78 TB/s`**) | `4.82 ms` (`7.14`) | `4.54 ms` (`7.58 TB/s`) | `4.10 ms` (`8.38 TB/s`) | **`102.7%`** | `92.9%` | `9.15 GB` | `197.6 KB` |
| | `8` | `2.29 ms` (**`15.03 TB/s`**) | `3.18 ms` (`10.81`) | `2.32 ms` (`14.80 TB/s`) | `1.96 ms` (`17.53 TB/s`) | **`101.5%`** | `85.7%` | `4.57 GB` | `461.0 KB` |
| **`68.7 GB`** (`137.4B`, `8L`) | `1` | `34.56 ms` (**`1.99 TB/s`**) | `35.22 ms` (`1.95`) | `35.56 ms` (`1.93 TB/s`) | `31.04 ms` (`2.21 TB/s`) | **`102.9%`** | `89.8%` | `70.93 GB` | `0 KB` |
| | `2` | `17.37 ms` (**`3.96 TB/s`**) | `17.65 ms` (`3.89`) | `17.88 ms` (`3.84 TB/s`) | `15.88 ms` (`4.33 TB/s`) | **`103.0%`** | `91.4%` | `35.46 GB` | `66.1 KB` |
| | `4` | `8.82 ms` (**`7.80 TB/s`**) | `9.35 ms` (`7.35`) | `9.05 ms` (`7.59 TB/s`) | `8.20 ms` (`8.39 TB/s`) | **`102.7%`** | `93.0%` | `17.73 GB` | `198.3 KB` |
| | `8` | `4.56 ms` (**`15.07 TB/s`**) | `5.85 ms` (`11.75`) | `4.63 ms` (`14.86 TB/s`) | `3.91 ms` (`17.57 TB/s`) | **`101.5%`** | `85.8%` | `8.87 GB` | `462.8 KB` |
| **`137.5 GB`** (`274.8B`, `16L`) | `1` | `69.11 ms` (**`1.99 TB/s`**) | `69.05 ms` (`1.99`) | `71.11 ms` (`1.93 TB/s`) | `62.09 ms` (`2.21 TB/s`) | **`102.9%`** | `89.8%` | `139.63 GB` | `0 KB` |
| | `8` | `9.11 ms` (**`15.09 TB/s`**) | `14.32 ms` (`9.60`) | `9.24 ms` (`14.88 TB/s`) | `7.81 ms` (`17.60 TB/s`) | **`101.4%`** | `85.7%` | `17.45 GB` | `466.4 KB` |
| **`343.7 GB`** (`687B`, `40L` — *OOM 1×*) | `2` | `86.80 ms` (**`3.96 TB/s`**) | `88.12 ms` (`3.90`) | `89.36 ms` (`3.85 TB/s`) | `79.33 ms` (`4.33 TB/s`) | **`102.9%`** | `91.4%` | `172.87 GB` | `68.2 KB` |
| | `4` | `44.03 ms` (**`7.81 TB/s`**) | `46.23 ms` (`7.43`) | `45.22 ms` (`7.60 TB/s`) | `40.95 ms` (`8.40 TB/s`) | **`102.7%`** | `93.0%` | `86.44 GB` | `204.5 KB` |
| | `8` | `22.75 ms` (**`15.11 TB/s`**) | `26.96 ms` (`12.75`) | `23.07 ms` (`14.90 TB/s`) | `19.51 ms` (`17.62 TB/s`) | **`101.4%`** | `85.7%` | `43.22 GB` | `477.1 KB` |
| **`687.4 GB`** (`1.37T`, `80L` — *OOM 2×*) | `4` | `88.16 ms` (**`7.80 TB/s`**) | `92.59 ms` (`7.42`) | `90.55 ms` (`7.59 TB/s`) | `81.89 ms` (`8.40 TB/s`) | **`102.7%`** | `92.9%` | `172.31 GB` | `212.2 KB` |
| | `8` | `45.48 ms` (**`15.11 TB/s`**) | `53.43 ms` (`12.87`) | `46.19 ms` (`14.88 TB/s`) | `39.00 ms` (`17.63 TB/s`) | **`101.5%`** | `85.7%` | `86.16 GB` | `495.0 KB` |
| **`1.10 TB`** (`2.20T`, `128L` — *OOM 4×*) | `8` | `72.88 ms` (**`15.09 TB/s`**) | `84.94 ms` (`12.95`) | `73.92 ms` (`14.88 TB/s`) | `62.39 ms` (`17.63 TB/s`) | **`101.4%`** | `85.6%` | `137.68 GB` | `516.5 KB` |
| **`1.92 TB`** (**`3.85T`**, `224L` — *OOM 7×*) | `8` | **`127.59 ms` (`15.08 TB/s`)** | **`154.65 ms` (`12.44`)** | `129.41 ms` (`14.87 TB/s`) | `109.17 ms` (`17.63 TB/s`) | **`101.4%`** | **`85.6%`** | **`240.74 GB`** | **`559.6 KB`** |

*FP16-equivalent throughput is `4.00×` real bandwidth (`15.11 TB/s` real = **`60.43 TB/s` FP16-eq** for Faber `loop_gpu`; `12.95 TB/s` real = **`51.77 TB/s` FP16-eq** for Faber `exec`; `17.63 TB/s` real = **`70.51 TB/s` FP16-eq** for ExLlamaV3).*

#### Narrow `16K × 16K` LLM Shapes on B300 (`P = 1` & `P = 8`)

| Shape | `P` | Faber (`loop_gpu`) | `nvcc -O3` | Official ExLlamaV3 v1.7.0 (`MUL1`, `s=0`) |
| --- | ---: | ---: | ---: | ---: |
| `16K × 16K × 16` (`2.15 GB`) | `1` | `1.671 ms` (`1.29 TB/s`) | `1.469 ms` (`1.46 TB/s`) | `1.253 ms` (`1.72 TB/s`) |
| `16K × 16K × 32` (`4.30 GB`) | `1` | `3.331 ms` (`1.29 TB/s`) | `2.936 ms` (`1.46 TB/s`) | `2.507 ms` (`1.71 TB/s`) |
| `16K × 16K × 128` (`17.19 GB`) | `1` | `13.277 ms` (`1.29 TB/s`) | `11.732 ms` (`1.47 TB/s`) | `10.027 ms` (`1.71 TB/s`) |
| `16K × 16K × 32` (`4.30 GB`) | `8` | — | `1.337 ms` (`3.21 TB/s`) | `0.604 ms` (`7.11 TB/s`) |
| `16K × 16K × 128` (`17.19 GB`) | `8` | — | `5.355 ms` (`3.21 TB/s`) | `2.373 ms` (`7.24 TB/s`) |

---

## Running & Reproducing

`exl3-trellis-slab` imports its EXL3 codebooks, block-128 FWHT, and owned-slab Split-K kernels from `gradus:quant/exl3` ([`faberlang/gradus`](https://github.com/faberlang/gradus)). Check out `gradus` alongside `proof` (`../gradus`) or pass `--library-home <parent-dir-of-gradus>`.

CLI operands: `<n> <rows> <layers>`
- `n`: timed passes inside `do device`
- `rows`: output rows, must be a multiple of `256` in `[256, 1048320]` (`1,048,320` rows = `17.18B` 4-bit params = `8.59 GB` 4-bit / `34.35 GB` FP16-eq per layer)
- `layers`: number of independent weight banks in `[1, 256]`

```bash
# 1. Verify default contract against independent Python oracle
diff -u <(python3 inference/exl3-trellis-slab/reference.py --rows 4096 --layers 2) \
        <(faber run --device metal --library-home .. inference/exl3-trellis-slab/main.fab -- 2 4096 2)

# 2. Single-GPU runs (CPU, Metal, or CUDA)
faber run --device cpu   --library-home .. inference/exl3-trellis-slab/main.fab -- 1 512 2
faber run --device metal --library-home .. inference/exl3-trellis-slab/main.fab -- 4 262144 1
faber run --device cuda  --library-home .. inference/exl3-trellis-slab/main.fab -- 4 1048320 1

# 3. Multi-GPU scaling up to 3.85T parameters (identical .fab source)
faber run --device cuda --partitions 8 --library-home .. --stats-file /tmp/stats.json \
      inference/exl3-trellis-slab/main.fab -- 24 1048320 224

# 4. Offline 8-partition planner audit & PTX emission
faber check --device cuda --partitions 8 --library-home .. inference/exl3-trellis-slab/main.fab
faber emit --target ptx-text --library-home .. inference/exl3-trellis-slab/main.fab

# 5. Reproduce hand-written CUDA C++ (nvcc -O3) baseline
nvcc -O3 -arch=sm_120  -Xcompiler -pthread inference/exl3-trellis-slab/reference/exl3_nvcc_ref.cu -o /tmp/exl3_nvcc_ref && /tmp/exl3_nvcc_ref --rtx5070
nvcc -O3 -arch=sm_100a -Xcompiler -pthread inference/exl3-trellis-slab/reference/exl3_nvcc_ref.cu -o /tmp/exl3_nvcc_ref && /tmp/exl3_nvcc_ref --b300

# 6. Reproduce official ExLlamaV3 v1.7.0 baseline (requires torch + exllamav3_ext)
python3 inference/exl3-trellis-slab/reference/bench_exllamav3.py --mode rtx5070
python3 inference/exl3-trellis-slab/reference/bench_exllamav3.py --mode b300
```

---

## Architectural Notes & Remaining Headroom

1. **Memory-bound vs HBM3e compute-bound regime:**
   - On Apple Silicon unified memory (`410 GB/s`) and consumer GDDR7 (`672 GB/s`), 4-bit on-the-fly MUL1 dequantization saturates memory bandwidth: Faber reaches **`98.8%`** of M5 Max peak (`405.1 GB/s`) and **`93.4%`** of RTX 5070 peak (`627.8 GB/s`, `99.9%` of `nvcc`).
   - On datacenter HBM3e (`~8 TB/s` per B300 GPU), on-the-fly 4-bit trellis decoding becomes instruction-issue bound. Both hand-written scalar-SIMT `nvcc -O3` (`1.93 TB/s` / GPU, `14.88 TB/s` on 8×) and portable Faber (`1.99 TB/s` / GPU, `15.11 TB/s` on 8×) hit this scalar-SIMT ceiling (`30.2 trillion` 4-bit weights decoded/s across 8 GPUs), with Faber outperforming `nvcc` by `+1.4%–2.9%` due to lower register pressure (`32` vs `40` registers/thread) and native `sm_103a` PTX lowering. Official ExLlamaV3 v1.7.0 gains another `+16.7%` (`2.22 TB/s` / GPU, `17.63 TB/s` on 8×) via NVIDIA-only Blackwell tensor-core MMA kernels.
2. **Multi-GPU host dispatch overhead (`exec` vs `loop_gpu`):**
   - At `P = 8` on `128–224` layers, Faber's end-to-end `exec` (`12.44–12.95 TB/s`) trails its per-GPU `loop_gpu` (`15.08–15.11 TB/s`) by `~12–27 ms` (`~95–120 µs`/layer across 8 GPUs), whereas `nvcc` and ExLlamaV3 track within `<5 µs/pass`. Capturing repeated multi-GPU loops via CUDA Graphs is the primary remaining runtime optimization.
3. **Synthetic deterministic weights & `i32` single-tensor ceiling:**
   - Weights are synthesized on-device via a closed-form 32-bit hash (zero PCIe weight upload/readback). Each `w_slab` tensor stays within signed `i32` indexing (`rows <= 1,048,320` = `8.59 GB/layer`); larger footprints scale via `<layers>` (`1..256`).
4. **Row alignment:**
   - `rows` must be a multiple of `256` in `[256, 1048320]` so 8-way partition cuts land on exact 32-row warp-tile boundaries.
