# Fusion Containment Scale (`scale/`)

Single-source portable 3D tokamak alpha-particle containment simulation designed to scale **unchanged** from a low-end M1 Mac Mini through M5 Max Laptop/Studio to 1× and 8× NVIDIA B300 SXM6 clusters (`--device cuda --partitions 8`) with one prebuilt `faber` binary.

## Single-Line Precision Toggle (`f32` / `f64`)

Line 45 of [`src/main.fab`](src/main.fab) controls the floating-point width of the entire device pipeline (field table, particle banks, SoA state slabs, Boris integrator, and block reductions):

```faber
type Real = f32   # default: runs on CPU, Apple Metal (M1..M5), and CUDA (1x..8x B300)
# type Real = f64 # flip one line for native IEEE binary64 on CPU and CUDA clusters
```

Because `f32` mode instantiates zero `f64` kernels, Apple Silicon Metal GPUs compile and run it natively. Flipping to `type Real = f64` doubles per-particle VRAM and reaches IEEE binary64 machine-epsilon energy conservation (`~7.5 × 10⁻¹⁵`) on CPU and datacenter CUDA GPUs while keeping 100% owned-slab multi-GPU placement.

## Physics & Architecture

- **D-shaped Solov'ev Grad–Shafranov equilibrium (`65 × 65` C¹ bicubic Hermite table):** Built 100% on-device (`0 B` host-to-device upload), guaranteeing `∇·B_pol = 0`.
- **3D 18-coil toroidal field (TF) ripple:** Computed via exact Chebyshev angle multiplication from `(x/R, y/R)` (zero `atan2`/`sin`/`cos` calls in the hot loop). Setting `ripple_bps = 0` and `coll_bps = 0` provides an exact axisymmetric control conserving both relativistic kinetic energy `K` and canonical toroidal angular momentum `P_φ = (x u_y − y u_x) + ψ(R, Z)`.
- **Relativistic 3.5 MeV D-T alpha Boris push + optional collisions:** Register-resident counter-based PRNG supports deterministic pitch-angle scattering and electron-drag slowing-down (`coll_bps > 0`).
- **D-shaped diverted first wall:** 12-iteration bisection localizes wall intersections and bins losses across four poloidal quadrants.
- **100% owned-slab multi-GPU placement (`--partitions 1|2|4|8`):** All particle banks (`SFlat = N × 8`), ping-pong SoA state arrays (`[N]`), and 256-particle hierarchical block summaries (`[N/256]`) achieve `Verdict::Slab` with zero `forced_by reduction` and zero multi-GB host readback.
- **Independent host `f64` seam oracle:** Verifies 16 boundary/seam particles straddling every 8-way GPU partition boundary per checked bank (32 particles when `banks >= 2`) plus population and physical conservation gates on every run.

## CLI Arguments

```text
faber run --device <cpu|metal|cuda> [--partitions P] simulations/fusion-containment/scale \
  -- [particles [steps [epochs [banks [ripple_bps [coll_bps]]]]]]
```

| Positional Arg | Default | Range | Description |
| --- | ---: | --- | --- |
| `particles` | `65536` | multiple of `2048` in `[2048, 262144000]` | Particles per owned-slab bank |
| `steps` | `250` | `[1, 50000]` | Relativistic Boris steps per epoch |
| `epochs` | `2` | `[1, 64]` | Ping-pong epochs per bank |
| `banks` | `2` | `[1, 512]` | Resident particle banks in VRAM |
| `ripple_bps` | `0` | `[0, 1000]` | 18-coil 3D TF ripple in basis points (`150` = `1.5%`) |
| `coll_bps` | `0` | `[0, 1000]` | Pitch-angle + slowing-down collision strength in bps |

## Hardware Scaling Ladder

Estimated resident VRAM is `((8 * banks + 20) * sizeof(Real) + 8) * particles` bytes:

| Tier | Target Hardware | `Real` | Command Arguments (`N steps epochs banks ripple coll`) | Total Particles | Est. VRAM |
| --- | --- | --- | --- | ---: | ---: |
| Smoke | CPU / Any Mac | `f32` | `65536 250 2 2 0 0` | `131 K` | `~10 MB` |
| Desktop | M1 Mac Mini (8–16 GB, Metal) | `f32` | `8388608 250 2 2 150 0` | `16.8 M` | `~1.28 GB` |
| Workstation | M5 Max (128 GB, Metal) | `f32` | `33554432 250 2 8 150 0` | `268.4 M` | `~11.56 GB` |
| Single B300 | 1× NVIDIA B300 (288 GB, CUDA) | `f32` | `262144000 250 2 24 150 0` | `6.29 B` | `~224 GB` |
| Single B300 (FP64) | 1× NVIDIA B300 (288 GB, CUDA) | `f64` | `134217728 250 2 22 150 0` | `2.95 B` | `~211 GB` |
| 8× B300 Cluster | 8× B300 (`--partitions 8`, 2.31 TB) | `f32` | `262144000 250 2 240 150 0` | `62.91 B` | `~2.04 TB` |
| 8× B300 (FP64) | 8× B300 (`--partitions 8`, 2.31 TB) | `f64` | `262144000 250 2 120 150 0` | `31.46 B` | `~2.06 TB` |
| Beyond 8× B300 | 8× B300+ (`--partitions 8`) | `f32` | `262144000 500 4 280 150 10` | `73.40 B` | `~2.38 TB` |

## Verification Commands

```bash
# Offline 8-GPU CUDA owned-slab placement audit (runs on any machine, no GPU needed)
faber check --device cuda --partitions 8 simulations/fusion-containment/scale

# Local Metal smoke (default: axisymmetric conservation + 32 seam checks)
faber run --device metal simulations/fusion-containment/scale

# Multi-partition CPU verification (4 logical partitions)
faber run --device cpu --threads 8 --partitions 4 simulations/fusion-containment/scale -- 8192 250 2 2 150 0
```

---

## Measured Cross-Hardware Ladder (`faber 1.32.0`, 2026-12-07)

All results below were measured on the **unchanged [`src/main.fab`](src/main.fab)** (`f32` default; single-line `type Real = f64` toggle for binary64 CUDA runs) using `--stats-file` with `epochs = 2`, `ripple_bps = 150`, `coll_bps = 0`, and **`mismatches = 0`** across all 32 host-oracle seam checks and population/conservation gates on every run. The complete 24-file raw `--stats-file` JSON archive for all hardware tiers is preserved at immutable commit [`5991a31`](https://github.com/faberlang/proof/tree/5991a319828229e37ca3d2b48e5da0f59420c965/simulations/fusion-containment/scale/receipts/2026-12-07).

**Throughput definitions:**
- `Exec` is end-to-end device execution time (`device.execution_ns`, including on-device slab initialization, all kernel stages, and final host summary readback).
- `GPU busy` is summed hardware kernel execution time across active partitions (`device.gpu_busy_ns`).
- `Sustained Gsteps/s` and `GPU-only Gsteps/s` are **estimated multi-bank step rates** computed as `(bank0_steps × banks) / execution_ns` and `(bank0_steps × banks) / (gpu_busy_ns / partitions)`, respectively, using bank 0's reported step count (since all banks draw from the same distribution with distinct seeds; block totals are accumulated in the active `Real` precision before host summation, so exact integer step totals hold for the documented `f64` runs and for `f32` runs whose 256-particle block sums stay within `2²⁴`).
- Multi-GPU saturation is `gpu_busy_ns / (partitions × execution_ns)`.

### 1. Common Single-Device Ladder Rung (`16.8M × 4`, `67.1M` particles, `3.63 GB`, `S = 256`, `P = 1`, `f32`)

| Hardware | Backend | Exec (`execution_ns`) | GPU busy (`gpu_busy_ns`) | Process wall | Sustained `Gsteps/s` (`exec`) | GPU-only `Gsteps/s` | vs M1 (`exec`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Apple M1** (`8`-core GPU, `8 GB` unified) | Metal | `21.99 s` | `21.78 s` | `24.51 s` | `1.33` | `1.34` | `1.0×` |
| **Apple M5 Max** (`32`-core GPU, `36 GB` unified) | Metal | `1.60 s` | `1.48 s` | `3.68 s` | `18.19` | `19.66` | `13.7×` |
| **Apple M5 Max** (`40`-core GPU, `128 GB` unified) | Metal | `1.24 s` | `1.15 s` | `2.87 s` | `23.42` | `25.32` | `17.6×` |
| **NVIDIA GeForce RTX 5070** (`12 GB` GDDR7) | CUDA | `1.05 s` | `0.96 s` | `4.61 s` | `27.83` | `30.42` | `20.9×` |
| **NVIDIA B300 SXM6** (`275 GiB` HBM3e) | CUDA | **`0.64 s`** | **`0.44 s`** | `5.71 s` | **`45.58`** | **`66.04`** | **`34.3×`** |

### 2. Single-Device Capacity Ladder (`P = 1`, `S = 256`)

| Hardware | Precision | Config (`N × banks`) | Total Particles | Peak VRAM | Exec (`execution_ns`) | GPU busy | Sustained `Gsteps/s` (`exec`) | GPU-only `Gsteps/s` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Apple M1** (`8 GB`, Metal) | `f32` | `16.8M × 4` | `67.1M` | `3.63 GB` | `21.99 s` | `21.78 s` | `1.33` | `1.34` |
| **Apple M5 Max** (`32`-core, `36 GB`, Metal) | `f32` | `33.6M × 8` | `268.4M` | `11.56 GB` | `6.09 s` | `5.87 s` | `19.14` | `19.88` |
| **Apple M5 Max** (`40`-core, `128 GB`, Metal) | `f32` | `33.6M × 8` | `268.4M` | `11.56 GB` | `4.79 s` | `4.60 s` | `24.34` | `25.35` |
| **Apple M5 Max** (`40`-core, `128 GB`, Metal) | `f32` | `67.1M × 8` | `536.9M` | `23.12 GB` | `9.86 s` | `9.48 s` | `23.66` | `24.61` |
| **NVIDIA RTX 5070** (`12 GB`, CUDA) | `f32` | `33.6M × 6` | `201.3M` | `9.42 GB` | `3.05 s` | `2.88 s` | `28.66` | `30.40` |
| **NVIDIA RTX 5070** (`12 GB`, CUDA) | `f64` | `4.19M × 2` | `8.4M` | `1.25 GB` | `4.59 s` | `4.56 s` | `0.79` | `0.80` |
| **NVIDIA B300 SXM6** (`275 GiB`, CUDA) | `f32` | `33.6M × 6` | `201.3M` | `9.42 GB` | `1.59 s` | `1.32 s` | `55.03` | `66.10` |
| **NVIDIA B300 SXM6** (`275 GiB`, CUDA) | `f32` | `67.1M × 8` | `536.9M` | `23.12 GB` | `4.18 s` | `3.55 s` | `55.87` | `65.66` |
| **NVIDIA B300 SXM6** (`275 GiB`, CUDA) | `f32` | `134.2M × 16` | `2.15B` | `80.61 GB` | `15.27 s` | `14.21 s` | **`61.10`** | **`65.68`** |
| **NVIDIA B300 SXM6** (`275 GiB`, CUDA) | `f64` | `16.8M × 4` | `67.1M` | `7.13 GB` | `17.45 s` | `17.15 s` | `1.67` | `1.70` |

### 3. Multi-GPU `owned-slab` Scaling (`P = 2, 4, 8`) & Terabyte Saturation on 8× NVIDIA B300 SXM6

Measured on an **8× NVIDIA B300 SXM6 PC** node (`8 × 275 GiB` = `2.30 TB` aggregate HBM3e, `NV18` full 8×8 NVSwitch mesh with `56/56` active `peer` links, CUDA driver `595.112.07`, `faber 1.32.0` `a88e327b97`). Every multi-GPU run cleared 100% of owned slabs on-device (`0.0 ms` host zero-upload), issued `0 B` of host-staged particle/slab transfers, and matched `bank0_census`, `max_e_drift`, and `max_pphi_drift` bit-for-bit across `P = 2, 4, 8` with `mismatches = 0`.

#### `f32` Strong Scaling (`262.1M × 40`, `10.49B` particles, `358.8 GB`) + `1.70 TB` Saturation

| `--partitions` | Config (`N × banks`, `S`) | Total Particles | Peak HBM (per GPU) | Exec (`execution_ns`) | Process wall | GPU busy (sum / avg) | Saturation | Speedup vs `P=2` | Sustained `Gsteps/s` (`exec`) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2` | `262.1M × 40`, `S=256` | `10.49B` | `358.76 GB` (`179.38 GB`) | `37.58 s` | `50.68 s` | `72.46 s` / `36.23 s` | `96.4%` | `1.00×` | `121.25` |
| `4` | `262.1M × 40`, `S=256` | `10.49B` | `358.76 GB` (`89.69 GB`) | `19.53 s` | `32.40 s` | `72.49 s` / `18.12 s` | `92.8%` | `1.92×` *(2.00× GPU)* | `233.37` |
| `8` | `262.1M × 40`, `S=256` | `10.49B` | `358.77 GB` (`44.85 GB`) | `10.86 s` | `23.87 s` | `72.52 s` / `9.06 s` | `83.5%` | `3.46×` *(4.00× GPU)* | `419.64` |
| **`8`** | **`262.1M × 200`, `S=512`** | **`52.43B`** | **`1,700.95 GB`** (`212.62 GB`) | **`91.60 s`** | **`103.99 s`** | **`710.26 s` / `88.78 s`** | **`96.9%`** | — | **`463.76`** *(42.48T steps)* |

- **End-to-end ladder span (`f32`, unchanged source):** `1.33 Gsteps/s` (`Apple M1`, `3.63 GB`) → **`463.76 Gsteps/s`** (`8× NVIDIA B300`, `1.70 TB`, `52.43B` particles) = **`348.7×`** sustained execution throughput (**`357×`** GPU-only).
- **1.70 TB run diagnostics:** `1,700.94 GB` cleared directly on-device (`transfer_write_api_ns = 0 ms`), `272` coalesced D2H reads (`41.4 ms` API overhead beyond the 8 completion waits), `473.2 KB` NVSwitch `peer` traffic (only the 65×65 field table), `mismatches = 0` (`max_e_drift = 7.45e-6`).

#### `f64` Strong Scaling (`33.6M × 8`, `268.4M` particles, `22.86 GB`) + `1.12 TB` Saturation

| `--partitions` | Config (`N × banks`, `S`) | Total Particles | Peak HBM (per GPU) | Exec (`execution_ns`) | Process wall | GPU busy (sum / avg) | Saturation | Speedup vs `P=2` | Sustained `Gsteps/s` (`exec`) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2` | `33.6M × 8`, `S=256` | `268.4M` | `22.86 GB` (`11.43 GB`) | `34.36 s` | `46.42 s` | `68.02 s` / `34.01 s` | `99.0%` | `1.00×` | `3.39` |
| `4` | `33.6M × 8`, `S=256` | `268.4M` | `22.86 GB` (`5.71 GB`) | `17.36 s` | `30.32 s` | `68.07 s` / `17.02 s` | `98.0%` | `1.98×` | `6.72` |
| `8` | `33.6M × 8`, `S=256` | `268.4M` | `22.86 GB` (`2.86 GB`) | `8.74 s` | `21.88 s` | `68.17 s` / `8.52 s` | `97.5%` | **`3.93×`** *(98.3% linear)* | `13.35` |
| **`8`** | **`262.1M × 64`, `S=32`** | **`16.78B`** | **`1,118.09 GB`** (`139.76 GB`) | **`82.03 s`** | **`94.56 s`** | **`642.48 s` / `80.31 s`** | **`97.9%`** | — | **`12.75`** *(1.05T steps)* |

- **1.12 TB `f64` diagnostics:** `1,118.08 GB` cleared directly on-device (`0.0 ms` host write), `272` coalesced D2H reads (`20.2 ms` API overhead), `max_e_drift = 3.60 × 10⁻¹⁵` (`9.92 × 10⁻¹⁵` on the `S=256` ladder), `mismatches = 0`. *(Note: B300 SXM6 is a Blackwell Ultra part with ~1/64 FP64:FP32 throughput, matching the measured ~1.70 Gsteps/s/GPU in `f64`.)*

### 4. Head-to-Head vs Hand-Written Multi-GPU CUDA C++ (`nvcc`)

To measure both single-GPU codegen efficiency and multi-GPU scaling directly against hand-written CUDA C++, [`reference/fusion_scale.cu`](reference/fusion_scale.cu) implements the same 5 kernels (`__restrict__` pointers, same counter-PRNG, pre-scaled 65×65 Hermite table, 18-coil Chebyshev ripple, relativistic Boris push, 12-iteration wall bisection, and 256-particle block reduction) with explicit multi-GPU partitioning (`cudaSetDevice`, per-GPU `cudaStream_t`, per-partition global particle offsets `p_offset`, and async D2H summary gather — ~120 lines of multi-GPU orchestration boilerplate beyond the single-GPU version, compared to `0` source lines changed for Faber's `--partitions P`).

The apples-to-apples comparison below is **GPU kernel compute (`gpu_busy`)** across all 5 identical kernels. Host-side `exec` times are reported alongside for reference with explicit scope differences: Faber's `device.execution_ns` includes runtime module loading, on-device zero clears, all kernels, and summary readback (with the host `f64` seam oracle running outside `do device`), whereas the CUDA C++ harness's `exec_ms` covers `cudaMalloc` (without zero-clear), all kernels, and reading back the 8 bank-0 summary arrays (without a host seam oracle).

#### A. Single-GPU Interleaved Head-to-Head on NVIDIA GeForce RTX 5070 (`nvcc 13.4 -O3 -arch=sm_120`, 2-round avg)

Compiled with **NVIDIA `nvcc` 13.4 (`V13.4.92`)** for native Blackwell **`-arch=sm_120`** (`0` stack frame, `0` spill stores/loads, `47–48` registers in `f32`, `80` registers in `f64`).

**`f32` (`33.6M × 6`, `201.3M` particles, `9.42 GB`, `S = 256`, `E = 2`, `P = 1`):**

| Route | `gpu_busy` (2-round avg) | `step_first` (6×) | `step_next` (6×) | `init_bank` (6×) | `reduce` (6×) | Est. GPU-only `Gsteps/s` | Faber GPU speed vs `nvcc` | Harness `exec` *(different host scopes)* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Faber (`faber 1.32.0`, `ecef59f7e3`)** | **`2,881.0 ms`** | `1,476.3 ms` | `1,366.2 ms` | `22.68 ms` | `15.86 ms` | **`30.37`** | — | `3,054.6 ms` |
| **`nvcc 13.4 -O3 -arch=sm_120`** *(default nvcc math; FMA contraction enabled)* | `2,885.6 ms` | `1,475.5 ms` | `1,365.7 ms` | `28.82 ms` | `15.30 ms` | `30.32` | **`100.16%`** *(0.998× elapsed)* | `2,892.2 ms` |
| **`nvcc 13.4 -O3 --use_fast_math -arch=sm_120`** | `2,864.1 ms` | `1,471.5 ms` | `1,362.3 ms` | `14.65 ms` | `15.31 ms` | `30.55` | **`99.41%`** *(1.006× elapsed)* | `2,871.0 ms` |

- **Bank-0 numerical agreement (`f32`):** Bank-0 `bank0_steps = 14,581,164,366` (Faber) vs `14,581,161,993` (default `nvcc -O3`, a `0.000016%` step difference; no separate `--fmad=false` control was run), `max_e_drift = 5.03e-6` vs `5.07e-6`.
- **Single-GPU `f32` kernel parity:** Across the Boris pusher kernels (`step_first` + `step_next`), Faber matches default `nvcc 13.4 -O3 -arch=sm_120` to within **`0.05%`** (`2,842.5 ms` vs `2,841.2 ms`) and lands within **`0.6%`** of `--use_fast_math` on total `gpu_busy`.

**`f64` (`4.19M × 2`, `8.39M` particles, `1.25 GB`, `S = 256`, `E = 2`, `P = 1`):**

| Route | `gpu_busy` (2-round avg) | `step_first` (2×) | `step_next` (2×) | `init_bank` (2×) | `reduce` (2×) | Est. GPU-only `Gsteps/s` | Faber GPU speed vs `nvcc` | Harness `exec` *(different host scopes)* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Faber (`faber 1.32.0`, `ecef59f7e3`)** | `4,567.2 ms` | `2,246.8 ms` | `2,211.1 ms` | `108.18 ms` | `1.24 ms` | `0.798` | **`94.0%`** *(1.064× elapsed; 95.1% Boris)* | `4,598.8 ms` |
| **`nvcc 13.4 -O3 -arch=sm_120`** *(default nvcc math; FMA contraction enabled)* | `4,292.2 ms` | `2,135.7 ms` | `2,106.4 ms` | `48.39 ms` | `1.29 ms` | `0.849` | — | `4,294.3 ms` |

- **Exact bank-0 integer match (`f64`):** Bank 0 produces an identical 5-quadrant census (`3,234,599 / 224,698 / 431,305 / 115,289 / 188,413`) and exact `bank0_steps = 1,822,131,272` across all 1.822 billion bank-0 steps (`max_e_drift = 8.79 × 10⁻¹⁵` Faber vs `9.14 × 10⁻¹⁵` `nvcc`).

#### B. Multi-GPU Head-to-Head on 8× NVIDIA B300 SXM6 PC (`nvcc 12.8 -O3 -arch=compute_100 -code=sm_100,compute_100`)

Measured on matching **8× NVIDIA B300 SXM6 PC** nodes (`8 × 275 GiB` HBM3e, `NV18` NVSwitch, driver `595.112.07`; Faber `1.32.0` `a88e327b97` vs multi-GPU `fusion_scale.cu` compiled with **NVIDIA `nvcc` 12.8 `V12.8.93`**, `0` spills, `48` registers in `f32`, `80` registers in `f64`). Multi-GPU `fusion_scale.cu` was first verified bit-exact (`P=1` vs `P=2` in both `f32` and `f64`, plus `> 80 GB` overflow at `99.37%` saturation) on `2× NVIDIA A100-SXM4-80GB`.

| Case (`prec`, `P`, `N × banks`, `S`) | Peak HBM | Faber `gpu_busy` | `nvcc` `gpu_busy` | Faber GPU speed vs `nvcc` | Faber `exec` | `nvcc` `exec` *(different host scopes)* | Faber est. `Gsteps/s` (`exec`) | `nvcc` est. `Gsteps/s` (`exec`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `f32` `P=2` `262.1M × 40`, `S=256` | `358.8 GB` | `72.46 s` | `68.94 s` | **`95.1%`** | `37.58 s` | `34.53 s` | `121.25` | `131.96` |
| `f32` `P=4` `262.1M × 40`, `S=256` | `358.8 GB` | `72.49 s` | `68.95 s` | **`95.1%`** | `19.53 s` | `17.31 s` | `233.37` | `263.24` |
| `f32` `P=8` `262.1M × 40`, `S=256` | `358.8 GB` | `72.52 s` | `68.87 s` *(fast: `68.49 s`)* | **`95.0%`** *(fast: `94.4%`)* | `10.86 s` | `8.72 s` *(fast: `8.67 s`)* | `419.64` | `522.75` *(fast: `525.68`)* |
| **`f32` `P=8` `262.1M × 200`, `S=512`** | **`1.70 TB`** | **`710.26 s`** | **`652.31 s`** | **`91.8%`** *(first: `95.5%`, init: `111.6%`, reduce: `109.8%`)* | **`91.60 s`** | **`81.97 s`** | **`463.76`** | **`518.24`** |
| `f64` `P=2` `33.6M × 8`, `S=256` | `22.86 GB` | `68.02 s` | `64.37 s` | **`94.6%`** | `34.36 s` | `32.20 s` | `3.39` | `3.62` |
| `f64` `P=4` `33.6M × 8`, `S=256` | `22.86 GB` | `68.07 s` | `64.46 s` | **`94.7%`** | `17.36 s` | `16.14 s` | `6.72` | `7.23` |
| `f64` `P=8` `33.6M × 8`, `S=256` | `22.86 GB` | `68.17 s` | `64.54 s` | **`94.7%`** | `8.74 s` | `8.11 s` | `13.35` | `14.38` |
| **`f64` `P=8` `262.1M × 64`, `S=32`** | **`1.12 TB`** | **`642.48 s`** | **`560.31 s`** | **`87.2%`** *(Boris `step_first`+`next`: **`95.6%`**)* | **`82.03 s`** | **`70.33 s`** | **`12.75`** | **`14.88`** |

- **Exact bank-0 integer match across all 4 `f64` 8× B300 runs:** Identical 5-quadrant bank-0 census and exact `bank0_steps` (`14,581,165,304` on `33.6M × 8` for `P = 2, 4, 8`; `16,347,771,052` on `262.1M × 64, S = 32`) between Faber and `nvcc`.
- **Per-stage breakdown on the two terabyte runs:**
  - **`1.70 TB` `f32` (`200` banks, `S=512`):** Faber matches or beats `nvcc 12.8 -O3` on `init_bank_slab` (`3.38 s` vs `3.77 s`, `111.6%`) and `reduce_blocks` (`0.80 s` vs `0.88 s`, `109.8%`), hits `95.5%` on `step_first_epoch` (`355.67 s` vs `339.50 s`), and `87.9%` on `step_next_epoch` (`350.42 s` vs `308.16 s`).
  - **`1.12 TB` `f64` (`64` banks, `S=32`):** Faber hits **`95.6%`** of `nvcc` on the Boris orbit kernels (`step_first` `257.88 s` vs `248.29 s` = `96.3%`; `step_next` `282.65 s` vs `268.26 s` = `94.9%`; `reduce_blocks` `0.45 s` vs `0.42 s` = `93.6%`). The remaining gap in total `gpu_busy` (`87.2%`) comes almost entirely from `f64` `sin`/`cos` in `init_bank_slab` (`101.50 s` Faber vs `43.34 s` `nvcc` `libdevice`), which is proportionally large only because `S=32` runs just 64 steps per particle.
- **Short-run non-kernel execution gap (`f32 P=8 262.1M × 40`):** In Faber, `execution_ns` (`10.86 s`) exceeds mean per-GPU kernel time (`72.52 s / 8 = 9.06 s`) by **`1.80 s`** (`83.5%` saturation, covering allocation/zero-clear, launch setup, readback, and any cross-GPU skew), whereas the `nvcc` harness reported `exec = 8.72 s` (`98.8%` saturation, `alloc_ms = 79.7 ms`, without zero-clear or seam oracle). On the 91.6 s `1.70 TB` run, Faber's saturation rises to **`96.9%`**.

```bash
# Reproduce the multi-GPU CUDA C++ reference on any 1..8 NVIDIA GPU node (adjust -arch)
nvcc -O3 -arch=sm_120 simulations/fusion-containment/scale/reference/fusion_scale.cu -o /tmp/fs_f32
nvcc -O3 --use_fast_math -arch=sm_120 simulations/fusion-containment/scale/reference/fusion_scale.cu -o /tmp/fs_f32_fast
nvcc -O3 -DUSE_F64 -arch=sm_120 simulations/fusion-containment/scale/reference/fusion_scale.cu -o /tmp/fs_f64
# Positional args: particles steps epochs banks ripple_bps coll_bps block_size partitions
/tmp/fs_f32 33554432 256 2 6 150 0 256 1
/tmp/fs_f32 262144000 512 2 200 150 0 256 8
/tmp/fs_f64 262144000 32 2 64 150 0 256 8

# CPU-only CLI validation regression test (no GPU required)
c++ -std=c++17 -Wall -Wextra simulations/fusion-containment/scale/reference/cli_args_test.cpp -o /tmp/cli_args_test && /tmp/cli_args_test
```

### 5. Interpreting the Numbers & Architectural Context

- **Estimated roofline / compute intensity:** Each active particle-step performs roughly **~265 floating-point ops**, **7 special-function ops** (`3× sqrt`, `4× div`), and **16 scattered L1 table reads** inside a divergent early-exit loop. Applying that ~265 FLOP/step estimate to the measured step rates implies:
  - **Apple M5 Max (`40`-core):** `~6.7 TFLOPS` FP32 (~30% of estimated ~22 TFLOPS peak).
  - **NVIDIA RTX 5070:** `~8.1 TFLOPS` FP32 (~26% of 30.9 TFLOPS peak), matching default `nvcc 13.4 -O3` at `100.16%` on GPU kernel time.
  - **1× NVIDIA B300 SXM6 (`134.2M × 16`):** `~17.4 TFLOPS` GPU-only (~18–23% of estimated ~77–96 TFLOPS/GPU FP32 peak).
  - **8× NVIDIA B300 SXM6 (`262.1M × 200`, `1.70 TB`):** **`~123 TFLOPS` sustained FP32** (`~127 TFLOPS` GPU-only, i.e., `~15.4–15.9 TFLOPS/GPU`, roughly **~16–20%** of estimated 8-GPU FP32 peak at `96.9%` 8-GPU saturation).
- **Why B300 `f64` throughput is ~35× below `f32`:** NVIDIA B300 SXM6 (Blackwell Ultra) is an AI-first datacenter GPU with a reduced native FP64 rate (~1:64 of FP32, roughly `~1.2–1.5 TFLOPS` FP64/GPU, unlike H100's 1:2 FP64). Using the same ~265 FLOP/step estimate, our measured `f64` rates correspond to `~0.45 TFLOPS/GPU` on `1× B300` (`16.8M × 4`, `1.70 Gsteps/s` GPU-only) and `~3.54 TFLOPS` across 8 GPUs on `33.6M × 8, S = 256` (`13.35 Gsteps/s` exec, `97.5%` sat) or `~3.38 TFLOPS` on `262.1M × 64, S = 32` (`12.75 Gsteps/s` exec, `97.9%` sat, `max_e_drift = 3.60 × 10⁻¹⁵`) — roughly **~28–38%** of B300's estimated FP64 silicon ceiling, consistent with the RTX 5070 `f64` result (`94.0%` of `nvcc -O3`).
- **Workload parallelism & scope:** This benchmark models **ASCOT-style test-particle containment tracing** in a fixed equilibrium + 3D ripple field. After the one-time `473 KB` field-table broadcast over NVSwitch, particles integrate independently with zero mid-compute inter-GPU communication. The `96.9%–97.9%` 8-GPU saturation therefore validates single-node NVSwitch **owned-slab memory virtualization (`1.70 TB` / `6×` single-GPU HBM3e), multi-GPU scheduling, and low orchestration overhead on 80–92 s runs** — it is intentionally complementary to communication-coupled workloads in this repository (such as per-pass NVLink-synchronized inference and multi-GPU collectives) and covers single-node scale-up (`1–8 GPUs`), not multi-node RDMA.
- **Observed multi-GPU runtime characteristics (8× B300 measurements):**
  - **Fixed host discovery & teardown overhead (`wall - exec ≈ 12.4–13.1 s`):** On the 8-GPU node, non-execution wall time stayed constant across `P = 2` (`12.1–13.1 s`), `P = 4` (`12.9–13.0 s`), and `P = 8` (`12.4–13.1 s`), dominated by visible-GPU discovery (`admit_ns ≈ 4.6–5.3 s`) and context teardown rather than `O(P)`/`O(P²)` scaling.
  - **Lazy module load synchronization:** Loading a kernel module lazily on first dispatch (`cuModuleLoadDataEx`) implicitly waits for prior queued kernels on the stream, so `cold_start.cuda_driver_module_load_ns` in the `f64` runs absorbs prior `init_bank_slab` GPU time (`13.08 s` on the 64-bank run) without reducing overall GPU saturation (`97.9%`).
  - **Short-run non-kernel execution residual (`f32 P=8 262.1M×40`):** Per-GPU kernel compute scaled an exact `4.00×` (`36.23 s → 9.06 s/GPU`) while `execution_ns` was `10.86 s` (`83.5%` saturation, a `1.80 s` gap between execution wall time and mean per-GPU kernel time covering allocation/zero-clear, launch setup, readback, and cross-GPU skew); on the 91.6 s `1.70 TB` run that amortizes to `96.9%` saturation.
  - **CUDA launch-ring backpressure at `6,408` queued launches:** On `f32 P=8 262.1M×200`, `cuLaunchKernel` blocked inside `launch_submit_ns` (`50.37 s`) once the per-GPU hardware command queue filled while keeping all 8 GPUs `96.9%` busy.
  - **Build provenance:** Apple Metal measurements were recorded on `faber 1.32.0` (`f9e4407cc3`), RTX 5070 (Faber & `nvcc 13.4`) and 1× B300 measurements on `ecef59f7e3`, and 8× B300 `P = 2, 4, 8` measurements on `a88e327b97` (all NVIDIA CUDA runs include coalesced host reads `downloads ≤ 272`, on-device multi-partition zero clears, and multi-partition GPU timing).
