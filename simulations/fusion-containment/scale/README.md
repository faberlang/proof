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

All results below were measured on the **unchanged [`src/main.fab`](src/main.fab)** (`f32` default; single-line `type Real = f64` toggle for binary64 CUDA runs) with `epochs = 2`, `ripple_bps = 150`, `coll_bps = 0`, and **`mismatches = 0`** across all 32 host-oracle seam checks and population/conservation gates on every run. Raw `--stats-file` JSON receipts are archived under [`receipts/2026-12-07/`](receipts/2026-12-07/).

**Throughput definitions:**
- `Exec` is end-to-end device execution time (`device.execution_ns`, including on-device slab initialization, all kernel stages, and final host summary readback).
- `GPU busy` is summed hardware kernel execution time across active partitions (`device.gpu_busy_ns`).
- `Sustained Gsteps/s` is `(bank0_steps × banks) / execution_ns`; `GPU-only Gsteps/s` uses `gpu_busy_ns / partitions`.
- Multi-GPU saturation is `gpu_busy_ns / (partitions × execution_ns)`.

### 1. Common Single-Device Ladder Rung (`16.8M × 4`, `67.1M` particles, `3.63 GB`, `S = 256`, `P = 1`, `f32`)

| Hardware | Backend | Exec (`execution_ns`) | GPU busy (`gpu_busy_ns`) | Process wall | Sustained `Gsteps/s` (`exec`) | GPU-only `Gsteps/s` | vs M1 (`exec`) | Receipt |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Apple M1** (`8`-core GPU, `8 GB` unified) | Metal | `21.99 s` | `21.78 s` | `24.51 s` | `1.33` | `1.34` | `1.0×` | [`apple-m1-metal`](receipts/2026-12-07/apple-m1-metal/f32_16777216_4.json) |
| **Apple M5 Max** (`32`-core GPU, `36 GB` unified) | Metal | `1.60 s` | `1.48 s` | `3.68 s` | `18.19` | `19.66` | `13.7×` | [`apple-m5-max-32c-36g-metal`](receipts/2026-12-07/apple-m5-max-32c-36g-metal/f32_16777216_4.json) |
| **Apple M5 Max** (`40`-core GPU, `128 GB` unified) | Metal | `1.24 s` | `1.15 s` | `2.87 s` | `23.42` | `25.32` | `17.6×` | [`apple-m5-max-40c-128g-metal`](receipts/2026-12-07/apple-m5-max-40c-128g-metal/f32_16777216_4.json) |
| **NVIDIA GeForce RTX 5070** (`12 GB` GDDR7) | CUDA | `1.05 s` | `0.96 s` | `4.61 s` | `27.83` | `30.42` | `20.9×` | [`rtx-5070-cuda`](receipts/2026-12-07/rtx-5070-cuda/f32_16777216_4.json) |
| **NVIDIA B300 SXM6** (`275 GiB` HBM3e) | CUDA | **`0.64 s`** | **`0.44 s`** | `5.71 s` | **`45.58`** | **`66.04`** | **`34.3×`** | [`b300-2x-cuda`](receipts/2026-12-07/b300-2x-cuda/f32_P1_16777216_4.json) |

### 2. Single-Device Capacity Ladder (`P = 1`, `S = 256`)

| Hardware | Precision | Config (`N × banks`) | Total Particles | Peak VRAM | Exec (`execution_ns`) | GPU busy | Sustained `Gsteps/s` (`exec`) | GPU-only `Gsteps/s` | Receipt |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Apple M1** (`8 GB`, Metal) | `f32` | `16.8M × 4` | `67.1M` | `3.63 GB` | `21.99 s` | `21.78 s` | `1.33` | `1.34` | [`f32_16777216_4.json`](receipts/2026-12-07/apple-m1-metal/f32_16777216_4.json) |
| **Apple M5 Max** (`32`-core, `36 GB`, Metal) | `f32` | `33.6M × 8` | `268.4M` | `11.56 GB` | `6.09 s` | `5.87 s` | `19.14` | `19.88` | [`f32_33554432_8.json`](receipts/2026-12-07/apple-m5-max-32c-36g-metal/f32_33554432_8.json) |
| **Apple M5 Max** (`40`-core, `128 GB`, Metal) | `f32` | `33.6M × 8` | `268.4M` | `11.56 GB` | `4.79 s` | `4.60 s` | `24.34` | `25.35` | [`f32_33554432_8.json`](receipts/2026-12-07/apple-m5-max-40c-128g-metal/f32_33554432_8.json) |
| **Apple M5 Max** (`40`-core, `128 GB`, Metal) | `f32` | `67.1M × 8` | `536.9M` | `23.12 GB` | `9.86 s` | `9.48 s` | `23.66` | `24.61` | [`f32_67108864_8.json`](receipts/2026-12-07/apple-m5-max-40c-128g-metal/f32_67108864_8.json) |
| **NVIDIA RTX 5070** (`12 GB`, CUDA) | `f32` | `33.6M × 6` | `201.3M` | `9.42 GB` | `3.05 s` | `2.88 s` | `28.66` | `30.40` | [`f32_33554432_6.json`](receipts/2026-12-07/rtx-5070-cuda/f32_33554432_6.json) |
| **NVIDIA RTX 5070** (`12 GB`, CUDA) | `f64` | `4.19M × 2` | `8.4M` | `1.25 GB` | `4.59 s` | `4.56 s` | `0.79` | `0.80` | [`f64_4194304_2.json`](receipts/2026-12-07/rtx-5070-cuda/f64_4194304_2.json) |
| **NVIDIA B300 SXM6** (`275 GiB`, CUDA) | `f32` | `33.6M × 6` | `201.3M` | `9.42 GB` | `1.59 s` | `1.32 s` | `55.03` | `66.10` | [`f32_P1_33554432_6.json`](receipts/2026-12-07/b300-2x-cuda/f32_P1_33554432_6.json) |
| **NVIDIA B300 SXM6** (`275 GiB`, CUDA) | `f32` | `67.1M × 8` | `536.9M` | `23.12 GB` | `4.18 s` | `3.55 s` | `55.87` | `65.66` | [`f32_P1_67108864_8.json`](receipts/2026-12-07/b300-2x-cuda/f32_P1_67108864_8.json) |
| **NVIDIA B300 SXM6** (`275 GiB`, CUDA) | `f32` | `134.2M × 16` | `2.15B` | `80.61 GB` | `15.27 s` | `14.21 s` | **`61.10`** | **`65.68`** | [`f32_P1_134217728_16.json`](receipts/2026-12-07/b300-2x-cuda/f32_P1_134217728_16.json) |
| **NVIDIA B300 SXM6** (`275 GiB`, CUDA) | `f64` | `16.8M × 4` | `67.1M` | `7.13 GB` | `17.45 s` | `17.15 s` | `1.67` | `1.70` | [`f64_P1_16777216_4.json`](receipts/2026-12-07/b300-2x-cuda/f64_P1_16777216_4.json) |

### 3. Multi-GPU `owned-slab` Scaling (`P = 2, 4, 8`) & Terabyte Saturation on 8× NVIDIA B300 SXM6

Measured on an **8× NVIDIA B300 SXM6 PC** node (`8 × 275 GiB` = `2.30 TB` aggregate HBM3e, `NV18` full 8×8 NVSwitch mesh with `56/56` active `peer` links, CUDA driver `595.112.07`). Every multi-GPU run cleared 100% of owned slabs on-device (`0.0 ms` host zero-upload), issued `0 B` of host-staged particle/slab transfers, and matched `bank0_census`, `max_e_drift`, and `max_pphi_drift` bit-for-bit across `P = 2, 4, 8` with `mismatches = 0`.

#### `f32` Strong Scaling (`262.1M × 40`, `10.49B` particles, `358.8 GB`) + `1.70 TB` Saturation

| `--partitions` | Config (`N × banks`, `S`) | Total Particles | Peak HBM (per GPU) | Exec (`execution_ns`) | Process wall | GPU busy (sum / avg) | Saturation | Speedup vs `P=2` | Sustained `Gsteps/s` (`exec`) | Receipt |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `2` | `262.1M × 40`, `S=256` | `10.49B` | `358.76 GB` (`179.38 GB`) | `37.58 s` | `50.68 s` | `72.46 s` / `36.23 s` | `96.4%` | `1.00×` | `121.25` | [`f32_P2_262144000_40.json`](receipts/2026-12-07/b300-8x-cuda/f32_P2_262144000_40.json) |
| `4` | `262.1M × 40`, `S=256` | `10.49B` | `358.76 GB` (`89.69 GB`) | `19.53 s` | `32.40 s` | `72.49 s` / `18.12 s` | `92.8%` | `1.92×` *(2.00× GPU)* | `233.37` | [`f32_P4_262144000_40.json`](receipts/2026-12-07/b300-8x-cuda/f32_P4_262144000_40.json) |
| `8` | `262.1M × 40`, `S=256` | `10.49B` | `358.77 GB` (`44.85 GB`) | `10.86 s` | `23.87 s` | `72.52 s` / `9.06 s` | `83.5%` | `3.46×` *(4.00× GPU)* | `419.64` | [`f32_P8_262144000_40.json`](receipts/2026-12-07/b300-8x-cuda/f32_P8_262144000_40.json) |
| **`8`** | **`262.1M × 200`, `S=512`** | **`52.43B`** | **`1,700.95 GB`** (`212.62 GB`) | **`91.60 s`** | **`103.99 s`** | **`710.26 s` / `88.78 s`** | **`96.9%`** | — | **`463.76`** *(42.48T steps)* | [`f32_P8_262144000_200_S512.json`](receipts/2026-12-07/b300-8x-cuda/f32_P8_262144000_200_S512.json) |

- **End-to-end ladder span (`f32`, unchanged source):** `1.33 Gsteps/s` (`Apple M1`, `3.63 GB`) → **`463.76 Gsteps/s`** (`8× NVIDIA B300`, `1.70 TB`, `52.43B` particles) = **`348.7×`** sustained execution throughput (**`357×`** GPU-only).
- **1.70 TB run diagnostics:** `1,700.94 GB` cleared directly on-device (`transfer_write_api_ns = 0 ms`), `272` coalesced D2H reads (`41.4 ms` API overhead beyond the 8 completion waits), `473.2 KB` NVSwitch `peer` traffic (only the 65×65 field table), `mismatches = 0` (`max_e_drift = 7.45e-6`).

#### `f64` Strong Scaling (`33.6M × 8`, `268.4M` particles, `22.86 GB`) + `1.12 TB` Saturation

| `--partitions` | Config (`N × banks`, `S`) | Total Particles | Peak HBM (per GPU) | Exec (`execution_ns`) | Process wall | GPU busy (sum / avg) | Saturation | Speedup vs `P=2` | Sustained `Gsteps/s` (`exec`) | Receipt |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `2` | `33.6M × 8`, `S=256` | `268.4M` | `22.86 GB` (`11.43 GB`) | `34.36 s` | `46.42 s` | `68.02 s` / `34.01 s` | `99.0%` | `1.00×` | `3.39` | [`f64_P2_33554432_8.json`](receipts/2026-12-07/b300-8x-cuda/f64_P2_33554432_8.json) |
| `4` | `33.6M × 8`, `S=256` | `268.4M` | `22.86 GB` (`5.71 GB`) | `17.36 s` | `30.32 s` | `68.07 s` / `17.02 s` | `98.0%` | `1.98×` | `6.72` | [`f64_P4_33554432_8.json`](receipts/2026-12-07/b300-8x-cuda/f64_P4_33554432_8.json) |
| `8` | `33.6M × 8`, `S=256` | `268.4M` | `22.86 GB` (`2.86 GB`) | `8.74 s` | `21.88 s` | `68.17 s` / `8.52 s` | `97.5%` | **`3.93×`** *(98.3% linear)* | `13.35` | [`f64_P8_33554432_8.json`](receipts/2026-12-07/b300-8x-cuda/f64_P8_33554432_8.json) |
| **`8`** | **`262.1M × 64`, `S=32`** | **`16.78B`** | **`1,118.09 GB`** (`139.76 GB`) | **`82.03 s`** | **`94.56 s`** | **`642.48 s` / `80.31 s`** | **`97.9%`** | — | **`12.75`** *(1.05T steps)* | [`f64_P8_262144000_64_S32.json`](receipts/2026-12-07/b300-8x-cuda/f64_P8_262144000_64_S32.json) |

- **1.12 TB `f64` diagnostics:** `1,118.08 GB` cleared directly on-device (`0.0 ms` host write), `272` coalesced D2H reads (`20.2 ms` API overhead), `max_e_drift = 3.60 × 10⁻¹⁵` (`9.92 × 10⁻¹⁵` on the `S=256` ladder), `mismatches = 0`. *(Note: B300 SXM6 is a Blackwell Ultra part with ~1/64 FP64:FP32 throughput, matching the measured ~1.70 Gsteps/s/GPU in `f64`.)*

### 4. Observed Multi-GPU Runtime Characteristics (8× B300 Receipts)

- **Fixed host discovery & teardown overhead (`wall - exec ≈ 12.4–13.1 s`):** On the 8-GPU node, non-execution wall time stayed constant across `P = 2` (`12.1–13.1 s`), `P = 4` (`12.9–13.0 s`), and `P = 8` (`12.4–13.1 s`), dominated by visible-GPU discovery (`admit_ns ≈ 4.6–5.3 s`) and context teardown rather than `O(P)`/`O(P²)` scaling.
- **Lazy module load synchronization:** Loading a kernel module lazily on first dispatch (`cuModuleLoadDataEx`) implicitly waits for prior queued kernels on the stream, so `cold_start.cuda_driver_module_load_ns` in the `f64` receipts absorbs prior `init_bank_slab` GPU time (`13.08 s` on the 64-bank run) without reducing overall GPU saturation (`97.9%`).
- **Serial multi-GPU slab allocation on short runs:** On `f32 P=8 262.1M×40`, per-GPU kernel compute scaled an exact `4.00×` (`36.23 s → 9.06 s/GPU`) while `execution_ns` was `10.86 s` (`83.5%` saturation) due to ~`1.8 s` of serial multi-partition allocation/launch setup; on the 91.6 s `1.70 TB` run that amortizes to `96.9%` saturation.
- **CUDA launch-ring backpressure at `6,408` queued launches:** On `f32 P=8 262.1M×200`, `cuLaunchKernel` blocked inside `launch_submit_ns` (`50.37 s`) once the per-GPU hardware command queue filled while keeping all 8 GPUs `96.9%` busy.
- **Apple Silicon receipts note:** The Apple Metal receipts (`apple-m1-metal`, `apple-m5-max-*`) were recorded on an earlier `1.32.0` commit prior to host read-ahead coalescing (`downloads` scales with `[N/256]` blocks on Metal unified memory with minimal wall impact); all NVIDIA CUDA receipts (`rtx-5070-cuda`, `b300-2x-cuda`, `b300-8x-cuda`) include coalesced reads (`downloads ≤ 272`), on-device multi-partition zero clears, and multi-partition GPU timing.
