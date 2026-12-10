# Fusion Containment Simulation

Single-source 3D tokamak alpha-particle containment simulation in Faber, scaling **unchanged** from an 8 GB Apple M1 Mac Mini (Metal) through M5 Max workstations and consumer NVIDIA GPUs to an **8× NVIDIA B300 SXM6** cluster (`2.30 TB` HBM3e, `--device cuda --partitions 8`).

- **Zero source changes across hardware & partition counts:** One `.fab` file ([`src/main.fab`](src/main.fab)) compiles to CPU, Apple Metal, and NVIDIA CUDA (`1..8` GPUs) via one CLI flag (`--partitions P`), with a single-line `type Real = f32` / `f64` precision toggle on line 45.
- **Near-`nvcc` kernel speed at terabyte scale:** Matches hand-written CUDA C++ (`nvcc 13.4 -O3 -arch=sm_120`) at **`100.2%`** (`f32`) and **`94.0%`** (`f64`) on RTX 5070. On **8× NVIDIA B300 SXM6**, Faber sustains **`91.8%–95.1%`** of hand-written multi-GPU `nvcc 12.8 -O3` GPU compute in `f32` (up to **`1.70 TB`**, `52.43B` particles, `96.9%` 8-GPU saturation), and in `f64` reaches **`94.6%–94.7%`** on the `P = 2/4/8` ladder and **`87.2%`** total GPU (**`95.6%`** on the Boris pusher kernels) at **`1.12 TB`** (`16.78B` particles, `97.9%` 8-GPU saturation, `3.60 × 10⁻¹⁵` bank-0 energy drift).
- **Verified on every run (`mismatches = 0`):** Every run checks bank-0 population conservation and applicable drift gates alongside an independent host `f64` seam oracle sampling 16 boundary/seam particles per checked bank (bank 0, plus the final bank when `banks >= 2` for 32 checks total) with zero multi-GB slab readback.

The complete 24-file raw `--stats-file` JSON archive for all hardware tiers is preserved at immutable commit [`5991a31`](https://github.com/faberlang/proof/tree/5991a319828229e37ca3d2b48e5da0f59420c965/simulations/fusion-containment/scale/receipts/2026-12-07).

---

## Headline Performance (`faber 1.32.0`, 2026-12-07)

All results below run the unchanged [`src/main.fab`](src/main.fab) (`f32` default; single-line `type Real = f64` toggle for binary64 CUDA runs) using `--stats-file` with `epochs = 2`, `ripple_bps = 150`, `coll_bps = 0`, and **`mismatches = 0`**.

**Throughput definitions:**
- `Exec` is end-to-end device execution time (`device.execution_ns`, including on-device slab initialization, all kernel stages, and final host summary readback).
- `GPU busy` is summed hardware kernel execution time across active partitions (`device.gpu_busy_ns`).
- `Est. Gsteps/s` rates are estimated multi-bank step rates computed as `(bank0_steps × banks) / execution_ns` (or `gpu_busy_ns / partitions`), using bank 0's reported step count (all banks draw from the same distribution with distinct seeds; block totals are accumulated in the active `Real` precision before host summation, so exact integer step totals hold for the documented `f64` runs and for `f32` runs whose 256-particle block sums stay within `2²⁴`).
- Multi-GPU saturation is `gpu_busy_ns / (partitions × execution_ns)`.

### 1. Cross-Hardware Scaling Ladder (Zero Source Changes)

| Hardware | Backend | Precision | Config (`N × banks`, `S`) | Total Particles | Peak VRAM | Exec (`execution_ns`) | GPU busy (`gpu_busy_ns`) | Est. `Gsteps/s` (`exec`) | vs M1 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Apple M1** (`8`-core, `8 GB`) | Metal | `f32` | `16.8M × 4`, `S=256` | `67.1M` | `3.63 GB` | `21.99 s` | `21.78 s` | `1.33` | `1.0×` |
| **Apple M5 Max** (`32`-core, `36 GB`) | Metal | `f32` | `33.6M × 8`, `S=256` | `268.4M` | `11.56 GB` | `6.09 s` | `5.87 s` | `19.14` | `14.4×` |
| **Apple M5 Max** (`40`-core, `128 GB`) | Metal | `f32` | `33.6M × 8`, `S=256` | `268.4M` | `11.56 GB` | `4.79 s` | `4.60 s` | `24.34` | `18.3×` |
| **Apple M5 Max** (`40`-core, `128 GB`) | Metal | `f32` | `67.1M × 8`, `S=256` | `536.9M` | `23.12 GB` | `9.86 s` | `9.48 s` | `23.66` | `17.8×` |
| **NVIDIA RTX 5070** (`12 GB`) | CUDA (`P=1`) | `f32` | `33.6M × 6`, `S=256` | `201.3M` | `9.42 GB` | `3.05 s` | `2.88 s` | `28.66` | `21.5×` |
| **NVIDIA RTX 5070** (`12 GB`) | CUDA (`P=1`) | `f64` | `4.19M × 2`, `S=256` | `8.4M` | `1.25 GB` | `4.59 s` | `4.56 s` | `0.79` | — |
| **1× NVIDIA B300 SXM6** (`275 GiB`) | CUDA (`P=1`) | `f32` | `134.2M × 16`, `S=256` | `2.15B` | `80.61 GB` | `15.27 s` | `14.21 s` | `61.10` | `45.9×` |
| **1× NVIDIA B300 SXM6** (`275 GiB`) | CUDA (`P=1`) | `f64` | `16.8M × 4`, `S=256` | `67.1M` | `7.13 GB` | `17.45 s` | `17.15 s` | `1.67` | — |
| **2× NVIDIA B300 SXM6** (`550 GiB`) | CUDA (`P=2`) | `f32` | `262.1M × 40`, `S=256` | `10.49B` | `358.76 GB` | `37.58 s` | `72.46 s` *(96.4% sat)* | `121.25` | `91.2×` |
| **4× NVIDIA B300 SXM6** (`1.10 TiB`) | CUDA (`P=4`) | `f32` | `262.1M × 40`, `S=256` | `10.49B` | `358.76 GB` | `19.53 s` | `72.49 s` *(92.8% sat)* | `233.37` | `175.5×` |
| **8× NVIDIA B300 SXM6** (`2.20 TiB`) | CUDA (`P=8`) | `f32` | `262.1M × 40`, `S=256` | `10.49B` | `358.77 GB` | `10.86 s` | `72.52 s` *(83.5% sat)* | `419.64` | `315.5×` |
| **8× NVIDIA B300 SXM6** (`2.20 TiB`) | CUDA (`P=8`) | `f32` | `262.1M × 200`, `S=512` | **`52.43B`** | **`1.70 TB`** | **`91.60 s`** | **`710.26 s`** *(**96.9% sat**)* | **`463.76`** | **`348.7×`** |
| **8× NVIDIA B300 SXM6** (`2.20 TiB`) | CUDA (`P=8`) | `f64` | `33.6M × 8`, `S=256` | `268.4M` | `22.86 GB` | `8.74 s` | `68.17 s` *(97.5% sat)* | `13.35` *(3.93× vs `P=2`)* | — |
| **8× NVIDIA B300 SXM6** (`2.20 TiB`) | CUDA (`P=8`) | `f64` | `262.1M × 64`, `S=32` | **`16.78B`** | **`1.12 TB`** | **`82.03 s`** | **`642.48 s`** *(**97.9% sat**)* | **`12.75`** | — |

### 2. Common Single-Device Rung (`16.8M × 4`, `67.1M` particles, `3.63 GB`, `S = 256`, `P = 1`, `f32`)

| Hardware | Backend | Exec (`execution_ns`) | GPU busy (`gpu_busy_ns`) | Process wall | Est. `Gsteps/s` (`exec`) | GPU-only `Gsteps/s` | vs M1 (`exec`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Apple M1** (`8`-core, `8 GB`) | Metal | `21.99 s` | `21.78 s` | `24.51 s` | `1.33` | `1.34` | `1.0×` |
| **Apple M5 Max** (`32`-core, `36 GB`) | Metal | `1.60 s` | `1.48 s` | `3.68 s` | `18.19` | `19.66` | `13.7×` |
| **Apple M5 Max** (`40`-core, `128 GB`) | Metal | `1.24 s` | `1.15 s` | `2.87 s` | `23.42` | `25.32` | `17.6×` |
| **NVIDIA RTX 5070** (`12 GB`) | CUDA | `1.05 s` | `0.96 s` | `4.61 s` | `27.83` | `30.42` | `20.9×` |
| **NVIDIA B300 SXM6** (`275 GiB`) | CUDA | **`0.64 s`** | **`0.44 s`** | `5.71 s` | **`45.58`** | **`66.04`** | **`34.3×`** |

### 3. Head-to-Head vs Hand-Written Multi-GPU CUDA C++ (`nvcc`)

Compared against the corresponding 5-kernel multi-GPU CUDA C++ port in [`reference/fusion_scale.cu`](reference/fusion_scale.cu) (which required ~120 lines of manual `cudaSetDevice`, per-GPU streams, global offsets, and pinned async gather to scale past 1 GPU, vs `0` lines changed in Faber; the CUDA reference builds the 65×65 field table per GPU, whereas Faber builds and broadcasts it once over NVSwitch). Summed GPU kernel time (`gpu_busy`) is the direct apples-to-apples comparison across the corresponding kernel stages; host `exec` times cover different scopes (Faber includes runtime module load, on-device zero-clear, and readback, whereas the `nvcc` harness omits zero-clear and the host seam oracle).

#### Single-GPU Interleaved Head-to-Head on NVIDIA RTX 5070 (`nvcc 13.4 -O3 -arch=sm_120`, 2-round avg, `0` spills)

| Workload | Route | `gpu_busy` (2-round avg) | `step_first` + `step_next` | Est. GPU-only `Gsteps/s` | Faber GPU speed vs `nvcc` | Harness `exec` *(different scopes)* |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `f32` `33.6M × 6` (`9.42 GB`) | **Faber (`1.32.0`, `ecef59f7e3`)** | **`2,881.0 ms`** | `2,842.5 ms` | **`30.37`** | — | `3,054.6 ms` |
| `f32` `33.6M × 6` (`9.42 GB`) | `nvcc 13.4 -O3 -arch=sm_120` *(default math)* | `2,885.6 ms` | `2,841.2 ms` | `30.32` | **`100.16%`** *(Boris within `0.05%`)* | `2,892.2 ms` |
| `f32` `33.6M × 6` (`9.42 GB`) | `nvcc 13.4 -O3 --use_fast_math -arch=sm_120` | `2,864.1 ms` | `2,833.8 ms` | `30.55` | **`99.41%`** | `2,871.0 ms` |
| `f64` `4.19M × 2` (`1.25 GB`) | **Faber (`1.32.0`, `ecef59f7e3`)** | `4,567.2 ms` | `4,457.9 ms` | `0.798` | **`94.0%`** *(95.1% Boris)* | `4,598.8 ms` |
| `f64` `4.19M × 2` (`1.25 GB`) | `nvcc 13.4 -O3 -arch=sm_120` *(default math)* | `4,292.2 ms` | `4,242.1 ms` | `0.849` | — | `4,294.3 ms` |

#### Multi-GPU Head-to-Head on 8× NVIDIA B300 SXM6 PC (`nvcc 12.8 -O3 -arch=compute_100 -code=sm_100,compute_100`, `0` spills)

Measured on matching **8× NVIDIA B300 SXM6 PC** nodes (`2.30 TB` HBM3e, `NV18` NVSwitch, `56/56` active `peer` links, driver `595.112.07`, Faber `1.32.0` `a88e327b97`). Multi-GPU `fusion_scale.cu` was verified bit-exact (`P=1` vs `P=2` in `f32`/`f64`, plus `> 80 GB` overflow at `99.37%` sat) on `2× NVIDIA A100-SXM4-80GB` before running on 8× B300.

| Case (`prec`, `P`, `N × banks`, `S`) | Peak HBM | Faber `gpu_busy` | `nvcc` `gpu_busy` | Faber GPU speed vs `nvcc` | Faber `exec` | `nvcc` `exec` *(different scopes)* | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `f32 P=2` `262.1M × 40`, `S=256` | `358.8 GB` | `72.46 s` | `68.94 s` | **`95.1%`** | `37.58 s` | `34.53 s` | `96.4%` Faber sat |
| `f32 P=4` `262.1M × 40`, `S=256` | `358.8 GB` | `72.49 s` | `68.95 s` | **`95.1%`** | `19.53 s` | `17.31 s` | `1.92×` exec / `2.00×` GPU vs `P=2` |
| `f32 P=8` `262.1M × 40`, `S=256` | `358.8 GB` | `72.52 s` | `68.87 s` *(fast: `68.49 s`)* | **`95.0%`** *(fast: `94.4%`)* | `10.86 s` | `8.72 s` *(fast: `8.67 s`)* | Faber bank-0 census & drift bit-exact across `P=2, 4, 8` |
| **`f32 P=8` `262.1M × 200`, `S=512`** | **`1.70 TB`** | **`710.26 s`** | **`652.31 s`** | **`91.8%`** | **`91.60 s`** | **`81.97 s`** | Faber faster on `init` (`111.6%`) & `reduce` (`109.8%`); `95.5%` on `step_first` |
| `f64 P=2` `33.6M × 8`, `S=256` | `22.86 GB` | `68.02 s` | `64.37 s` | **`94.6%`** | `34.36 s` | `32.20 s` | Exact bank-0 match (`14.58B` steps) |
| `f64 P=4` `33.6M × 8`, `S=256` | `22.86 GB` | `68.07 s` | `64.46 s` | **`94.7%`** | `17.36 s` | `16.14 s` | `1.98×` vs `P=2` |
| `f64 P=8` `33.6M × 8`, `S=256` | `22.86 GB` | `68.17 s` | `64.54 s` | **`94.7%`** | `8.74 s` | `8.11 s` | **`3.93×`** vs `P=2` (`98.3%` linear) |
| **`f64 P=8` `262.1M × 64`, `S=32`** | **`1.12 TB`** | **`642.48 s`** | **`560.31 s`** | **`87.2%`** *(**`95.6%`** Boris)* | **`82.03 s`** | **`70.33 s`** | Exact bank-0 match (`16.35B` steps); gap is `f64` `init` trig (`101.5 s` vs `43.3 s`) |

---

## Running & CLI Reference

```bash
# 1. Offline 8-GPU CUDA owned-slab placement audit (runs on any machine, no GPU needed)
faber check --device cuda --partitions 8 simulations/fusion-containment

# 2. Local Metal or CUDA run (defaults: 65,536 particles × 2 banks, axisymmetric control)
faber run --device metal simulations/fusion-containment
faber run --device cuda  simulations/fusion-containment

# 3. Multi-GPU CUDA scaling (identical source, 1..8 GPUs)
faber run --device cuda --partitions 8 --stats-file /tmp/fusion_p8.json \
  simulations/fusion-containment -- 262144000 512 2 200 150 0

# 4. Fast corpus smoke (256 particles × 2 epochs × 16 steps; CPU, Metal, or CUDA)
faber run --device cpu --threads 4 simulations/fusion-containment/smoke
faber run --device metal           simulations/fusion-containment/smoke

# 5. Head-to-head CUDA C++ reference builds (adjust -arch for your GPU) + CPU-only CLI tests
nvcc -O3 -arch=sm_120 simulations/fusion-containment/reference/fusion_scale.cu -o /tmp/fs_f32
nvcc -O3 --use_fast_math -arch=sm_120 simulations/fusion-containment/reference/fusion_scale.cu -o /tmp/fs_f32_fast
nvcc -O3 -DUSE_F64 -arch=sm_120 simulations/fusion-containment/reference/fusion_scale.cu -o /tmp/fs_f64
c++ -std=c++17 -Wall -Wextra simulations/fusion-containment/reference/cli_args_test.cpp -o /tmp/cli_args_test && /tmp/cli_args_test

# 6. Single-GPU interleaved head-to-head (2 rounds; f32 requires >= 12 GB VRAM for 9.42 GB peak)
for r in 1 2; do
  faber run --device cuda --stats-file "/tmp/faber_f32_r${r}.json" \
    simulations/fusion-containment -- 33554432 256 2 6 150 0
  /tmp/fs_f32      33554432 256 2 6 150 0 256 1
  /tmp/fs_f32_fast 33554432 256 2 6 150 0 256 1
done

# 7. Single-GPU f64 head-to-head (requires >= 2 GB VRAM for 1.25 GB peak; flip line 45 of src/main.fab to `type Real = f64`)
for r in 1 2; do
  faber run --device cuda --stats-file "/tmp/faber_f64_r${r}.json" \
    simulations/fusion-containment -- 4194304 256 2 2 150 0
  /tmp/fs_f64 4194304 256 2 2 150 0 256 1
done
```

**VRAM requirements for head-to-head routes:** The `f32` `33.6M × 6` rung requires at least **12 GB VRAM** (`9.42 GB` resident peak), the `f64` `4.19M × 2` rung requires at least **2 GB VRAM** (`1.25 GB` peak), and the 8× B300 `262.1M × 40` / `× 200` / `f64 × 64` rungs require **359 GB / 1.70 TB / 1.12 TB** aggregate HBM across `P = 2..8` GPUs. On smaller GPUs, scale `particles` or `banks` down using the formula below.

**Positional arguments for `simulations/fusion-containment`:**

| Arg | Default | Range | Description |
| --- | ---: | --- | --- |
| `particles` | `65536` | multiple of `2048` in `[2048, 262144000]` | Particles per owned-slab bank |
| `steps` | `250` | `[1, 50000]` | Relativistic Boris steps per epoch |
| `epochs` | `2` | `[1, 64]` | Ping-pong epochs per bank |
| `banks` | `2` | `[1, 512]` | Resident particle banks in VRAM |
| `ripple_bps` | `0` | `[0, 1000]` | 18-coil 3D TF ripple in basis points (`150` = `1.5%`) |
| `coll_bps` | `0` | `[0, 1000]` | Pitch-angle + slowing-down collision strength in bps |

Estimated resident VRAM is `((8 * banks + 20) * sizeof(Real) + 8) * particles` bytes. Flip `type Real = f32` to `type Real = f64` on line 45 of [`src/main.fab`](src/main.fab) to switch the entire pipeline to IEEE binary64 on CPU or CUDA.

---

## Physics, Roofline & Scope Notes

- **Physics & verification contract:** Relativistic 3.5 MeV D–T alpha-particle Boris orbit pusher ([Zafar & Khan, 2021](https://doi.org/10.1088/1674-1056/abd161)) over an on-device `65 × 65` C¹ bicubic Hermite Solov'ev Grad–Shafranov equilibrium (`∇·B_pol = 0`, `0 B` H2D), 18-coil 3D Chebyshev TF ripple, optional counter-PRNG pitch-angle scattering / slowing-down, and 12-iteration bisection against a D-shaped diverted first wall. Every run verifies bank-0 exact population conservation, bank-0 energy conservation when `coll_bps = 0`, bank-0 canonical momentum conservation when `ripple_bps = 0` and `coll_bps = 0`, and an independent host `f64` seam oracle checking 16 boundary particles straddling all 8-way GPU partition seams per checked bank (bank 0, plus the final bank when `banks >= 2` → 32 seam checks total; `mismatches = 0`).
- **Estimated roofline:** Each active particle-step performs roughly **~265 FLOPs**, **7 special-function ops** (`3× sqrt`, `4× div`), and **16 scattered L1 table reads** inside a divergent early-exit loop. Measured rates imply ~`6.7 TFLOPS` on M5 Max 40-core (~30% of estimated ~22 TFLOPS peak), ~`8.1 TFLOPS` on RTX 5070 (~26% of 30.9 TFLOPS peak, matching `nvcc 13.4 -O3`), ~`17.4 TFLOPS` on 1× B300, and **~`123 TFLOPS` sustained FP32** across 8× B300 at `1.70 TB` (`~16–20%` of estimated 8-GPU peak at `96.9%` saturation).
- **Why B300 `f64` is ~35× below `f32`:** B300 SXM6 (Blackwell Ultra) is an AI-first datacenter GPU with a reduced native FP64 rate (~1:64 of FP32, roughly `~1.2–1.5 TFLOPS` FP64/GPU, unlike H100's 1:2 FP64). Our measured `f64` rates correspond to `~0.45 TFLOPS/GPU` on 1× B300 and `~3.38–3.54 TFLOPS` across 8× B300 (~28–38% of estimated FP64 silicon peak at `97.5%–97.9%` 8-GPU saturation).
- **Workload parallelism & runtime notes:** This is an **ASCOT-style test-particle tracer** on a single-node NVSwitch host (`1–8 GPUs`, `2.30 TB` HBM3e); particles integrate independently after the one-time `473 KB` field-table broadcast, validating owned-slab memory virtualization, multi-GPU scheduling, and PTX codegen parity with `nvcc` (communication-coupled collectives are benchmarked by separate workloads in this repository). On the 8-GPU node, fixed host discovery/teardown (`wall - exec`) stayed flat at `12.4–13.1 s` across `P = 2, 4, 8`; on the 10.86 s `f32 P=8 40-bank` run the `1.80 s` gap between `execution_ns` and mean per-GPU kernel time (`9.06 s`) yields `83.5%` saturation, which amortizes to `96.9%` on the 91.6 s `1.70 TB` run.
- **Build provenance:** Apple Metal runs used `faber 1.32.0` (`f9e4407cc3`), RTX 5070 and 1× B300 runs used `ecef59f7e3`, and 8× B300 `P = 2, 4, 8` runs used `a88e327b97`.

---

## Directory Layout

| Path | Purpose |
| --- | --- |
| [`faber.toml`](faber.toml) | Primary package manifest (`fusion-containment`) |
| [`src/main.fab`](src/main.fab) | Single-source multi-GPU engine (`f32` / `f64`, CPU / Metal / CUDA `1..8` GPUs) |
| [`smoke/`](smoke/src/main.fab) | Fast deterministic corpus smoke (`fusion-containment/smoke`) driving the exact kernels from `src/main.fab` |
| [`reference/fusion_scale.cu`](reference/fusion_scale.cu) | Multi-GPU CUDA C++ (`nvcc`) reference implementation |
| [`reference/cli_args.hpp`](reference/cli_args.hpp) & [`reference/cli_args_test.cpp`](reference/cli_args_test.cpp) | Strict CLI parser/validator and CPU-only regression suite |
