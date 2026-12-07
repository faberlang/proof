# Fusion Containment Simulation

Single-source 3D tokamak alpha-particle containment simulation in Faber, scaling **unchanged** from an 8 GB Apple M1 Mac Mini (Metal) through M5 Max workstations and consumer NVIDIA GPUs to an **8× NVIDIA B300 SXM6** cluster (`2.30 TB` HBM3e, `--device cuda --partitions 8`).

- **Zero source changes across hardware & partition counts:** One `.fab` file ([`scale/src/main.fab`](scale/src/main.fab)) compiles to CPU, Apple Metal, and NVIDIA CUDA (`1..8` GPUs) via one CLI flag (`--partitions P`), with a single-line `type Real = f32` / `f64` precision toggle.
- **Near-`nvcc` kernel speed at terabyte scale:** Matches hand-written CUDA C++ (`nvcc 13.4 -O3 -arch=sm_120`) at **`100.2%`** (`f32`) and **`94.0%`** (`f64`) on RTX 5070. On **8× NVIDIA B300 SXM6**, Faber sustains **`91.8%–95.1%`** of hand-written multi-GPU `nvcc 12.8 -O3` GPU compute in `f32` (up to **`1.70 TB`**, `52.43B` particles, `96.9%` 8-GPU saturation), and in `f64` reaches **`94.6%–94.7%`** on the `P = 2/4/8` ladder and **`87.2%`** total GPU (**`95.6%`** on the Boris pusher kernels) at **`1.12 TB`** (`16.78B` particles, `97.9%` 8-GPU saturation, `3.60 × 10⁻¹⁵` bank-0 energy drift).
- **Verified on every run (`mismatches = 0`):** Every run checks bank-0 population conservation and applicable drift gates alongside an independent host `f64` seam oracle sampling 16 boundary/seam particles per checked bank (bank 0, plus the final bank when `banks >= 2` for 32 checks total) with zero multi-GB slab readback.

Full tables, per-stage breakdowns, roofline notes, and the immutable 24-file `--stats-file` receipt archive live in [`scale/README.md`](scale/README.md).

---

## Headline Performance (`faber 1.32.0`, 2026-12-07)

All results below run the exact same [`scale/src/main.fab`](scale/src/main.fab) (`f32` default; one-line `type Real = f64` toggle for binary64 CUDA runs) with `epochs = 2`, `ripple_bps = 150`, `coll_bps = 0`, and `mismatches = 0`. Multi-bank `Gsteps/s` rates are estimated from `(bank0_steps × banks) / time` (see [`scale/README.md`](scale/README.md) for exact definitions).

### Cross-Hardware Scaling Ladder (Zero Source Changes)

| Hardware | Backend | Precision | Config (`N × banks`, `S`) | Total Particles | Peak VRAM | Exec (`execution_ns`) | Est. `Gsteps/s` (`exec`) | vs M1 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Apple M1** (`8`-core, `8 GB`) | Metal | `f32` | `16.8M × 4`, `S=256` | `67.1M` | `3.63 GB` | `21.99 s` | `1.33` | `1.0×` |
| **Apple M5 Max** (`32`-core, `36 GB`) | Metal | `f32` | `33.6M × 8`, `S=256` | `268.4M` | `11.56 GB` | `6.09 s` | `19.14` | `14.4×` |
| **Apple M5 Max** (`40`-core, `128 GB`) | Metal | `f32` | `33.6M × 8`, `S=256` | `268.4M` | `11.56 GB` | `4.79 s` | `24.34` | `18.3×` |
| **NVIDIA RTX 5070** (`12 GB`) | CUDA (`P=1`) | `f32` | `33.6M × 6`, `S=256` | `201.3M` | `9.42 GB` | `3.05 s` | `28.66` | `21.5×` |
| **1× NVIDIA B300 SXM6** (`275 GiB`) | CUDA (`P=1`) | `f32` | `134.2M × 16`, `S=256` | `2.15B` | `80.61 GB` | `15.27 s` | `61.10` | `45.9×` |
| **2× NVIDIA B300 SXM6** (`550 GiB`) | CUDA (`P=2`) | `f32` | `262.1M × 40`, `S=256` | `10.49B` | `358.76 GB` | `37.58 s` | `121.25` | `91.2×` |
| **4× NVIDIA B300 SXM6** (`1.10 TiB`) | CUDA (`P=4`) | `f32` | `262.1M × 40`, `S=256` | `10.49B` | `358.76 GB` | `19.53 s` | `233.37` | `175.5×` |
| **8× NVIDIA B300 SXM6** (`2.20 TiB`) | CUDA (`P=8`) | `f32` | `262.1M × 200`, `S=512` | **`52.43B`** | **`1.70 TB`** | **`91.60 s`** *(96.9% sat)* | **`463.76`** | **`348.7×`** |
| **8× NVIDIA B300 SXM6** (`2.20 TiB`) | CUDA (`P=8`) | `f64` | `33.6M × 8`, `S=256` | `268.4M` | `22.86 GB` | `8.74 s` *(97.5% sat)* | `13.35` *(3.93× vs `P=2`)* | — |
| **8× NVIDIA B300 SXM6** (`2.20 TiB`) | CUDA (`P=8`) | `f64` | `262.1M × 64`, `S=32` | **`16.78B`** | **`1.12 TB`** | **`82.03 s`** *(97.9% sat)* | **`12.75`** | — |

### Head-to-Head vs Hand-Written CUDA C++ (`nvcc`)

Compared against the corresponding 5-kernel multi-GPU CUDA C++ port in [`scale/reference/fusion_scale.cu`](scale/reference/fusion_scale.cu) (which required ~120 lines of manual `cudaSetDevice`, per-GPU streams, global offsets, and pinned async gather to scale past 1 GPU, vs `0` lines changed in Faber; the CUDA reference builds the 65×65 field table on each GPU, whereas Faber builds and broadcasts it once over NVSwitch). Summed GPU kernel time (`gpu_busy`) is the direct comparison across the corresponding kernel stages:

| Hardware & Compiler | Precision & Workload | Faber `gpu_busy` | `nvcc -O3` `gpu_busy` | Faber GPU speed vs `nvcc` | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| **RTX 5070** (`nvcc 13.4 -arch=sm_120`, 2-round avg) | `f32` `33.6M × 6` (`P=1`, `9.42 GB`) | `2,881.0 ms` | `2,885.6 ms` *(fast: `2,864.1 ms`)* | **`100.16%`** *(fast: `99.41%`)* | Boris kernels within `0.05%` |
| **RTX 5070** (`nvcc 13.4 -arch=sm_120`, 2-round avg) | `f64` `4.19M × 2` (`P=1`, `1.25 GB`) | `4,567.2 ms` | `4,292.2 ms` | **`94.0%`** *(95.1% Boris)* | Exact bank-0 match (`1.82B` steps) |
| **8× B300 SXM6** (`nvcc 12.8 -arch=compute_100`) | `f32` `262.1M × 40` (`P=2/4/8`, `358.8 GB`) | `72.46–72.52 s` | `68.87–68.95 s` *(fast: `68.49 s`)* | **`95.0%–95.1%`** *(fast: `94.4%`)* | Faber bank-0 census & drift bit-exact across `P=2, 4, 8` |
| **8× B300 SXM6** (`nvcc 12.8 -arch=compute_100`) | `f32` `262.1M × 200`, `S=512` (`P=8`, **`1.70 TB`**) | `710.26 s` | `652.31 s` | **`91.8%`** | Faber faster on `init` (`111.6%`) & `reduce` (`109.8%`) |
| **8× B300 SXM6** (`nvcc 12.8 -arch=compute_100`) | `f64` `33.6M × 8` (`P=2/4/8`, `22.86 GB`) | `68.02–68.17 s` | `64.37–64.54 s` | **`94.6%–94.7%`** | Exact bank-0 match (`14.58B` steps) |
| **8× B300 SXM6** (`nvcc 12.8 -arch=compute_100`) | `f64` `262.1M × 64`, `S=32` (`P=8`, **`1.12 TB`**) | `642.48 s` | `560.31 s` | **`87.2%`** *(**`95.6%`** Boris)* | Exact bank-0 match (`16.35B` steps); gap is `f64` `init` trig |

*(B300 SXM6 is an AI-first Blackwell Ultra GPU with a ~1:64 native FP64:FP32 hardware ratio, so `12.75–13.35 Gsteps/s` in `f64` saturates ~28–38% of B300's physical FP64 silicon at `97.5%–97.9%` 8-GPU efficiency; see [`scale/README.md`](scale/README.md) for the full roofline notes.)*

---

## Quick Start

```bash
# 1. Offline 8-GPU CUDA owned-slab placement check (no GPU required)
faber check --device cuda --partitions 8 simulations/fusion-containment/scale

# 2. Local Metal or CUDA smoke (default: 65,536 particles × 2 banks, axisymmetric conservation + 32 seam checks)
faber run --device metal simulations/fusion-containment/scale
faber run --device cuda  simulations/fusion-containment/scale

# 3. Multi-GPU CUDA scaling (identical source, 1..8 GPUs)
faber run --device cuda --partitions 8 --stats-file /tmp/fusion_p8.json \
  simulations/fusion-containment/scale -- 262144000 512 2 200 150 0

# 4. CPU smoke & checked 256-particle fixture
faber run --device cpu --threads 4 simulations/fusion-containment/smoke
faber run --device metal simulations/fusion-containment/smoke

# 5. Reproduce the multi-GPU CUDA C++ reference (adjust -arch for your GPU)
nvcc -O3 -arch=sm_120 simulations/fusion-containment/scale/reference/fusion_scale.cu -o /tmp/fs_f32
/tmp/fs_f32 33554432 256 2 6 150 0 256 1
```

---

## Physics Scope & Verification Contract

- **Algorithm:** Relativistic 3.5 MeV D–T alpha-particle Boris orbit pusher (following [Zafar & Khan, *Energy behavior of Boris algorithm*, 2021](https://doi.org/10.1088/1674-1056/abd161)) with an on-device `65 × 65` C¹ bicubic Hermite Solov'ev Grad–Shafranov magnetic equilibrium (`∇·B_pol = 0`, `0 B` H2D table upload), 18-coil 3D toroidal field ripple via exact Chebyshev angle multiplication, optional counter-PRNG pitch-angle scattering / electron-drag slowing-down, and 12-iteration bisection against a D-shaped diverted first wall.
- **Scope:** This is an **ASCOT-style test-particle containment tracer** in a prescribed equilibrium + 3D ripple field on a single-node multi-GPU host (`1–8 GPUs`, NVSwitch), not a self-consistent MHD equilibrium or gyrokinetic plasma solver. Because particles integrate independently after the one-time `473 KB` field-table broadcast, the 8× B300 runs validate **owned-slab memory virtualization (`1.70 TB` / `6×` single-GPU HBM3e), multi-GPU scheduling, and compiler PTX parity with `nvcc`**; communication-coupled collectives are benchmarked by separate workloads in this repository.
- **Verification:** Every `scale/` run verifies bank-0 exact population conservation, bank-0 energy conservation when `coll_bps = 0`, bank-0 canonical momentum conservation when `ripple_bps = 0` and `coll_bps = 0`, and an independent host `f64` seam oracle checking 16 boundary particles straddling all 8-way GPU partition seams per checked bank (bank 0, plus the final bank when `banks >= 2` → 32 seam checks total; `mismatches = 0`).

---

## Package Layout

| Path | Description |
| --- | --- |
| [`scale/`](scale/README.md) | Primary portable single-source multi-GPU engine (`src/main.fab`), full hardware ladder & `nvcc` results, and multi-GPU CUDA C++ reference ([`scale/reference/fusion_scale.cu`](scale/reference/fusion_scale.cu) + [`cli_args_test.cpp`](scale/reference/cli_args_test.cpp)) |
| [`smoke/`](smoke/src/main.fab) | Fast 256-particle fixture smoke package pinning [`fixtures/magna-256.expected`](fixtures/magna-256.expected) across CPU, Metal, and CUDA |
| [`src/`](src/main.fab) | Original multi-module Latin solver (`magna.fab`, `orbita.fab`, `fluxus.fab`, `aequilibrium.fab`, `experimentum.fab`) and native GEQDSK reader (`aeqdsk.fab`, `campus_publicus.fab`, `campus_sparc.fab`) |
| [`english/canonical.fab`](english/canonical.fab) | Converter-rendered English version of [`src/canonical.fab`](src/canonical.fab) (`faber convert --from la --to en`) |
| [`fixtures/`](fixtures/magna-256.args) | Checked 256-particle fixture and vendored public SPARC FreeGS GEQDSK equilibrium ([`fixtures/sparc-vv/`](fixtures/sparc-vv/UPSTREAM_README.md)) |
| [`reference/`](reference/orbit_baseline.py) | Independent Python NumPy and Numba `@njit` baselines and comparison harnesses for `src/{magna,orbita}.fab` |
| [`SCIENTIFIC_MODEL.md`](SCIENTIFIC_MODEL.md) | Model formulation, units, normalization, and verification criteria for `src/experimentum.fab` |
| [`PUBLISHED_EQUILIBRIUM.md`](PUBLISHED_EQUILIBRIUM.md) | Coordinate conventions, parity limits, and field probe notes for the vendored SPARC GEQDSK equilibrium |
| [`PROVENANCE.md`](PROVENANCE.md) | Data provenance and licensing notes |
