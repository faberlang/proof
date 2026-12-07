# Multi-GPU NVLink FP64 Stencil (`nvlink-stencil`)

Single-source 2D native-FP64 5-point diffusion PDE flattened to 1D (`W = 65,536`, `512 KB` per-row halo) designed to exercise multi-GPU owned-slab halo exchange (`--device cuda --partitions 1|2|4|8`) with zero MPI, zero NCCL boilerplate, and an exact analytical binary64 oracle.

- **Source:** [`src/main.fab`](src/main.fab) (119 lines)
- **Corpus smoke:** [`smoke/src/main.fab`](smoke/src/main.fab) (`64 × 65,536`, `4` steps, verifies all `21` 8-way partition seams to `max-err 0.0`)

---

## Analytical Oracle & Halo Structure

1. **Checkerboard eigenmode (`0.0` exact binary64 error):**
   - Initializes `u_0(r, c) = (-1)^(r + c)` in `{+1.0, -1.0}` and iterates the 5-point stencil `u_{t+1} = u_t + 0.25 * (avg_4(u_t) - u_t)` over ping-pong `tensor<f64, [N]>` buffers.
   - Every interior cell (`steps < r < rows - steps`) decays by an exact power of two: `u_T(r, c) = (-1)^(r + c) * (0.5)^T` (bit-exact in IEEE binary64 up to `T = 500`).
   - After `steps` iterations, the host checks up to **21 interior cells** straddling every 8-way partition seam (`r = k * rows / 8 + dr` for `k = 1..7`, `dr ∈ {-1, 0, +1}`) and exits non-zero if any error exceeds `1e-12` or if `checked == 0`.
2. **Bounded rank-1 clamped-shift halo (`512 KB` per boundary):**
   - `step_diffuse` reads `src.shift([-65536]).edge<clamp>()`, `src.shift([65536]).edge<clamp>()`, `src.shift([-1]).edge<clamp>()`, and `src.shift([1]).edge<clamp>()`.
   - Under `--device cuda --partitions P`, the placement planner proves a bounded rank-1 halo (`align_rows = 1`, `512 KB` halo per inter-GPU seam) so each GPU owns `1/P` of the ping-pong state plus its boundary halo rows.

---

## Running

CLI operands: `<steps> <rows>`
- `steps`: even integer `>= 2` (and `steps < rows / 2 - 1` so interior seam rows remain outside the clamped boundary wave)
- `rows`: integer `>= 16` (`rows = 32,760` → `2,146,959,360` FP64 cells = `34.35 GB` ping-pong state)

```bash
# 1. Corpus smoke (multi-threaded CPU, 64 x 65,536, 4 steps, 21 seams)
faber run --device cpu --threads 4 simulations/nvlink-stencil/smoke

# 2. Single-GPU CUDA run (up to 8,192 rows = 8.59 GB on a 12 GB GPU)
faber run --device cuda --stats-file /tmp/stencil.json simulations/nvlink-stencil -- 50 8192

# 3. Multi-GPU CUDA scaling (identical .fab source)
faber run --device cuda --partitions 8 --stats-file /tmp/stencil_p8.json simulations/nvlink-stencil -- 120 32760

# 4. Offline 8-partition CUDA planner audit (no GPU required)
faber check --device cuda --partitions 8 simulations/nvlink-stencil
```

*Note:* Both `nvlink-stencil` and `global-flood` use native IEEE binary64 (`f64`). Apple Metal has no native `f64` hardware, so Apple Silicon runs use `--device cpu`; GPU acceleration targets NVIDIA CUDA (`sm_80+`).

---

## Measured Baselines (`faber 1.32.0`, 2026-12-07)

Steady-state per-step slope across paired `--stats-file` runs (`n_lo` vs `n_hi`), with `mismatches = 0` and `max-err = 0.0` on every rung (`16 B/cell` effective bandwidth: 1 `f64` read + 1 `f64` write per step):

| Hardware | Backend | Config (`rows × 65,536`) | Cells | Peak State | Steady `ms/step` | Throughput | Effective BW | Seam Oracle |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Apple M5 Max** (`14` CPU threads) | CPU | `64 × 65,536` | `4.2M` | `0.07 GB` | `3.251 ms` | `1.29 Gcells/s` | `20.6 GB/s` | `0.0` EXACT |
| **Apple M5 Max** (`14` CPU threads) | CPU | `1,024 × 65,536` | `67.1M` | `1.07 GB` | `49.756 ms` | `1.35 Gcells/s` | `21.6 GB/s` | `0.0` EXACT |
| **Apple M5 Max** (`14` CPU threads) | CPU | `4,096 × 65,536` | `268.4M` | `4.29 GB` | `202.869 ms` | `1.32 Gcells/s` | `21.2 GB/s` | `0.0` EXACT |
| **NVIDIA RTX 5070** (`12 GB` GDDR7) | CUDA (`P=1`) | `1,024 × 65,536` | `67.1M` | `1.07 GB` | `1.863 ms` | `36.02 Gcells/s` | **`576.4 GB/s`** *(85.8% peak)* | `0.0` EXACT |
| **NVIDIA RTX 5070** (`12 GB` GDDR7) | CUDA (`P=1`) | `4,096 × 65,536` | `268.4M` | `4.30 GB` | `7.455 ms` | `36.01 Gcells/s` | **`576.1 GB/s`** *(85.7% peak)* | `0.0` EXACT |
| **NVIDIA RTX 5070** (`12 GB` GDDR7) | CUDA (`P=1`) | `8,192 × 65,536` | `536.9M` | `8.59 GB` | **`14.908 ms`** | **`36.01 Gcells/s`** | **`576.2 GB/s`** *(85.7% peak)* | `0.0` EXACT |
