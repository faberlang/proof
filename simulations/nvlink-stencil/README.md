# Multi-GPU NVLink FP64 Stencil (`nvlink-stencil`)

Single-source 2D native-FP64 5-point diffusion PDE flattened to 1D (`W = 65,536`, `512 KB` per-row halo) designed to exercise multi-GPU owned-slab halo exchange (`--device cuda --partitions 1|2|4|8`) with zero MPI, zero NCCL boilerplate, and an exact analytical binary64 oracle.

- **Source:** [`src/main.fab`](src/main.fab) (119 lines)
- **Corpus smoke:** [`smoke/src/main.fab`](smoke/src/main.fab) (`64 × 65,536`, `4` steps, verifies all `21` 8-way partition seams to `max-err 0.0`)
- **Reference baselines:** [`reference/nvlink_stencil_nvcc.cu`](reference/nvlink_stencil_nvcc.cu) (multi-GPU `nvcc -O3` with direct CUDA P2P halo exchange) and [`reference/nvlink_stencil_pytorch.py`](reference/nvlink_stencil_pytorch.py) (PyTorch GPU `eager` + `torch.compile` + `torch.distributed` NCCL halo)
- **Captured runs:** [`runs/2026-12-07/`](runs/2026-12-07/)

---

## Analytical Oracle & Halo Structure

1. **Checkerboard eigenmode (`0.0` exact binary64 error):**
   - Initializes `u_0(r, c) = (-1)^(r + c)` in `{+1.0, -1.0}` and iterates the 5-point stencil `u_{t+1} = u_t + 0.25 * (avg_4(u_t) - u_t)` over ping-pong `tensor<f64, [N]>` buffers.
   - Every interior cell (`steps < r < rows - steps`) decays by an exact power of two: `u_T(r, c) = (-1)^(r + c) * (0.5)^T` (bit-exact in IEEE binary64 up to `T = 500`).
   - After `steps` iterations, the host checks up to **21 interior cells** straddling every 8-way partition seam (`r = k * rows / 8 + dr` for `k = 1..7`, `dr ∈ {-1, 0, +1}`) and exits non-zero if any error exceeds `1e-12` or if `checked == 0`.
2. **Bounded rank-1 clamped-shift halo (`512 KB` per boundary):**
   - `step_diffuse` reads `src.shift([-65536]).edge<clamp>()`, `src.shift([65536]).edge<clamp>()`, `src.shift([-1]).edge<clamp>()`, and `src.shift([1]).edge<clamp>()`.
   - Under `--device cuda --partitions P`, the placement planner proves a bounded rank-1 halo (`align_rows = 1`, `512 KB` halo per inter-GPU seam) so each GPU owns `1/P` of the ping-pong state plus its boundary halo rows, exchanging `2 * (P - 1) * 512 KB` directly peer-to-peer over NVLink with `0` host-staged bytes.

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

# 5. Reference baselines (nvcc -O3 P2P and PyTorch eager / torch.compile + NCCL)
nvcc -O3 -arch=sm_100a -Xcompiler -pthread simulations/nvlink-stencil/reference/nvlink_stencil_nvcc.cu -o /tmp/nvlink_stencil_nvcc
/tmp/nvlink_stencil_nvcc --b300
python3 simulations/nvlink-stencil/reference/nvlink_stencil_pytorch.py --mode b300
```

*Note:* Both `nvlink-stencil` and `global-flood` use native IEEE binary64 (`f64`). Apple Metal has no native `f64` hardware, so Apple Silicon runs use `--device cpu`; GPU acceleration targets NVIDIA CUDA (`sm_80+`).

---

## Measured Results (`faber 1.32.0`, 2026-12-07)

All timings report steady-state `ms/step` (`mismatches = 0`, `max-err = 0.0` across all 21 seam checks; `16 B/cell` effective bandwidth = 1 `f64` read + 1 `f64` write per step).

### 1. `8× NVIDIA B300 SXM6` Multi-GPU Scaling Ladder (`rows = 32,760`, 2.15B cells, 34.35 GB)

Recorded in [`runs/2026-12-07/b300_8x_3way.json`](runs/2026-12-07/b300_8x_3way.json) (`NV18` NVLink 5, `sm_103`, driver `595.112.07`, `faber 1.32.0` `7397183ca3`):

| GPUs (`P`) | Faber `1.32.0` (`ms/step`) | Faber Throughput / Eff. BW | Faber Scaling | Faber Per-GPU VRAM | Faber NVLink Halo | `nvcc -O3` (`sm_100a`) | Faber vs `nvcc` | PyTorch Eager (NCCL) | PyTorch `compile` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`P = 1`** | `21.452 ms` | `100.1 Gcells/s` · `1.60 TB/s` | `1.00×` | `34.35 GB` | `0.00 MB/step` | `21.421 ms` (`1.60 TB/s`) | **`99.9%`** | `49.428 ms` (`0.70 TB/s`) | *Triton `sm_103a` err* |
| **`P = 2`** | **`10.760 ms`** | `199.5 Gcells/s` · `3.19 TB/s` | **`1.99×`** | `17.18 GB` | `1.05 MB/step` | `10.765 ms` (`3.19 TB/s`) | **`100.05%`** | `24.771 ms` (`1.39 TB/s`) | *Triton `sm_103a` err* |
| **`P = 4`** | **`5.378 ms`** | `399.2 Gcells/s` · `6.39 TB/s` | **`3.99×`** | `8.59 GB` | `3.15 MB/step` | `5.408 ms` (`6.35 TB/s`) | **`100.56%`** | `12.399 ms` (`2.77 TB/s`) | *Triton `sm_103a` err* |
| **`P = 8`** | **`2.691 ms`** | **`797.9 Gcells/s` · `12.77 TB/s`** | **`7.97×`** *(99.6%)* | **`4.30 GB`** | **`7.34 MB/step`** *(0 host)* | `2.722 ms` (`12.62 TB/s`) | **`101.15%`** | `6.234 ms` (`5.51 TB/s`, **Faber `2.32×`**) | *Triton `sm_103a` err* |

*Note:* PyTorch `2.8.0+cu128`'s bundled Triton `ptxas` rejects `--gpu-name=sm_103a` on Blackwell Ultra, while Faber compiles directly to PTX and beats hand-written `nvcc -O3 -arch=sm_100a` at `P = 2, 4, 8` with zero MPI/NCCL code.

### 2. `2× NVIDIA A100-SXM4-80GB` Multi-GPU Validation (`rows = 32,760`, 34.35 GB)

Recorded in [`runs/2026-12-07/a100_2x_3way.json`](runs/2026-12-07/a100_2x_3way.json) (`NV12` NVLink, `sm_80`):

| GPUs (`P`) | Faber `1.32.0` | Faber Scaling / VRAM / Halo | `nvcc -O3` (`sm_80`) | PyTorch `compile` (Triton + NCCL) | PyTorch Eager (NCCL) |
| --- | ---: | --- | ---: | ---: | ---: |
| **`P = 1`** | `24.660 ms` (`1,393 GB/s`) | `1.00×` · `34.35 GB` · `0 MB/step` | `21.748 ms` (`1,580 GB/s`) | `19.518 ms` (`1,760 GB/s`) | **OOM** (`>80 GB`) |
| **`P = 2`** | **`12.339 ms`** (`2,784 GB/s`) | **`2.00×`** · `17.18 GB/GPU` · `1.05 MB/step` | `11.134 ms` (`3,085 GB/s`) | `9.783 ms` (`3,511 GB/s`) | `96.554 ms` (`356 GB/s`, **Faber `7.8×`**) |

### 3. Single-Node & Workstation Ladder (`Apple M5 Max` CPU & `RTX 5070` 12 GB CUDA)

Recorded in [`runs/2026-12-07/apple_m5_max_cpu.json`](runs/2026-12-07/apple_m5_max_cpu.json) and [`runs/2026-12-07/rtx5070_3way.json`](runs/2026-12-07/rtx5070_3way.json):

| Hardware | Config (`rows × 65,536`) | State | Faber `1.32.0` | `nvcc -O3` | PyTorch `compile` | PyTorch Eager |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Apple M5 Max** (14 CPU threads) | `64` / `1,024` / `4,096` | `0.07–4.29 GB` | `3.25` / `49.76` / `202.87 ms` (`21.6 GB/s`) | — | — | — |
| **RTX 5070** (`12 GB`, `672 GB/s`) | `1,024 × 65,536` | `1.07 GB` | **`1.863 ms`** (`576.4 GB/s`, `85.8%` peak) | `1.867 ms` (`575.1 GB/s`) | `1.864 ms` (`576.0 GB/s`) | `18.342 ms` (**Faber `9.8×`**) |
| **RTX 5070** (`12 GB`, `672 GB/s`) | `4,096 × 65,536` | `4.30 GB` | **`7.455 ms`** (`576.1 GB/s`, `85.7%` peak) | `7.467 ms` (`575.2 GB/s`) | `7.416 ms` (`579.1 GB/s`) | **OOM** |
| **RTX 5070** (`12 GB`, `672 GB/s`) | `8,192 × 65,536` | `8.59 GB` | **`14.908 ms`** (`576.2 GB/s`, `100.2%` `nvcc`) | `14.933 ms` (`575.2 GB/s`) | **OOM** | **OOM** |
