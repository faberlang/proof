---
pretty_name: "Faber Paper 01 — Single-Source GPU Scaling Benchmarks (v1.33.0)"
license: cc-by-4.0
task_categories:
  - other
tags:
  - benchmarks
  - gpu
  - cuda
  - metal
  - ptx
  - quantization
  - exl3
  - scientific-computing
  - compilers
  - blackwell
  - b300
  - faber
size_categories:
  - n<1K
configs:
  - config_name: summary
    default: true
    data_files:
      - split: test
        path: data/summary/test.jsonl
  - config_name: exl3_trellis_slab
    data_files:
      - split: test
        path: data/exl3_trellis_slab/test.jsonl
  - config_name: nvlink_stencil
    data_files:
      - split: test
        path: data/nvlink_stencil/test.jsonl
  - config_name: global_flood
    data_files:
      - split: test
        path: data/global_flood/test.jsonl
  - config_name: fusion_containment
    data_files:
      - split: test
        path: data/fusion_containment/test.jsonl
  - config_name: environments
    data_files:
      - split: test
        path: data/environments/test.jsonl
---

# Faber Paper 01 — Single-Source GPU Scaling Benchmarks (`v1.33.0`)

Reproducible multi-tier GPU and CPU benchmark measurements accompanying **Faber Paper 01: *Single-Source GPU Scaling from Laptop to 8× B300***, pinned to the immutable compiler release **`faber-v1.33.0`** (commit `c04070f45723feafa4d14899e768a13057d91272`).

This dataset aggregates **245 structured benchmark rows** (238 successful measurements, 6 out-of-memory records, and 1 baseline CUDA error record) plus **17 hardware-environment provenance rows** deterministically exported from 15 archived JSON run receipts spanning **4 workloads** and **5 hardware tiers**:

- **Apple M1** (8-core Metal GPU, 8 GiB unified memory)
- **Apple M5 Max** (32-core Metal GPU / multicore CPU for native `f64`, 36 GiB unified memory)
- **1× NVIDIA GeForce RTX 5070** (12 GiB GDDR7, `sm_120`, CUDA 13.2)
- **1× / 2× NVIDIA A100-SXM4-80GB** (80 GiB HBM2e per GPU, NV12 NVLink, `sm_80`, CUDA 13.2)
- **1× / 8× NVIDIA B300 SXM6** (275,040 MiB HBM3e per GPU, 2.30 TB aggregate HBM3e, full-mesh NV18 NVLink 5, `sm_103a`, CUDA 13.2; plus paired CUDA 12.8 container `ExLlamaV3 v1.7.0` baseline)

Every row links directly to its verbatim source receipt under `raw/` (on the Hugging Face Hub, verified by `SHA256SUMS.txt`) and in [`faberlang/proof`](https://github.com/faberlang/proof).

## Quick Start

### Python (`datasets`)

```python
from datasets import load_dataset

# Default unified summary table across all 4 workloads (245 rows)
summary = load_dataset("faberlang/paper-01-gpu-scaling", "summary", split="test")
print(summary.num_rows, summary.column_names)

# Workload-specific table with full domain metrics (e.g., EXL3 Trellis Slab)
exl3 = load_dataset("faberlang/paper-01-gpu-scaling", "exl3_trellis_slab", split="test")

# Hardware, compiler, driver, SASS audit, and STREAM Copy metadata
envs = load_dataset("faberlang/paper-01-gpu-scaling", "environments", split="test")
```

### DuckDB SQL (via Hugging Face Auto-Converted Parquet)

Always filter on `status = 'ok'` and match `timing_scope` (and `forcing_mode` on `global_flood`) before comparing frameworks:

```sql
-- Peak 8x B300 EXL3 loop-GPU bandwidth by variant at 1.92 TB (3.85T-equiv)
SELECT framework, variant, partitions, real_gb_s_loop, peak_gb
FROM 'hf://datasets/faberlang/paper-01-gpu-scaling/exl3_trellis_slab/test-*.parquet'
WHERE hardware_tier = 'b300_8x'
  AND label = '1.92TB_3.85T'
  AND status = 'ok'
ORDER BY real_gb_s_loop DESC;

-- Matched dynamic-forcing comparison on RTX 5070 Global Flood C1536
SELECT framework, variant, mcells_loop, peak_gb, status
FROM 'hf://datasets/faberlang/paper-01-gpu-scaling/global_flood/test-*.parquet'
WHERE hardware_tier = 'rtx5070'
  AND rung = 'C1536'
  AND forcing_mode = 'dynamic_crust_flip'
ORDER BY mcells_loop DESC NULLS LAST;
```

## Dataset Structure & Configs

| Config | Default | Rows | Columns | Contents |
| --- | :---: | ---: | ---: | --- |
| `summary` | Yes | 245 | 23 | Unified cross-workload table (`primary_metric_name`, `primary_metric_value`, `timing_scope`, `forcing_mode`, `status`, `verified`, `peak_gb`, `provenance_note`, `raw_receipt`). |
| `exl3_trellis_slab` | No | 117 | 27 | 4-bit EXL3 trellis-quantized matvec (`16K×16K×L` up to `1.92 TB / 3.85T-equiv` across `P=1..8`): Faber vs `nvcc_default`, `nvcc_reg32`, and `ExLlamaV3`. |
| `nvlink_stencil` | No | 39 | 27 | `f64` 2D 5-point Jacobi halo-exchange stencil (`rows=1024..32760`, `P=1..8`): Faber vs `nvcc`, PyTorch eager, and `torch.compile`. |
| `global_flood` | No | 63 | 23 | `f64` cubed-sphere shallow-water solver (`C64..C8192`, up to 403M cells / 204.7 GB): Faber vs `nvcc`, PyTorch eager, and `torch.compile`. |
| `fusion_containment` | No | 26 | 28 | `f32`/`f64` Boris-pusher charged-particle tokamak containment (up to 1.70 TB `f32` / 1.12 TB `f64` across `P=1..8`): Faber vs `nvcc` (`--use_fast_math`, IEEE `f32`, `f64`). |
| `environments` | No | 17 | 20 | Hardware summaries, `nvcc` and PyTorch versions, Faber release/commit/archive/binary SHA-256 digests, Metal STREAM Copy rungs, ExLlamaV3 HMMA SASS audit counts, and `forcing_mode_nvcc`. |

### Key Columns in `summary`

- **Identifiers:** `workload`, `hardware_tier`, `backend`, `framework`, `variant`, `problem_label`, `partitions`, `dtype`
- **Primary measurement:** `primary_metric_name`, `primary_metric_value`, `primary_metric_unit`, `timing_scope`
- **Timings & memory:** `kernel_ms`, `exec_ms`, `wall_ms`, `peak_gb`
- **Status & provenance:** `status` (`ok`, `oom`, `error`), `verified`, `forcing_mode`, `faber_release`, `faber_commit`, `provenance_note`, `raw_receipt`

## Selected Verified Highlights

All figures below are read directly from the exported `test.jsonl` tables:

| Workload | Tier & Case | Faber (`v1.33.0`) | Hand-written `nvcc` | Domain / Framework Baseline |
| --- | --- | --- | --- | --- |
| **EXL3 Trellis Slab** | Apple M1 (`2.15GB_4.3B`, P=1) | `35.70 GB/s` (`loop_gpu`) | — | Metal STREAM Copy `61.3 GB/s` |
| **EXL3 Trellis Slab** | Apple M5 Max (`17.2GB_34.4B`, P=1) | `403.92 GB/s` (`loop_gpu`) | — | Metal STREAM Copy `415.5 GB/s` peak |
| **EXL3 Trellis Slab** | RTX 5070 (`8.59GB_17.2B`, P=1) | `627.84 GB/s` (`loop_gpu`) | `628.47 GB/s` (`default`) / `628.35 GB/s` (`reg32`) | ExLlamaV3 `shape=0`: `599.73 GB/s` peak (`16Kx16Kx16`); `shape=3` errors on `8.59GB_17.2B` |
| **EXL3 Trellis Slab** | 8× B300 (`1.92TB_3.85T`, P=8) | `15,100.09 GB/s` (`loop_gpu`, `1925.91 GB` peak) | `14,876.12 GB/s` (`default`) | ExLlamaV3 `v1.7.0+cu128` (`shape=0`): `17,630.00 GB/s` (`240.52 GB/GPU`) |
| **NVLink Stencil (`f64`)** | RTX 5070 (`rows=8192`, P=1) | `35.996 Gcells/s` (`8.591 GB`) | `35.950 Gcells/s` | PyTorch eager & `torch.compile`: `oom` |
| **NVLink Stencil (`f64`)** | 2× A100 (`rows=32760`, P=2) | `172.668 Gcells/s` (`34.356 GB`) | `197.167 Gcells/s` | `torch.compile`: `219.233 Gcells/s`; eager: `22.209 Gcells/s` |
| **NVLink Stencil (`f64`)** | 8× B300 (`rows=32760`, P=8) | `797.77 Gcells/s` (`34.374 GB`) | `788.36 Gcells/s` | `torch.compile`: `794.714 Gcells/s`; eager: `345.325 Gcells/s` |
| **Global Flood (`f64`)** | RTX 5070 (`C1536`, matched dynamic) | `101.65 Mcells/s` (`7.23 GB`) | `131.577 Mcells/s` (`dynamic_crust_flip`) | `torch.compile`: `59.023 Mcells/s`; eager: `oom` |
| **Global Flood (`f64`)** | 1× A100 (`C4096`) | `768.14 Mcells/s` (`51.238 GB`) | `1005.153 Mcells/s` (`fixed_spin_pre_fix`*) | `torch.compile`: `166.161 Mcells/s`; eager: `oom` |
| **Global Flood (`f64`)** | 1× B300 (`C8192`) | `223.41 Mcells/s` (`204.749 GB`) | `323.480 Mcells/s` (`fixed_spin_pre_fix`*) | `torch.compile`: `236.497 Mcells/s`; eager: `oom` |
| **Fusion Containment (`f32`)** | 8× B300 (`262.1Mx200_P8`, 1.70 TB) | `82,013.27 ms` (`gpu_busy_per_part`) | `81,231.09 ms` (`nvcc_f32_fast_math`) | `nvcc_f32_ieee` at `262.1Mx40_P8`: `8,597.75 ms` vs Faber `8,622.12 ms` |
| **Fusion Containment (`f64`)** | 8× B300 (`262.1Mx64_P8`, 1.12 TB) | `80,046.15 ms` (`gpu_busy_per_part`) | `70,202.90 ms` (`nvcc_f64`) | — |

\* See **Provenance & Known Caveats** below regarding `forcing_mode = "fixed_spin_pre_fix"`.

## Provenance, Methodology & Known Caveats

1. **Timing scopes (`timing_scope`):**
   - `loop_gpu` measures timed steady-state GPU kernel execution inside the benchmark loop (matching CUDA event timing in `nvcc`, PyTorch, and ExLlamaV3).
   - `exec` includes full Faber end-to-end execution overhead; Apple M5 Max CPU `f64` rows (`nvlink_stencil`, `global_flood`) report `exec` timing.
   - `gpu_busy_per_part` (Fusion Containment) measures per-partition GPU busy time across epochs (`gpu_busy_ms_median / partitions`), measured identically across Faber and `nvcc`.
   - Always group or filter by `timing_scope` when aggregating `summary`.

2. **Global Flood `forcing_mode` on A100 and B300 `nvcc`:**
   - All Faber, PyTorch eager, and `torch.compile` rows — and the RTX 5070 `nvcc` rows (`FrameStepper` self-test `max_rel_err = 9.445e-15`) — run with `forcing_mode = "dynamic_crust_flip"`.
   - The `a100_1x` and `b300_1x` `nvcc` rows come from the pre-fix `global_flood_nvcc.cu` binary using constant-spin forcing (`alpha = 0`) and are explicitly tagged `variant = "nvcc_fixed_spin_pre_fix"` and `forcing_mode = "fixed_spin_pre_fix"`. On RTX 5070 `C1536`, adding dynamic forcing increased `nvcc` step time by `+8.0%` (`100.17 ms` → `108.15 ms`). Do not treat `fixed_spin_pre_fix` rows as matched dynamic-forcing baselines without noting this difference.

3. **Retained OOM and error rows (`status != 'ok'`):**
   - Six PyTorch rows (`nvlink_stencil`: RTX 5070 `rows=8192` eager & `torch.compile`, A100 `P=1` eager; `global_flood`: RTX 5070 `C1536` eager, A100 `C4096` eager, B300 `C8192` eager) hit CUDA out-of-memory and are preserved with `status = "oom"` and `null` numeric metrics.
   - One RTX 5070 ExLlamaV3 row (`8.59GB_17.2B`, `shape=3`) failed with `"CUDA error: an illegal memory access was encountered"` and is preserved with `status = "error"`.

4. **EXL3 baselines, SASS audit, and Metal STREAM Copy:**
   - Both RTX 5070 and 8× B300 include `nvcc_default` and `nvcc_reg32` (`--maxrregcount=32`) register-budget ablations.
   - The RTX 5070 `cuobjdump` SASS audit (`environments.exllamav3_hmma_total = 720`) verifies 720 tensor-core HMMA opcodes (`450 HMMA.16816.F32 + 180 HMMA.1688.F32 + 90 HMMA.16816.F16`) across the four ExLlamaV3 kernels.
   - The 26 8× B300 `ExLlamaV3 v1.7.0+cu128.torch2.8.0` rows (`variant = "exllamav3_shape0_cu128"`, `backend = "cuda_cu128_exllamav3"`) are exported from the paired CUDA 12.8 container baseline receipt (`b300_8x_baselines.json`) referenced by `b300_8x_3way.json`. Those runs use `1,048,576` total rows (`+0.024%` vs `1,048,320`) to satisfy `ext.exl3_gemm`'s 256-row-per-GPU divisibility requirement across `P=1,2,4,8`.
   - Metal STREAM Copy measurements (`stream_metal.swift`) are recorded in `environments`: `61.3 GB/s` on Apple M1 and `415.5 GB/s` peak on Apple M5 Max (`128MB=415.1`, `256MB=415.5`, `512MB=302.1 GB/s`).

5. **Fusion Containment `gsteps` and precision modes:**
   - `nvcc` runs record `gsteps_gpu`/`gsteps_exec` computed from live particle steps before wall loss (`sum_steps * num_banks`). Faber receipts do not emit `sum_steps`, so `gsteps_gpu` and `gsteps_exec` are kept `null` on Faber rows rather than estimated.
   - `nvcc_f32_fast_math` (`--use_fast_math`), `nvcc_f32_ieee` (IEEE `f32`), and `nvcc_f64` are separated via `variant` and `precision`.

6. **Apple Silicon `f64` fallback to CPU:**
   - Metal does not provide native `f64` hardware arithmetic; `nvlink_stencil` and `global_flood` therefore execute on the Apple M5 Max multicore CPU backend (`backend = "cpu"`, `variant = "faber_cpu"`).

## Reproducibility & Integrity

- **Canonical repository & exporter:** [`faberlang/proof/datasets/paper-01-gpu-scaling/`](https://github.com/faberlang/proof/tree/main/datasets/paper-01-gpu-scaling) (`manifest.toml` + deterministic stdlib `export.py` verified via `python3 export.py --check`).
- **Verbatim raw receipts:** Archived on the Hugging Face Hub under `raw/` with cryptographic digests in `SHA256SUMS.txt` matching the 15 SHA-256 hashes pinned in `manifest.toml`.
- **Companion artifacts:**
  - Paper 01: [`faberlang/proof/papers/01-single-source-gpu-scaling/`](https://github.com/faberlang/proof/tree/main/papers/01-single-source-gpu-scaling)
  - Standalone benchmark harnesses: [`faberlang/demos`](https://github.com/faberlang/demos) (pinned to `faber-v1.33.0` with SHA-256 verification)

## License & Citation

This dataset is released under the **Creative Commons Attribution 4.0 International (`CC-BY-4.0`)** license.

```bibtex
@dataset{zepp2026faber_paper01_gpu_scaling,
  author       = {Zepp, Ian},
  title        = {Faber Paper 01: Single-Source GPU Scaling Benchmarks (v1.33.0)},
  year         = {2026},
  month        = dec,
  publisher    = {Hugging Face},
  version      = {v1.33.0},
  url          = {https://huggingface.co/datasets/faberlang/paper-01-gpu-scaling}
}
```
