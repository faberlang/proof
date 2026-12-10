---
pretty_name: "Faber Paper 01 — Single-Source GPU Scaling Benchmarks (v1.0.0)"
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

# Faber Paper 01 — Single-Source GPU Scaling Benchmarks (`v1.0.0`)

Reproducible multi-tier GPU and CPU benchmark measurements accompanying **Faber Paper 01 (Rev. 2): *Single-Source GPU Computing from Laptop to 8× B300***, pinned to the immutable compiler release **`faber-v1.33.0`** (commit `c04070f45723feafa4d14899e768a13057d91272`).

This dataset aggregates **245 structured benchmark rows** (238 successful measurements, 6 out-of-memory records, and 1 baseline CUDA error record) plus **17 hardware-environment provenance rows** deterministically exported from 15 archived JSON run receipts spanning **4 workloads** and **5 hardware tiers**:

- **Apple M1** (8-core Metal GPU, 8.00 GiB / 8.59 GB unified memory)
- **Apple M5 Max** (32-core Metal GPU / 16-thread CPU for native `f64`, 36.00 GiB / 38.65 GB unified memory)
- **1× NVIDIA GeForce RTX 5070** (`12,227 MiB` / `11.94 GiB` GDDR7, `sm_120a`, `nvcc 13.4.92`, driver `615.78.08`)
- **1× / 2× NVIDIA A100-SXM4-80GB** (`81,920 MiB` / `80.00 GiB` HBM2e per GPU, NV12 NVLink, `sm_80`, `CUDA 13.2.86`, `PyTorch 2.12.0+cu132`, driver `595.112.07`)
- **1× / 8× NVIDIA B300 SXM6** (`275,040 MiB` / `268.59 GiB` HBM3e per GPU; `2.10 TiB` / `2.31 TB` aggregate HBM3e on `8× B300 SXM6 PC`, plus `1× B300 SXM6 AC` for Global Flood; full-mesh NV18 NVLink 5, `sm_103a`, `CUDA 13.2.86`, `PyTorch 2.12.0+cu132`, driver `595.112.07`; plus paired CUDA 12.8 archive `ExLlamaV3 1.7.0+cu128.torch2.8.0` baseline)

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

### DuckDB SQL (Direct JSONL or Auto-Converted Parquet)

Always filter on `status = 'ok'` (and `forcing_mode` on `global_flood`, plus `timing_scope` when aggregating `summary`) before comparing frameworks. Query the shipped JSONL files on `main` directly — or substitute `@~parquet/<config>/test/*.parquet` once Hub Parquet conversion is active:

```sql
-- Peak 8x B300 EXL3 loop-GPU bandwidth by variant at 1.92 TB (3.85T-equiv)
-- (compares real_gb_s_loop computed from Faber loop_gpu_ms and baseline gpu_ms_median)
SELECT framework, variant, partitions, real_gb_s_loop, peak_gb
FROM 'hf://datasets/faberlang/paper-01-gpu-scaling/data/exl3_trellis_slab/test.jsonl'
WHERE hardware_tier = 'b300_8x'
  AND label = '1.92TB_3.85T'
  AND status = 'ok'
ORDER BY real_gb_s_loop DESC;

-- Matched dynamic-forcing comparison on RTX 5070 Global Flood C1536
-- (compares mcells_loop computed from Faber loop_gpu_ms and baseline gpu_ms_median)
SELECT framework, variant, mcells_loop, peak_gb, status
FROM 'hf://datasets/faberlang/paper-01-gpu-scaling/data/global_flood/test.jsonl'
WHERE hardware_tier = 'rtx5070'
  AND rung = 'C1536'
  AND forcing_mode = 'dynamic_crust_flip'
  AND status = 'ok'
ORDER BY mcells_loop DESC;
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

| Workload | Tier & Case | Faber (`v1.33.0`, `loop_gpu` or `gpu_busy_per_part` / `exec`) | Hand-written `nvcc` | Domain / Framework Baseline |
| --- | --- | --- | --- | --- |
| **EXL3 Trellis Slab** | Apple M1 (`2.15GB_4.3B`, P=1) | `35.70` / `30.70 GB/s` | — | Metal STREAM Copy `61.3 GB/s` |
| **EXL3 Trellis Slab** | Apple M5 Max (`17.2GB_34.4B`, P=1) | `403.92` / `399.94 GB/s` | — | Metal STREAM Copy `415.5 GB/s` peak |
| **EXL3 Trellis Slab** | RTX 5070 (`8.59GB_17.2B`, P=1) | `627.84` / `626.60 GB/s` | `628.47 GB/s` (`default`) / `628.35 GB/s` (`reg32`) | ExLlamaV3 `shape=0`: `427.26 GB/s` on `8.59GB_17.2B` (`599.73 GB/s` peak on `16Kx16Kx16`); `shape=3` errors on `8.59GB_17.2B` |
| **EXL3 Trellis Slab** | 8× B300 (`1.92TB_3.85T`, P=8) | `15,100.09` / `13,238.26 GB/s` (`1,925.91 GB` peak; peak `loop_gpu` `15,126.9 GB/s` at `L=80`) | `14,876.12 GB/s` (`default`) | ExLlamaV3 `1.7.0+cu128.torch2.8.0` (`shape=0`): `17,630.00 GB/s` (`240.52 GB/GPU`) |
| **NVLink Stencil (`f64`)** | RTX 5070 (`rows=8192`, P=1) | `35.996` / `35.994 Gcells/s` (`8.591 GB`) | `35.950 Gcells/s` | PyTorch eager & `torch.compile`: `oom` |
| **NVLink Stencil (`f64`)** | 2× A100 (`rows=32760`, P=2) | `172.668` / `169.495 Gcells/s` (`34.356 GB`) | `197.167 Gcells/s` | `torch.compile`: `219.233 Gcells/s`; eager: `22.209 Gcells/s` |
| **NVLink Stencil (`f64`)** | 8× B300 (`rows=32760`, P=8) | `797.77` / `727.59 Gcells/s` (`34.374 GB`) | `788.36 Gcells/s` | `torch.compile`: `794.714 Gcells/s`; eager: `345.325 Gcells/s` |
| **Global Flood (`f64`)** | RTX 5070 (`C1536`, matched dynamic) | `101.65` / `101.64 Mcells/s` (`7.23 GB`) | `131.577 Mcells/s` (`dynamic_crust_flip`) | `torch.compile`: `59.023 Mcells/s` (`8.221 GB`); eager: `oom` |
| **Global Flood (`f64`)** | 1× A100 (`C4096`) | `768.14` / `750.76 Mcells/s` (`51.238 GB`) | `1005.153 Mcells/s` (`fixed_spin_pre_fix`*) | `torch.compile`: `166.161 Mcells/s` (`57.571 GB`); eager: `oom` |
| **Global Flood (`f64`)** | 1× B300 (`C8192`) | `223.41` / `223.30 Mcells/s` (`204.749 GB`) | `323.480 Mcells/s` (`fixed_spin_pre_fix`*, `148.371 GB`) | `torch.compile`: `236.497 Mcells/s` (`229.745 GB`); eager: `oom` |
| **Fusion Containment (`f32`)** | 8× B300 (`262.1Mx200_P8`, 1.70 TB) | `82,013.27 ms` (`gpu_busy_per_part`, `84.78 s` `exec`) | `81,231.09 ms` (`nvcc_f32_fast_math`, `81.70 s` `exec`) | `nvcc_f32_ieee` at `262.1Mx40_P8`: `8,597.75 ms` vs Faber `8,622.12 ms` |
| **Fusion Containment (`f64`)** | 8× B300 (`262.1Mx64_P8`, 1.12 TB) | `80,046.15 ms` (`gpu_busy_per_part`, `81.67 s` `exec`) | `70,202.90 ms` (`nvcc_f64`, `70.45 s` `exec`) | — |

\* See **Provenance & Known Caveats** below regarding `forcing_mode = "fixed_spin_pre_fix"`.

## Provenance, Methodology & Known Caveats

1. **Timing scopes (`summary.timing_scope`) and workload timing columns:**
   - `timing_scope` is a column on `summary` with three exact values:
     - `loop_gpu`: steady-state GPU kernel execution inside the timed benchmark loop (covering both Faber `loop_gpu_ms` and baseline `gpu_ms_median` CUDA event timings on `exl3_trellis_slab`, `nvlink_stencil`, and `global_flood`).
     - `exec`: full Faber end-to-end execution timing (`exec_ms`) for Apple M5 Max multicore CPU `f64` rows (`nvlink_stencil`, `global_flood`).
     - `gpu_busy_per_part`: per-partition GPU busy time across epochs (`gpu_busy_ms_median / partitions`) on `fusion_containment`, measured identically across Faber and `nvcc`.
   - The four workload tables omit `timing_scope` and expose the underlying timing columns directly (`loop_gpu_ms`, `gpu_ms_median`, `exec_ms`, and `gpu_busy_per_part_ms_median`). Always group or filter by `timing_scope` when aggregating `summary`.

2. **Verification (`verified`) and unmeasured telemetry (`null` policy):**
   - `status` (`ok`, `oom`, `error`) records whether execution completed.
   - `verified` is `true` or `false` **only** when the benchmark harness executed an explicit correctness or conservation oracle (`mismatches == 0` on Faber EXL3, Faber/nvcc/PyTorch NVLink Stencil, and Faber Fusion; `mass_error_ppb == 0` on Faber/nvcc/PyTorch Global Flood).
   - `verified` is `null` whenever no output-verification oracle ran: timing-only EXL3 `nvcc` and `ExLlamaV3` baselines, Fusion `nvcc` (`fusion_scale.cu` reports `max_e_drift` and `max_pphi_drift` without a host seam mismatch oracle), and OOM/error rows that did not reach verification.
   - Likewise, unemitted telemetry fields (`mismatches` on EXL3 `nvcc`/`ExLlamaV3` and Fusion `nvcc`, `peer_bytes_total` on Fusion `nvcc`, `host_link_bytes_total` on Stencil `nvcc`, and `fp16_equiv_gb_s_loop` on RTX 5070 Faber EXL3) are left `null` rather than fabricated. On other tiers, Faber EXL3 `fp16_equiv_gb_s_loop` excludes activation and metadata traffic from 4× weight scaling (`~3.998×` `real_gb_s_loop`), and `nvcc` and RTX 5070 `ExLlamaV3` rows likewise derive `fp16_equiv_gb_s_loop` directly from the FP16 weight payload (`rows × 16,384 × layers × 2` bytes) divided by `gpu_ms_median`.

3. **Global Flood `forcing_mode` on A100 and B300 `nvcc`:**
   - All Faber, PyTorch eager, and `torch.compile` rows — and the RTX 5070 `nvcc` rows (`FrameStepper` self-test `max_rel_err = 9.445e-15`) — run with `forcing_mode = "dynamic_crust_flip"`.
   - The `a100_1x` and `b300_1x` `nvcc` rows come from the pre-fix `global_flood_nvcc.cu` binary using constant-spin forcing (`alpha = 0`) and are explicitly tagged `variant = "nvcc_fixed_spin_pre_fix"` and `forcing_mode = "fixed_spin_pre_fix"`. On RTX 5070 `C1536`, adding dynamic forcing increased `nvcc` step time by `+8.0%` (`100.17 ms` → `108.15 ms`). Do not treat `fixed_spin_pre_fix` rows as matched dynamic-forcing baselines without noting this difference.

4. **Retained OOM and error rows (`status != 'ok'`):**
   - Six PyTorch rows (`nvlink_stencil`: RTX 5070 `rows=8192` eager & `torch.compile`, `a100_2x` `P=1` `rows=32760` eager; `global_flood`: RTX 5070 `C1536` eager, `a100_1x` `C4096` eager, `b300_1x` `C8192` eager) hit CUDA out-of-memory and are preserved with `status = "oom"`, `verified = null`, and `null` numeric metrics.
   - One RTX 5070 ExLlamaV3 row (`8.59GB_17.2B`, `shape=3`) failed with `"CUDA error: an illegal memory access was encountered"` and is preserved with `status = "error"` and `verified = null`.

5. **EXL3 baselines, SASS audit, and Metal STREAM Copy:**
   - Both RTX 5070 and 8× B300 include `nvcc_default` and `nvcc_reg32` (`--maxrregcount=32`) register-budget ablations.
   - The RTX 5070 `cuobjdump` SASS audit (`environments.exllamav3_hmma_total = 720`) verifies 720 tensor-core HMMA opcodes (`450 HMMA.16816.F32 + 180 HMMA.1688.F32 + 90 HMMA.16816.F16`) across the four ExLlamaV3 kernels.
   - The 26 8× B300 `ExLlamaV3 v1.7.0+cu128.torch2.8.0` rows (`variant = "exllamav3_shape0_cu128"`, `backend = "cuda_cu128_exllamav3"` across `summary`, `exl3_trellis_slab`, and `environments`) are exported from the paired CUDA 12.8 container baseline receipt (`b300_8x_baselines.json`) referenced by `b300_8x_3way.json`. Its 20 large-slab runs (`8.59GB_17.2B` through `1.92TB_3.85T`) use `1,048,576` total rows (`+0.024%` vs `1,048,320`) to satisfy `ext.exl3_gemm`'s 256-row-per-GPU divisibility requirement across `P=1,2,4,8` (the 6 smaller `16K`/`537MB` cases use `16,384` and `65,536` rows). The 24 older `sm_100a` `nvcc` runs in `b300_8x_baselines.json` are intentionally omitted because the export selects the newer CUDA 13.2 `sm_103a` `nvcc_default` and `nvcc_reg32` suite in `b300_8x_3way.json`, which covers 17 of those 24 cases (7 older cases—`16Kx16Kx16` P=1, `537MB_1.1B` P=1, `8.59GB_17.2B` P=1, and `68.7GB_137B` P=1,2,4,8—were not rerun in the newer suite).
   - Metal STREAM Copy measurements (`stream_metal.swift`) are recorded in `environments`: `61.3 GB/s` on Apple M1 and `415.5 GB/s` peak on Apple M5 Max (`128MB=415.1`, `256MB=415.5`, `512MB=302.1 GB/s`).

6. **Fusion Containment `gsteps` and precision modes:**
   - `nvcc` runs record `gsteps_gpu`/`gsteps_exec` computed from live particle steps before wall loss (`sum_steps * num_banks`). Faber receipts do not emit `sum_steps`, so `gsteps_gpu` and `gsteps_exec` are kept `null` on Faber rows rather than estimated.
   - `nvcc_f32_fast_math` (`--use_fast_math`), `nvcc_f32_ieee` (IEEE `f32`), and `nvcc_f64` are separated via `variant` and `precision`.

7. **Apple Silicon `f64` fallback to CPU:**
   - Metal does not provide native `f64` hardware arithmetic; `nvlink_stencil` and `global_flood` therefore execute on the Apple M5 Max multicore CPU backend (`backend = "cpu"`, `variant = "faber_cpu"`).

8. **Companion Paper 01 snapshot note:**
   - This dataset pins the immutable **`faber-v1.33.0`** (`2026-12-07-v1.33.0`, CUDA 13.2.86 on A100/B300, CUDA 13.4.92 on RTX 5070, PyTorch `2.12.0+cu132` on A100/B300, including `global_flood_nvcc.cu` and working `sm_103a` `torch.compile`) release archive corresponding to **Paper 01 (Rev. 2)**. Earlier `2026-12-07` Paper 01 preprints reflected the `faber 1.33.0-pre` (`PyTorch 2.8.0+cu128`) snapshot; exact provenance for every row is recorded in `raw_receipt` and `environments`.

## Reproducibility & Integrity

- **Canonical repository & exporter:** [`faberlang/proof/datasets/paper-01-gpu-scaling/`](https://github.com/faberlang/proof/tree/main/datasets/paper-01-gpu-scaling) (`manifest.toml` + deterministic stdlib `export.py` verified via `python3 export.py --check`).
- **Verbatim raw receipts:** Each row's `raw_receipt` stores its canonical path in `faberlang/proof`; `manifest.toml` (`[[source_runs]].raw_dest`) maps every receipt to its verbatim copy under `raw/` on the Hugging Face Hub, verified by `SHA256SUMS.txt`.
- **Companion artifacts:**
  - Paper 01: [`faberlang/proof/papers/01-single-source-gpu-scaling/`](https://github.com/faberlang/proof/tree/main/papers/01-single-source-gpu-scaling)
  - Standalone benchmark harnesses: [`faberlang/demos`](https://github.com/faberlang/demos) (pinned to `faber-v1.33.0` with SHA-256 verification)

## License & Citation

This dataset is released under the **Creative Commons Attribution 4.0 International (`CC-BY-4.0`)** license.

```bibtex
@dataset{zepp2026faber_paper01_gpu_scaling,
  author       = {Zepp, Ian},
  title        = {Faber Paper 01: Single-Source GPU Scaling Benchmarks (v1.0.0, faber-v1.33.0)},
  year         = {2026},
  month        = dec,
  publisher    = {Hugging Face},
  version      = {v1.0.0},
  url          = {https://huggingface.co/datasets/faberlang/paper-01-gpu-scaling}
}
```
