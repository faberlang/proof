# Paper 02 Multi-Node GPU Cluster Benchmark Harness

Reproducible benchmark harness and Hugging Face dataset dry-run exporter for **Faber Paper 02 (Multi-Node GPU Cluster Scaling)**.

## Files

- [`cluster_bench.py`](cluster_bench.py) — Multi-pod cluster benchmark runner for unchanged single-source Faber workloads (`nvlink-stencil`, `exl3-trellis-slab`, `fusion-containment`) plus optional matched PyTorch (`--distributed` NCCL over TCP) and ExLlamaV3 baselines.
- [`export_preview.py`](export_preview.py) — Deterministic stdlib exporter generating all 6 `faberlang/paper-02-cluster-scaling` JSONL splits (`summary`, `nvlink_stencil`, `exl3_trellis_slab`, `fusion_containment`, `topology_links`, `environments`) with `--check` and `--lint-check`.
- [`test_cluster_bench.py`](test_cluster_bench.py) — Unit tests for cost-effective GPU ranking, `auto` tier selection, rung scaling, two-point slope math, verification parsing, receipt scrubbing, and loopback TCP roofline probes.
- [`test_export_preview.py`](test_export_preview.py) — Unit tests for deterministic 6-split export, drift checking, schema linting, and end-to-end validation against `skills/datasets/scripts/dataset-lint.py`.

---

## Quick Start: Zero-Dollar Local Loopback End-to-End Test

Verify the full receipt -> `export_preview.py` -> `dataset-lint.py` pipeline locally with zero cloud spend:

```bash
# 1. Run 1x1 local loopback smoke (emits scrubbed JSON receipt + SHA256SUMS.txt)
python3 papers/02-multi-node-gpu-cluster-scaling/harness/cluster_bench.py \
  --local-loopback --local-device cpu --pods 1 --gpus-per-pod 1 \
  --study dry-run-smoke --tier smoke --reps 1 \
  --out-dir /tmp/p02-local-smoke

# 2. Export all 6 Paper 02 dataset splits with schema lint & preview card
python3 papers/02-multi-node-gpu-cluster-scaling/harness/export_preview.py \
  --receipts /tmp/p02-local-smoke \
  --out-dir /tmp/p02-preview-ds \
  --repo-root /tmp \
  --lint-check --write-card

# 3. Verify byte-identical determinism (--check) and HF dataset linter compliance
python3 papers/02-multi-node-gpu-cluster-scaling/harness/export_preview.py \
  --receipts /tmp/p02-local-smoke \
  --out-dir /tmp/p02-preview-ds \
  --repo-root /tmp --check

python3 skills/datasets/scripts/dataset-lint.py \
  --dataset-dir /tmp/p02-preview-ds \
  --repo-root /tmp
```

When running with a `faber-edge` binary supporting `faber worker --join`, pass `--pods 2` to exercise multi-process loopback mTLS transport (`127.0.0.1`) locally as well.

---

## Cloud Cluster Configuration & Cost-Effective Defaults

No provider endpoint, container image, or credential is hardcoded. Cloud runs default to `faber-v1.35.0` (override with `--faber-url`). Supply provider settings via environment variables or CLI flags:

```bash
export CLUSTER_API_BASE="https://<cloud-pod-v2-api-host>"
export CLUSTER_API_KEY="<bearer-token>"       # or --api-key-file /path/to/key
export CLUSTER_IMAGE="<cuda-pytorch-image>"
```

### Cost-Effective Multi-Pod First

By default, `cluster_bench.py` ranks **cheapest homogeneous same-DC NVIDIA GPUs with `>= 24 GB` VRAM** first (`NVIDIA A40`, `NVIDIA GeForce RTX 4090`, `NVIDIA L40S`, `NVIDIA RTX A5000`, `NVIDIA RTX A6000`, `NVIDIA GeForce RTX 3090`, `NVIDIA A100`), excluding expensive flagship cards (`H100`/`H200`/`B200`/`B300`) unless explicitly requested via `--prefer-sku`.

### `--tier` Presets (`auto`, `smoke`, `24gb`, `48gb`, `80gb`)

`--tier auto` inspects the discovered minimum per-GPU `nvidia-smi` `memory.total` across participating pods (`>= 72 GiB` -> `80gb`, `>= 42 GiB` -> `48gb`, otherwise `24gb`):

| Tier | `nvlink-stencil` (`f64`) | `exl3-trellis-slab` (4-bit `K=16384`) | `fusion-containment` (`f32`) |
| --- | --- | --- | --- |
| `smoke` | `rows=256`, `n_lo=4, n_hi=12`, `reps=2` | `rows=16384, layers=2`, `n_lo=1, n_hi=3`, `reps=2` | `N=65536, banks=4, epochs=2, steps=16`, `reps=2` |
| `24gb` | strong `4096`/`8192`; weak `1024*P` (`reps=3`) | strong `262144x2`/`1048320x1`; weak `1048320 x 2*P` (`reps=3`) | strong `33.6Mx4`; weak `33.6M x 2*P` (`S=128, E=2, reps=3`) |
| `48gb` | strong `4096`/`8192`/`16384`; weak `2048*P` | strong `262144x2`/`1048320x1`/`1048320x2`; weak `1048320 x 4*P` | strong `33.6Mx4`; weak `33.6M x 4*P` |
| `80gb` | strong `8192`/`16384`/`32760`; weak `4096*P` | strong `1048320x1`/`1048320x4`; weak `1048320 x 8*P` | strong `33.6Mx8`; weak `33.6M x 8*P` |

### `--study` Presets

```bash
# Dry-run smoke (~$0.50-$2) validating every stage end-to-end
python3 papers/02-multi-node-gpu-cluster-scaling/harness/cluster_bench.py \
  --study dry-run-smoke --tier smoke --pods 2 --gpus-per-pod 1 --same-dc \
  --max-cost-hr 5 --deadline-min 10 --out-dir /tmp/p02-smoke

# Study 1: Fixed-P topology decomposition (e.g., 1x8, 2x4, 4x2, 8x1)
python3 papers/02-multi-node-gpu-cluster-scaling/harness/cluster_bench.py \
  --study study1-topology --pods 4 --gpus-per-pod 2 --same-dc --tier auto \
  --max-cost-hr 12 --deadline-min 20 --out-dir /tmp/p02-study1-4x2

# Study 2: Strong + weak scaling across P=1,2,4,8
python3 papers/02-multi-node-gpu-cluster-scaling/harness/cluster_bench.py \
  --study study2-scaling --pods 4 --gpus-per-pod 1 --same-dc --tier auto \
  --max-cost-hr 10 --deadline-min 25 --out-dir /tmp/p02-study2-4x1

# Study 3: Distance & heterogeneity (cross-DC / worldwide / asymmetric)
python3 papers/02-multi-node-gpu-cluster-scaling/harness/cluster_bench.py \
  --study study3-distance-het --pod-gpu-counts 2,1,1 --tier auto \
  --max-cost-hr 12 --deadline-min 20 --out-dir /tmp/p02-study3-asym

# Study 4: Matched PyTorch (--distributed NCCL over TCP) & optional ExLlamaV3 baselines
python3 papers/02-multi-node-gpu-cluster-scaling/harness/cluster_bench.py \
  --study study4-baselines --pods 2 --gpus-per-pod 1 --same-dc --tier auto \
  --max-cost-hr 10 --deadline-min 20 --out-dir /tmp/p02-study4-2x1
```

---

## Methodology, Telemetry & Hygiene

- **Two-point slope timing (`nvlink-stencil`, `exl3-trellis-slab`):** Executes paired `n_lo` and `n_hi` runs per repeat and computes `loop_gpu_ms = sum_k(T_k(n_hi) - T_k(n_lo)) / ((n_hi - n_lo) * P)`, `gpu_busy_slope_ms`, per-partition `max_partition_gpu_ms` from `cluster.workers[].partitions[].gpu_busy_ns`, `exec_ms`, and full `span` byte/sync/link breakdowns.
- **Network roofline calibration:** Every receipt captures pairwise `M x M` TCP RTT (`min`/`median`/`p95`/`max` ms across 10 probes per pair) and pure-stdlib Python 1-stream & 4-stream TCP throughput (`tcp_1stream_gbps`, `tcp_4stream_gbps`) between anonymized `pod-0..pod-(M-1)`.
- **Strict scrubbing & checksums:** Every IP address, pod ID, bearer token, secret, local filesystem path, and hostname is scrubbed before writing JSON receipts, and `SHA256SUMS.txt` is emitted alongside receipts in `--out-dir`.
- **Unit tests & public hygiene:**

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest \
  papers/02-multi-node-gpu-cluster-scaling/harness/test_cluster_bench.py \
  papers/02-multi-node-gpu-cluster-scaling/harness/test_export_preview.py

./scripta/check-public-hygiene
```
