# Paper 02 Pre-Work: Multi-Node GPU Cluster Smoke Verification

**Status:** Pre-work feasibility & correctness verification (`faber 1.34.0` / `faber-edge`, `2026-12-08`)  
**Scope:** End-to-end multi-pod correctness proof for unchanged single-source `.fab` workloads over TCP/mTLS before the dedicated 16–256 GPU high-bandwidth scaling study for Paper 02.

This folder records what is **already proven to work**, what **constraints and failure modes** were encountered during initial multi-pod bring-up, the reusable launcher script ([`cluster_smoke.py`](cluster_smoke.py)) with unit tests ([`test_cluster_smoke.py`](test_cluster_smoke.py)), and four scrubbed JSON run captures under [`runs/2026-12-08-faber-edge/`](runs/2026-12-08-faber-edge/) so the future Paper 02 research and data-analysis pass has a grounded starting point.

---

## 1. What Is Already Proven to Work

All cloud runs below installed a public prebuilt `faber-edge` Linux release binary (`faber 1.34.0`, zero on-pod compilation) onto stock CUDA containers and executed **unchanged** workloads from `faberlang/proof` (`606ccac`) and `faberlang/gradus` using:

- Coordinator (`NODE_RANK=0`): `faber run --device cuda --cluster env --token-file /tmp/cluster.token ...`
- Workers (`NODE_RANK=1..N-1`): `faber worker --join <coord-ip>:<port> --device cuda --bind 0.0.0.0:0 --token-file /tmp/cluster.token`

The initial `2×1` smoke ran on pre-fix commit `0c6dc4077d` (passing parity with `eof_noise = 1` teardown warnings that surfaced the transport fixes in Section 3); the `4×1`, `8×1`, asymmetric `3+2+1+1+1`, and local Metal runs all used post-fix commit `aec519beac` (`eof_noise = 0`).

### Verified Multi-Pod Matrix

| Run Capture | `faber` Commit | Topology | Hardware & Geography | Overlay RTT | `nvlink-stencil/smoke` | `exl3-trellis-slab -- 1 1024 1` | `fusion-containment/smoke` | `fusion-containment -- 4096 16 2 1 150 0` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [`2x1-a100-samedc.json`](runs/2026-12-08-faber-edge/2x1-a100-samedc.json) | `0c6dc4077d` *(pre-fix)* | `2×1` (2 pods, 2 GPUs) | `2× A100-SXM4-80GB` (`US-KS-2`) | Same-DC | **PASS** (`8.1s`, `mismatches,0`, `network_bytes=4,194,304`, `eof_noise=1`) | **PASS** (`9.8s`, `mismatches 0`, `network_bytes=65,776`, `eof_noise=1`) | *(covered in 4×1 / 8×1 / asym)* | **PASS** (`17.3s`, `mismatches,0`, `network_bytes=67,600`, `eof_noise=1`) |
| [`4x1-h100-crossdc.json`](runs/2026-12-08-faber-edge/4x1-h100-crossdc.json) | `aec519beac` | `4×1` (4 pods, 4 GPUs) | `3× H100 80GB HBM3` (`US-GA-2`) + `1× H100 80GB HBM3` (`US-CA-2`) | `1.3–970.8ms` | **PASS** (`13.3s`, `mismatches,0`, `network_bytes=12,582,912`, `eof_noise=0`) | **PASS** (`26.4s`, `mismatches 0`, `network_bytes=197,328`, `eof_noise=0`) | **PASS** (`30.0s`, `e_ok,1`, `network_bytes=224,520`, `eof_noise=0`) | **PASS** (`41.0s`, `mismatches,0`, `network_bytes=202,800`, `eof_noise=0`) |
| [`8x1-worldwide-het.json`](runs/2026-12-08-faber-edge/8x1-worldwide-het.json) | `aec519beac` | `8×1` (8 pods, 8 GPUs) | 5 regions / 2 continents (`EUR-IS-2`, `US-IL-1`, `CA-MTL-3`, `US-KS-2`, `EU-CZ-1`), 3 CUDA arches (Ampere `A100`, Ada `RTX 6000 Ada`, Blackwell `RTX PRO 6000 / MIG`) | Up to `2,367ms` | **PASS** (`66.2s`, `mismatches,0`, `network_bytes=29,360,128`, `eof_noise=0`) | *(not included in 8×1 script)* | **PASS** (`111.8s`, `e_ok,1`, `network_bytes=523,880`, `eof_noise=0`) | *(hit 6m cap with Iceland coordinator)* |
| [`asym-3-2-1-1-1-worldwide.json`](runs/2026-12-08-faber-edge/asym-3-2-1-1-1-worldwide.json) | `aec519beac` | `3+2+1+1+1 = 8 GPUs` (5 asymmetric pods) | `3× A100-SXM4-80GB` (`US-KS-2`) + `2× RTX PRO 6000 Blackwell MIG 1g.24gb` (`EUR-IS-2`) + `1× GeForce RTX 3090` (`EU-CZ-1`) + `1× GeForce RTX 4090` (`US-IL-1`) + `1× A100-SXM4-80GB` (`US-WA-1`) | `43.2–758.5ms` | **PASS** (`46.2s`, `mismatches,0`, `peer_bytes=12,582,912`, `network_bytes=16,777,216`, `eof_noise=0`) | **PASS** (`106.6s`, `mismatches 0`, `peer_bytes=66,256`, `network_bytes=394,176`, `eof_noise=0`) | **PASS** (`84.9s`, `e_ok,1`, `peer_bytes=74,928`, `network_bytes=448,952`, `eof_noise=0`) | *(hit 7m wall-clock cap after starting)* |
| Local Metal sanity (`$0`) | `aec519beac` | `2×1` & `8×1` OS processes | Single Apple Silicon host over loopback mTLS (`faber 1.34.0`) | `<1ms` | *(N/A: Metal lacks FP64)* | **PASS** (`4.36s`, `eof_noise=0`) | **PASS** (`6.28s`, `eof_noise=0`) | **PASS** (`6.15s`, `eof_noise=0`) |

### Key Verified Capabilities

1. **Zero-source-change multi-node execution:** Every workload ran directly from the existing single-source `.fab` files with no cluster-specific annotations, rank math, or manual collectives.
2. **Automatic asymmetric GPU discovery & hybrid intra-pod / inter-pod transport:**
   - On `3 + 2 + 1 + 1 + 1 = 8 GPUs`, neither `faber run` nor `faber worker` received per-pod GPU counts. Cluster bootstrap discovered `5 workers, 8 partitions` automatically (`3, 1, 2, 1, 1` partitions across the 5 pods).
   - On `nvlink-stencil/smoke`, `8×1` transferred `29,360,128` bytes across 7 network seams (`peer_bytes = 0`). On `3 + 2 + 1 + 1 + 1`, the runtime kept the 3 intra-pod seams local (`peer_bytes = 12,582,912`) and transferred only the 4 inter-pod seams over WAN mTLS (`network_bytes = 16,777,216`), summing to the exact same `29,360,128` bytes.
3. **Cross-architecture CUDA PTX portability:** Across the suite, portable `sm_80` PTX executed across four NVIDIA architectures (Hopper `H100` in `4×1`, plus Ampere datacenter `A100` / consumer `RTX 3090`, Ada Lovelace `RTX 4090` / `RTX 6000 Ada`, and Blackwell `RTX PRO 6000` / `MIG` running *simultaneously* inside the same `8×1` and `3+2+1+1+1` clusters) with `mismatches = 0`.
4. **Clean mTLS transport lifecycle across WAN latencies (`aec519beac`):** Post-fix runs exceeding the 30-second RPC timeout (`fusion-containment-4096` at `41.0s`, `exl3-trellis-slab` at `106.6s`, `fusion-containment/smoke` at `111.8s`) completed with `eof_noise = 0` and clean worker exit codes (`[0, ..., 0]`).

---

## 2. What Does Not Work Yet, Limits, and Known Caveats

The Paper 02 research and evaluation pass must distinguish between **proven correctness** (above) and **unmeasured or constrained regimes**:

### A. Performance & Scaling Caveats (Do Not Cite Smoke Timings as Scaling Curves)
- **WAN overlay RTT dominates wall time:** The cloud smoke runs above used an encrypted software overlay network spanning 2–5 datacenters (`40ms–2,367ms` RTT). They validate *correctness, bootstrap, transport reliability, and topology generality*—not weak/strong scaling throughput.
- **Paper 02 scaling measurements require co-located high-bandwidth clusters:** True 16–256 GPU throughput curves must run on dedicated co-located multi-node clusters (high-bandwidth Ethernet / RoCE / InfiniBand / NVLink-domain fabrics) where inter-node RTT is microseconds rather than hundreds of milliseconds.

### B. Architectural Constraints in the Current Phase 1 Transport
- **Even work partitioning (`even_share`):** Work is partitioned evenly across all `P` GPUs regardless of per-GPU throughput. In heterogeneous clusters, the slowest GPU paces every collective/halo barrier. Throughput benchmarks should use homogeneous GPUs per cluster while noting heterogeneous correctness separately.
- **Global memory budget floor:** The cluster planner uses the minimum per-GPU memory budget across participating devices to determine slab vs. replica placement. Mixing 24 GB GPUs with 80 GB GPUs caps effective per-partition budget at 24 GB.
- **Non-divisible / prime `P`:** Workloads whose tiled or aligned slab readers require even divisibility fall back to replicated buffers when `P` does not divide the grid/row dimension cleanly.
- **Uniform backend & exact toolchain digest:** Every node in a cluster must use the same device backend (`cuda` or `metal`) and the exact same `faber` binary build digest.
- **All-to-all peer-channel cap (`<= 64` channels/worker):** The Phase 1 mesh opens direct mTLS peer channels up to `min(members * 2 + 2, 64)` per worker (~30 independent nodes in full all-to-all mode). Scaling to 64–256 GPUs either pairs `8–32` nodes × `8 GPUs/node` (staying under ~30 nodes) or requires checking/raising the peer-channel limit or moving to hierarchical/collective transports.
- **FP64 backend coverage:** `nvlink-stencil/smoke` uses `f64` and runs on CUDA; local Apple Silicon Metal smoke testing covers `exl3-trellis-slab` and `fusion-containment` only.

### C. Cloud Provider / Operational Friction Encountered (Not Compiler Bugs)
- **Account GPU concurrency cap (`8 GPUs`):** Attempting a 16-pod (`16×1`) standalone allocation on the test cloud account hit `HTTP 409 GPU_CONCURRENCY_EXCEEDED` at GPU #8, and dedicated instant-cluster provisioning returned `HTTP 409` on the standard account tier. Running 16–256 physical GPUs for Paper 02 requires an account quota increase or a dedicated multi-node cluster provider.
- **Same-host overlay hairpin failure:** Two standalone containers scheduled onto the same physical host (notably sibling MIG slices on one GPU) could not reach each other over the container overlay IP even while reaching every other region worldwide. [`cluster_smoke.py`](cluster_smoke.py) mitigates this by spreading Pass 1 across distinct `(region, sku)` pairs and running a 2-second `M×M` TCP mesh probe with exact clique selection before launching Faber.
- **Coordinator placement sensitivity:** Placing `NODE_RANK=0` in a remote high-RTT region significantly inflates barrier latency (as seen in the `8×1` run where the coordinator landed in `EUR-IS-2`). Electing the lowest-median-RTT pod as `NODE_RANK=0` resolves this.

---

## 3. Defects Uncovered & Fixed During Bring-Up (`0c6dc4077d` → `aec519beac`)

Four real runtime/planner defects were caught by live multi-pod runs and fixed in `faber-edge` (`aec519beac`) before recording the `4×1`, `8×1`, and `3+2+1+1+1` captures:

1. **Idle channel timeout on long WAN runs:** Admitted coordinator/peer channels previously expired after the 30-second RPC timeout while idle between launches, causing workloads exceeding 30 seconds to fail mid-run. Fixed with idle-safe record-boundary reads while keeping active frames and artifact uploads strictly deadline-bounded.
2. **Synchronous TLS accept stalling concurrent WAN joins:** A 1-second synchronous accept on the listener thread stalled concurrent high-RTT worker handshakes. Fixed by moving per-channel TLS accepts onto spawned threads with a WAN-safe timeout.
3. **Teardown `UnexpectedEof` log noise:** Worker sockets previously dropped without sending TLS `close_notify` and closed auxiliary channels ahead of primary channels (visible as `eof_noise = 1` in the `2×1` pre-fix capture). Fixed in `aec519beac` so clean shutdowns report `eof_noise = 0`.
4. **Block-reduction slab extent mismatch (`P = 2`):** `fusion-containment/smoke` (`N = 256`, `B = 1`) failed at `P = 2` when a halo reader's per-partition share exceeded the slab extent. Fixed in layout selection so buffers whose reader share exceeds slab extent stay replicated.

---

## 4. Running `cluster_smoke.py`

[`cluster_smoke.py`](cluster_smoke.py) is parameterized so no provider endpoint, container image, or credentials are hardcoded in the repository:

```bash
export CLUSTER_API_BASE="https://<cloud-pod-v2-api-host>"
export CLUSTER_API_KEY="<bearer-token>"      # or pass --api-key-file /path/to/key
export CLUSTER_IMAGE="<cuda-12.8-pytorch-ubuntu2404-image>"

# Example 1: 4-pod x 1-GPU homogeneous smoke
python3 papers/02-multi-node-gpu-cluster-scaling/pre-work/cluster_smoke.py \
  --pods 4 --gpus-per-pod 1 --max-cost-hr 20 --deadline-min 7 \
  --out-dir /tmp/cluster-4x1

# Example 2: 8-pod heterogeneous worldwide smoke (with 2 spares for exact clique pruning)
python3 papers/02-multi-node-gpu-cluster-scaling/pre-work/cluster_smoke.py \
  --pods 8 --spare 2 --gpus-per-pod 1 --heterogeneous-only --one-per-sku-dc \
  --max-cost-hr 25 --deadline-min 8 --out-dir /tmp/cluster-8x1

# Example 3: Asymmetric bag summing to 8 GPUs (3 + 2 + 1 + 1 + 1 across 5 pods)
python3 papers/02-multi-node-gpu-cluster-scaling/pre-work/cluster_smoke.py \
  --pod-gpu-counts 3,2,1,1,1 --max-cost-hr 30 --deadline-min 7 \
  --out-dir /tmp/cluster-asym-8
```

Safety defaults built into the launcher:
- Requires `https://` for `--api-base` and blocks cross-origin or scheme-downgrading redirects.
- Refuses to start if existing pods are already running on the account.
- Excludes B200/B300 SKUs unless `--allow-b200-b300` is explicitly passed.
- Tracks a single live-pod hourly spend ledger across all allocation branches, enforces `--deadline-min` across every step, reconciles uncertain creates by run ID, and fails non-zero if final teardown cannot be confirmed.

---

## 5. Starting Checklist for the Paper 02 Data Analysis Pass

1. **Provision co-located high-bandwidth multi-node hardware (16–256 GPUs):** Secure `2×8`, `4×8`, `8×8`, and up to `32×8` homogeneous nodes with InfiniBand / RoCE / high-bandwidth Ethernet (separate from WAN overlay tests).
2. **Pin a release version (`faber-version`):** Run all Paper 02 measurements against one immutable tagged release and archive scrubbed per-run JSONs under `runs/YYYY-MM-DD-vX.Y.Z/`.
3. **Measure both strong and weak scaling:** Pair `nvlink-stencil`, `fusion-containment`, `exl3-trellis-slab`, and larger problem sizes where compute dominates launch/sync overhead, recording `peer_bytes`, `network_bytes`, `gpu_busy_ns`, `host_blocked_ns`, and wall time across `P = 8, 16, 32, 64, 128, 256`.
4. **Add matched multi-node baselines:** Compare unchanged Faber workloads against matched CUDA+NCCL / MPI / PyTorch DDP/FSDP baselines on the exact same cluster and interconnect.
5. **Audit transport scaling walls:** Explicitly evaluate TCP/mTLS saturation vs. RDMA/NCCL transport progress, per-worker channel counts, and asymmetric/heterogeneous behavior as a separate qualitative capability study rather than mixing it into peak throughput curves.

---

## 6. Related Systems & Positioning Notes for Paper 02

When drafting Paper 02's related-work and positioning sections, distinguish clearly between **what makes Faber's heterogeneous/asymmetric multi-pod behavior unusual** and **where existing systems already go further**. This keeps the paper's claims precise and defensible under external peer review:

### Closest Adjacent Systems
- **Heterogeneous ML inference & decentralized training (`exo`, `llama.cpp` RPC, Petals/Hivemind, Prime Intellect DiLoCo, Nous DisTrO):**
  - Closest spiritual cousins for pooling arbitrary consumer and datacenter GPUs across a LAN or WAN (`exo` and `llama.cpp` RPC even mix Apple Silicon and NVIDIA hardware in one run).
  - *Difference from Faber:* These are fixed ML inference or distributed-optimizer runtimes partitioning predefined model layers or infrequent outer-loop weight updates, rather than a general-purpose single-source GPU language that automatically partitions supported workloads (such as the verified FP64 finite-difference stencil, particle-in-cell simulation, and quantized inference kernels, with documented fallback to replication where slab partitioning does not apply) and handles lockstep halo exchange.
- **Heterogeneous DNN graph compilers (Alpa, Metis, Whale, HexiScale):**
  - Automatically search for asymmetric parallelism plans across mixed GPU SKUs and unequal node counts using offline profiling.
  - *Difference from Faber:* Restricted to ML framework graphs (PyTorch/JAX/XLA) rather than general single-source GPU languages with automatic runtime GPU discovery.
- **Task-based HPC runtimes (Stanford Legion / Regent / Legate `cuNumeric`, StarPU, Charm++, Chapel):**
  - **Legion / Legate** is the closest general-purpose architectural peer: single-source logical region/task programs mapped onto asymmetric, heterogeneous multi-node clusters while automatically keeping intra-node transfers local and routing inter-node transfers over the network (GASNet/UCX).
  - *Difference from Faber:* Legion targets HPC clusters with a C++/Regent task-and-region model and typically relies on custom mappers for peak tuning, whereas the Faber smoke runs install one prebuilt `faber` toolchain binary (which JIT-compiles `.fab` source on the coordinator) and perform automatic per-node GPU discovery over mTLS TCP once standard cluster bootstrap parameters (`MASTER_ADDR`, `MASTER_PORT`, `NUM_NODES`, `faber worker --join`, and a bootstrap token) are supplied.
- **Single-source sharded array compilers (JAX `jax.sharding` / GSPMD / XLA):**
  - Very close on single-source automatic sharding and compiler-inserted collectives/halos, but designed around structured, homogeneous device meshes rather than ad-hoc asymmetric mixed-generation bags over WAN TCP.
- **Low-level CUDA + MPI and PyTorch + NCCL (`torchrun` / DDP / FSDP):**
  - CUDA-aware MPI (e.g., OpenMPI/UCX) can span asymmetric mixed-generation CUDA nodes using portable `sm_80` PTX and can select local CUDA IPC vs. inter-node network transports for device-buffer messages automatically, but a typical MPI baseline still requires explicit application-level domain decomposition, uneven rank-to-GPU binding, and halo buffer packing/exchange logic rather than deriving them from unchanged single-GPU source. Standard PyTorch + NCCL launchers assume uniform homogeneous nodes and require extensive manual environment and topology configuration to cross mixed consumer/MIG/NVLink hardware over overlay TCP.

### Honest Positioning Summary (What Is Rare vs. Current Gaps)
- **What is genuinely rare in the pre-work captures:** Running **unchanged single-source general GPU programs** (stencil, particle simulation, and quantized inference) via one prebuilt `faber` toolchain binary with automatic per-node GPU discovery after standard cluster bootstrap, across an asymmetric `3 + 2 + 1 + 1 + 1` bag spanning 5 regions, 2 continents, 3 CUDA generations, and mixed datacenter + consumer GeForce + MIG hardware—while automatically routing intra-pod seams over local device transfers (`peer_bytes`) and only inter-pod seams over WAN mTLS (`network_bytes`).
- **Where existing heterogeneous systems still lead Faber Phase 1:**
  - *Weighted/proportional load balancing:* `exo`, `llama.cpp` RPC, StarPU, and Metis weight partitions by per-GPU compute and VRAM; Faber Phase 1 splits work evenly (`even_share`, so the slowest GPU paces barriers) and sizes slabs to the smallest GPU's VRAM (`min_budget`).
  - *Cross-family hardware mixing:* `exo` and `llama.cpp` RPC can mix Metal and CUDA in a single run; Faber currently requires a single backend family (`cuda` or `metal`) per cluster.
  - *Elasticity and mid-run fault tolerance:* Petals and Ray tolerate nodes joining or leaving mid-execution; Faber Phase 1 assumes static cluster membership for the duration of a run.

