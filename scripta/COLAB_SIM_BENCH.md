# Colab Simulation Metrics Harness (`scripta/colab-sim-bench`)

Reproducible, headless GPU benchmarking harness for `simulations/` on Google Colab (`sm_80+`: `L4`, `G4`, `A100`, `H100`). Intended to run on an authorized Linux host on a schedule or release trigger to track compiler performance over time.

## Prerequisites

1. `google-colab-cli` (`colab`) installed on `PATH`, `~/.local/bin/colab`, or set via `COLAB_BIN` / `--colab-bin`.
2. Authenticated Colab account (`colab usage` exits `0` and shows compute-unit balance).
   - For headless/service credentials, pass `--colab-config <oauth-client.json>` and/or `--colab-auth oauth2|adc`.
3. Optional `GITHUB_TOKEN` or `GH_TOKEN` in the environment to avoid unauthenticated GitHub Releases API rate limits when resolving `faber-edge`.

## 1. Zero-Cost Preflight

Verifies `colab` auth, active session count, and `faber-edge` resolution (including exact compiler commit SHA from `edge-x86_64-unknown-linux-gnu.json`) without starting a VM:

```bash
./scripta/colab-sim-bench --check-env
```

Inspect the exact workload matrix without spending compute units:

```bash
./scripta/colab-sim-bench --gpu L4 --suite all --dry-run
```

## 2. Longitudinal Automation Commands

### Rolling L4 Sweep (skips automatically if `faber-edge` SHA is unchanged)

Runs the 2-point timing sweet-spot suite + smoke golden verification on `L4` (`~2.33 CU/hr`, ~4 min per run), appends flat rows to `history.jsonl`, writes the full receipt JSON, and renders a Markdown summary. For persistent storage on a runner host, point `--out`, `--history-jsonl`, and `--markdown-out` at a directory outside `target/` so `cargo clean` or target pruning never deletes the ledger:

```bash
METRICS_DIR="${METRICS_DIR:-target/colab-sim-bench}"
./scripta/colab-sim-bench \
  --gpu L4 \
  --suite all \
  --samples 3 \
  --safe-compare \
  --out "$METRICS_DIR/latest-l4.json" \
  --history-jsonl "$METRICS_DIR/history.jsonl" \
  --skip-if-seen \
  --markdown-out "$METRICS_DIR/latest-l4.md"
```

Use `--exclude a2-flood,global-flood` whenever a specific simulation is temporarily quarantined, or `--only <sim1,sim2>` for targeted runs.

### FP64 Sweep on A100 (`global-flood`)

`L4` runs FP64 at 1/64 rate; run `global-flood` on `A100` (or `H100`) for true FP64 scaling:

```bash
./scripta/colab-sim-bench \
  --gpu A100 \
  --suite all \
  --only global-flood \
  --samples 3 \
  --history-jsonl target/colab-sim-bench/history.jsonl \
  --skip-if-seen \
  --markdown-out target/colab-sim-bench/latest-a100-fp64.md
```

### Testing a Local Linux `faber` Binary (no waiting for `faber-edge`)

```bash
./scripta/colab-sim-bench \
  --gpu L4 \
  --suite sweet-spot \
  --faber-bin /path/to/linux/faber \
  --faber-sha "$(git rev-parse HEAD)" \
  --compare target/colab-sim-bench/baseline.json \
  --fail-on-regression 15 \
  --markdown-out target/colab-sim-bench/ab-report.md
```

### Offline Comparison of Two Existing Receipts

```bash
./scripta/colab-sim-bench \
  --compare-only prev-receipt.json curr-receipt.json \
  --fail-on-regression 15
```

## 3. Outputs & Longitudinal Schema

- **Per-run receipt JSON** (`--out`, default `target/colab-sim-bench/<utc>-<gpu>-<suite>-<sha>.json`):
  Full `schema_version: 1` receipt with `faber_sha`, `faber_built_at`, `faber_version`, `git_head`, `gpu_info`, per-point `warmup_s`/`samples_s`/`median_s`, metered `--stats-file` (`gpu_busy_ms`, `exec_ms`, `prep_ms`, `launches`, `blocking_waits`), golden verdicts (`EXACT`/`CONFORMING`), and 2-point slopes (`gpu_ms_per_unit`, `wall_ms_per_unit`, `fixed_overhead_s`).
- **Append-only ledger** (`--history-jsonl`):
  One flat JSON object per `(run, sim, mode)` with `timestamp_utc`, `faber_sha`, `radix_git_head`, `gpu`, `sim`, `mode`, `unit`, `lo_gpu_ms`, `hi_gpu_ms`, `gpu_ms_per_unit`, `wall_ms_per_unit`, `hi_launches`, `hi_waits`, `smoke_golden`, and `status`.

## 4. Guardrails & Exit Codes

- **No `T4`**: Rejected immediately (exit `2`) because `radix-kir-ptx` emits `.target sm_80` (`T4` is `sm_75`).
- **Verified provenance**: resolves `x86_64-unknown-linux-gnu.identity.json` alongside the release tarball and verifies both `archiveSha256` and `binarySha256` on the Colab VM before executing (failing hard if the mutable tag rotates mid-download).
- **Complete-run dedup**: `--skip-if-seen` only skips when a prior `kind: "run"` entry with `status: "ok"` matches the exact `(faber_sha, gpu, suite, radix_git_head, selection)` tuple (`smokes`, `sweet_spots`, `safe_compare`).
- **Guaranteed teardown**: Every run arms session cleanup before invoking `colab new`, stopping the session in `finally`, on failed creation, and on `SIGINT`/`SIGTERM` (unless `--keep-session` is passed).
- **Single-connection execution**: Uploads one tarball + `plan.json` and runs inside one persistent `colab exec` stream with flushed progress lines to avoid websocket reconnect stalls.
- **Exit codes**:
  - `0`: All workloads passed (or skipped via `--skip-if-seen` / `--check-env` / `--dry-run`).
  - `1`: Harness, network, or Colab runtime failure.
  - `2`: Invalid CLI arguments or failed `--check-env` preflight.
  - `3`: Simulation runtime failure (`rc != 0`), golden mismatch, or GPU slope regression exceeding `--fail-on-regression`.
