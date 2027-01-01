# AGENTS.md — `faberlang/proof`

**Proof** is the public benchmark, simulation, ML/audio workload, technical paper (`papers/`), and Hugging Face dataset (`datasets/`) repository for [Faber](https://faberlang.org), verified against prebuilt `faber` binaries (`FABER_BIN` or `PATH`).

## Skills & Contribution Policy

- **Technical papers:** Load [`skills/papers/SKILL.md`](skills/papers/SKILL.md) before authoring, editing, building, or reviewing anything under `papers/`.
- **Hugging Face datasets:** Load [`skills/datasets/SKILL.md`](skills/datasets/SKILL.md) before chartering, building, reviewing, or publishing under `datasets/`.
- **Contribution boundary ([`CONTRIBUTING.md`](CONTRIBUTING.md)):** No unsolicited external PRs and no external `.github/` changes; discuss proposed changes in an issue first.

## Repository Layout

| Path | Purpose |
| --- | --- |
| `simulations/` | Physical and numerical simulations with reference oracles (`corpus.toml`) |
| `inference/` | SmolLM2-360M inference throughput rungs (`clean-room/` + `gradus:*` cases) |
| `audio/` | Audio/speech workloads (`cohere-transcribe` on `gradus:*`) |
| `bench/` | Cross-target fixed-work microbenchmarks (`faber perf bench`) |
| `training/` | Autograd and training throughput rungs (`clean-room/` + `gradus:*` cases) |
| `stencil/` | Finite-volume shallow-water stencil throughput rungs |
| `bench-gpu/` | GPU and external-baseline scenarios (`case.toml` manifests) |
| `workloads/` | End-to-end showcase workloads (`cad-slicer`, `bio-align`, `bio-md`, `qr-static`, `video-decode`, `fuse-filesystem`, `numpy-bench`, `db-hardening`) |
| `workload_profiles/` | Cloud GPU workload profile definitions |
| `papers/` | Living overview (`00-introducing-faber`) and numbered technical reports |
| `datasets/` | Hugging Face dataset manifests, exporters, and Dataset Cards |
| `scripta/` | Drivers and validators (`check-public-hygiene`, `check-smoke`, `audit-codegen`, `check-bench-gpu-manifests`, `corpus-ramp`, `training-ceiling`, `ladder/`) |
| `skills/` | Repo skills (`papers/`, `datasets/`) |

## Rules & Hygiene

- **Public hygiene gate:** Run `python3 scripta/check-public-hygiene` before every commit. Never commit raw receipts, logs, `receipts/`, `results/`, `oracle-out/`, `__pycache__/`, internal hostnames, or local filesystem paths.
- **Clean-room isolation:** `.fab` files under `*/clean-room/` may only import `norma:*` or relative `./` modules (enforced by `scripta/check-public-hygiene`).
- **Library home for ML/audio workloads:** Suites outside `clean-room/` that import `gradus:*` (`inference/`, `training/`, `audio/`) require `--library-home <dir>` pointing to a parent directory containing a `gradus/src` library checkout. Drivers (`scripta/check-smoke`, `scripta/corpus-ramp`, `scripta/audit-codegen`) auto-detect a sibling `../gradus/src` checkout when present.
- **Faber-first tooling:** Prefer pure-Faber `fsh` scripts (e.g., `scripta/audit-codegen`, `scripta/check-smoke`) and co-located `+++ faber test` blocks. Keep Python only for external ecosystem baselines (NumPy, SciPy, MLX, PyTorch, Numba) or existing Python validators.
- **Benchmark discipline:** Inspect emitted Metal/PTX kernels with `./scripta/audit-codegen`, run with prebuilt `faber` (`FABER_BIN` or `PATH`), and never weaken reference oracles or checks.

## Verification Commands

```bash
# 1. Public hygiene leak & clean-room import gate (required before commit)
python3 scripta/check-public-hygiene

# 2. Smoke suites across CPU and Metal (Apple Silicon)
./scripta/check-smoke --device cpu
./scripta/check-smoke --device metal

# 3. Validate bench-gpu/*/case.toml performance manifests
./scripta/check-bench-gpu-manifests

# 4. Run corpus suites, cross-target timing, and kernel codegen audits
faber corpus bench --target clif-jit --device cpu
faber corpus simulations --target clif-jit --device cpu
faber corpus inference --library-home <dir> --target clif-jit --device metal
faber perf bench
./scripta/audit-codegen <source.fab>
```
