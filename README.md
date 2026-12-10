# Proof — Real-World Faber Workloads & Benchmarks

**Proof** is the public benchmark and workload suite for [Faber](https://faberlang.org). It hosts real-world Faber programs, physical simulations, SmolLM2 inference, autograd/training workloads, and CPU/GPU benchmarks verified against prebuilt `faber` binaries.

> **Experimental.** Like Faber itself, this repository is experimental until Faber 2; workloads and interfaces change as the language evolves.

## Technical Papers (PDF)

Built automatically from LaTeX sources and published inline via [GitHub Pages](https://faberlang.github.io/proof/) (see [`papers/README.md`](papers/README.md) for the full roadmap):

| # | Title | Version | PDF |
| :---: | --- | --- | --- |
| `00` | [Introducing Faber](papers/00-introducing-faber/README.md) | Rev 2 (`1.33.0`, living) | [00-introducing-faber.pdf](https://faberlang.github.io/proof/papers/00-introducing-faber.pdf) |
| `01` | [Single-Source GPU Computing from Laptop to 8× B300](papers/01-single-source-gpu-scaling/README.md) | Rev 2 (`faber 1.33.0`) | [01-single-source-gpu-scaling.pdf](https://faberlang.github.io/proof/papers/01-single-source-gpu-scaling.pdf) |
| `03` | [One Sign, One Job: Lexical Semiotics, Mathematical Glyphs, and Positional Keywords in Faber](papers/03-lexical-semiotics/README.md) | `faber 1.33.0` | [03-lexical-semiotics.pdf](https://faberlang.github.io/proof/papers/03-lexical-semiotics.pdf) |

## Install `faber`

Install a prebuilt `faber` binary from [`faberlang/releases`](https://github.com/faberlang/releases/releases/latest) (documentation at [faberlang.org](https://faberlang.org)), and ensure `faber` is on your `PATH` (or set `FABER_BIN=/path/to/faber`).

## Suite Layout

- `simulations/` — 10 end-to-end physical and numerical simulations with compact reference oracles
- `inference/` — SmolLM2-360M inference throughput rungs and Python `f64` references
- `audio/` — Audio/speech model workloads and kernel parity benchmarks (`cohere-transcribe` on top of `gradus:*`)
- `bench/` — Cross-target fixed-work benchmarks (`faber perf bench`)
- `training/` — Autograd and training throughput rungs
- `stencil/` — Finite-volume shallow-water stencil throughput rungs
- `bench-gpu/` — GPU and external-baseline (Numba, NumPy, SciPy, MLX, PyTorch) performance scenarios
- `workloads/` — Curated end-to-end showcase workloads (`cad-slicer`, `bio-align`, `bio-md`, `qr-static`, `video-decode`, `fuse-filesystem`, `numpy-bench`, `db-hardening`)
- `workload_profiles/` — Cloud GPU workload profile definitions
- `papers/` — Numbered technical paper series ([Paper 00: Introducing Faber](https://faberlang.github.io/proof/papers/00-introducing-faber.pdf), published via [GitHub Pages](https://faberlang.github.io/proof/))

## Running Suites & Drivers

ML workloads under `inference/` and `training/` (outside `clean-room/`) import
device-neutral kernels from [`faberlang/gradus`](https://github.com/faberlang/gradus).
Check out `gradus` alongside `proof` (`../gradus/src`) or pass
`--library-home <parent-dir-of-gradus>`. The `scripta/check-smoke`,
`scripta/corpus-ramp`, and `scripta/audit-codegen` drivers auto-detect a
sibling `../gradus/src` checkout when present.

```bash
# Smoke check across the Phase 1 suites
./scripta/check-smoke --device cpu
./scripta/check-smoke --device metal

# Run individual corpus suites (pass --library-home .. when gradus sits beside proof)
faber corpus bench --target clif-jit --device cpu
faber corpus simulations --target clif-jit --device cpu
faber corpus inference --library-home .. --target clif-jit --device metal
faber corpus training --library-home .. --target clif-jit --device metal

# Cross-target fixed-work timing
faber perf bench

# Throughput ramp & MLX ceiling comparison (macOS with MLX)
./scripta/corpus-ramp --suite inference --device metal
./scripta/corpus-ramp --suite training --device metal --json /tmp/training-ramp.json
./scripta/training-ceiling --compare /tmp/training-ramp.json
```

## License

Dual-licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT License](LICENSE-MIT) at your option.
