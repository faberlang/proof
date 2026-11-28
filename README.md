# Proof — Real-World Faber Workloads & Benchmarks

**Proof** is the public benchmark and workload suite for [Faber](https://faberlang.dev). It hosts real-world Faber programs, physical simulations, SmolLM2 inference, autograd/training workloads, and CPU/GPU benchmarks verified against prebuilt `faber` binaries.

> **Experimental.** Like Faber itself, this repository is experimental until Faber 2; workloads and interfaces change as the language evolves.

## Install `faber`

Install a prebuilt `faber` binary from [`faberlang/releases`](https://github.com/faberlang/releases/releases/latest) (documentation at [faberlang.dev](https://faberlang.dev)), and ensure `faber` is on your `PATH` (or set `FABER_BIN=/path/to/faber`).

## Running Smoke Checks

```bash
./scripta/check-smoke --device cpu
./scripta/check-smoke --device metal
```

## Planned Suite Layout

- `simulations/` — End-to-end physical and numerical simulations
- `inference/` — SmolLM2 inference throughput rungs and Python `f64` references
- `bench/` — Cross-target fixed-work benchmarks
- `training/` — Autograd and training workloads
- `stencil/` — Stencil compute benchmarks
- `bench-gpu/` — GPU benchmarks and external baselines

## License

Dual-licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT License](LICENSE-MIT) at your option.
