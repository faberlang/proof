# Faber Technical Papers

This directory hosts the numbered technical paper series for the **Faber** programming language, its **Radix** compiler, the **Gradus** ML library, and the **Proof** verification and workload suite.

## Series Governance

- **Paper 00 (*Introducing Faber*)** is the permanent **living overview** of the language. It is revised in place (`Rev 1`, `Rev 2`, …) as core language pillars or edition milestones evolve, keeping the entry point durable without coupling it to per-commit benchmark churn.
- **Numbered topic papers (`01`, `02`, `03`, …)** are **pinned point-in-time technical reports** assigned sequentially as subsystems mature (tensors & kernels, destination-owned numerics, compile-time AD & Gradus, empirical authoring studies, etc.). Minor errata or clarifications revise the same number in place; generational redesigns receive a new number with a superseding banner on the earlier report.
- **Exhaustive syntax & grammar authority** lives outside this paper series in the Faber language skill (`SKILL.md`) and generated `EBNF.md`.

## Index

PDFs are built automatically from LaTeX sources and published inline via [GitHub Pages](https://faberlang.github.io/proof/) (never committed to Git).

| # | Title | Kind | Status | PDF |
| :---: | --- | --- | --- | --- |
| `00` | [Introducing Faber](00-introducing-faber/README.md) | Living overview | Rev 2 (`1.33.0-pre`) | [00-introducing-faber.pdf](https://faberlang.github.io/proof/papers/00-introducing-faber.pdf) |
| `01` | [Single-Source GPU Computing from Laptop to 8× B300](01-single-source-gpu-scaling/README.md) | Pinned empirical report | `faber 1.33.0-pre` (`2026-12-07`) | [01-single-source-gpu-scaling.pdf](https://faberlang.github.io/proof/papers/01-single-source-gpu-scaling.pdf) |
