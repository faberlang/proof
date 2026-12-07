# Paper 01: Single-Source GPU Computing from Laptop to 8× B300

**Pinned Empirical Technical Report (`faber 1.33.0-pre`, December 2026)**

This directory contains the LaTeX source, bibliography, and reproducible build/verification scripts for **Paper 01** in the Faber Technical Papers series:

> *Single-Source GPU Computing from Laptop to 8× B300: An Empirical Evaluation of Faber Against CUDA C++, ExLlamaV3, and PyTorch*

## Building Locally

```bash
# Verified build (runs JSON receipt cross-check + Tectonic + pdftotext + hygiene check)
./papers/01-single-source-gpu-scaling/scripta/build

# Unverified build (skips optional faber CLI check, still runs receipt cross-check + hygiene)
./papers/01-single-source-gpu-scaling/scripta/build --unverified
```

The built PDF is written to `papers/01-single-source-gpu-scaling/01-single-source-gpu-scaling.pdf` (gitignored) and published automatically to GitHub Pages on merge to `main`.
