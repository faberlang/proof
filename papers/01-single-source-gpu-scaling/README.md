# Paper 01: Single-Source GPU Computing from Laptop to 8× B300

**Pinned Empirical Technical Report — Rev. 2 (`faber 1.33.0`, December 2026)**

This directory contains the LaTeX source, bibliography, and reproducible build/verification scripts for **Paper 01 (Rev. 2)** in the Faber Technical Papers series:

> *Single-Source GPU Computing from Laptop to 8× B300: An Empirical Evaluation of Faber Against CUDA C++, ExLlamaV3, and PyTorch*

All empirical measurements in Rev. 2 are pinned against the released `faber 1.33.0` (`faber-v1.33.0`) toolchain and the 14 immutable JSON receipts under `*/runs/2026-12-07-v1.33.0/`.

## Building Locally

```bash
# Verified build (runs faber 1.33.0 version + faber check across workloads,
# full table/TikZ 14-receipt JSON cross-check, Tectonic, pdftotext, and hygiene)
./papers/01-single-source-gpu-scaling/scripta/build

# Unverified build (skips live faber CLI invocation for CI; still runs full
# table/TikZ 14-receipt verification, Tectonic, pdftotext, and hygiene)
./papers/01-single-source-gpu-scaling/scripta/build --unverified
```

The built PDF is written to `papers/01-single-source-gpu-scaling/01-single-source-gpu-scaling.pdf` (gitignored) and published automatically to GitHub Pages on merge to `main`.
