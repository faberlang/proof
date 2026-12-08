# Paper 10: Compile-Time Reverse-Mode Autodiff (AIR) and Pure-Faber Quantized ML (Gradus)

**Pinned Compiler & ML-Library Report (`faber 1.33.0`, `faberlang/gradus@342f1679`, `2026-12-07`)**

**Read online:** [10-autodiff-and-gradus.pdf](https://faberlang.github.io/proof/papers/10-autodiff-and-gradus.pdf) (built and published automatically via [GitHub Pages](https://faberlang.github.io/proof/)).

This directory contains the LaTeX manuscript, verified `.fab` example programs, bibliography, and reproducible build/verification driver for **Paper 10** in the Faber Technical Papers series.

## Building

Requires [`tectonic`](https://tectonic-typesetting.github.io/) (or `xelatex` + `bibtex`), a usable `faber` compiler binary (`FABER_BIN=/path/to/faber` or `faber` on `PATH`), and `pdftotext` (`poppler-utils`). The default build is a **verified build**:

```bash
./scripta/build
```

A verified build:
1. Runs `faber check -t clif --deny-warnings --deny-deprecated` on every `examples/*.fab` file (and also runs default `faber check --deny-warnings --deny-deprecated` on `examples/04_pure_faber_quantized_block.fab`).
2. Executes every example via both `faber run` and `faber run --device cpu`, asserting exact verbatim `stdout` and `engine: clif-jit` on `stderr`.
3. Runs `scripta/verify-prose-probes.py` to live-verify all **38** automated probes against `faber 1.33.0`: all 29 Table 2 refusal and trap triggers across all 18 rows, 4 Section 5.3 numeric-primitive guardrail refusals, and 5 positive/diagnostic behavior probes (StableHLO MLIR emission, `matmul` VJP runtime vs. `clif` AOT, `python` HIR-direct companion behavior, `relu` VJP singularity, and `float[1, 2, 1]`/`UE8M0` edges).
4. Compiles `main.tex` via `tectonic` (or `xelatex` + `bibtex`) and fails on any `Missing character`, undefined citation/reference, `Overfull \hbox`, `Overfull \vbox`, or `hyperref` PDF-string warning.
5. Extracts text from the compiled PDF with `pdftotext` and verifies every embedded `.fab` listing matches source codepoint-verbatim per trimmed line and re-passes `faber check -t clif --deny-warnings --deny-deprecated`.
6. Runs `../../scripta/check-public-hygiene`.

Pass `--unverified` (or `--skip-faber`) to compile typography without a `faber` binary (PDF listing text extraction still runs if `pdftotext` is present). Built PDFs are gitignored (`10-autodiff-and-gradus.pdf`).

## Structure

- `main.tex` — Single-column technical report wrapper (`Libertinus` + `JuliaMono`).
- `sections/` — Modular sections (`01-intro.tex` through `08-conclusion.tex`).
- `examples/` — Live-verified `.fab` programs embedded verbatim in the paper.
- `references.bib` — Primary-source bibliography (`plainurl`) covering AD compilers, MLIR/StableHLO, GPU kernels, and low-bit quantization formats/libraries.
- `scripta/build` — Reproducible verification, execution-assertion, glyph/hbox/vbox audit, PDF round-trip, and hygiene script.
- `scripta/verify-prose-probes.py` — Live verification of all 38 refusal, StableHLO, target-routing, and numeric-primitive probes.
- `scripta/test_build.py` — Unit tests for verification modes, log audits, and atomic PDF publication.
- `reviews/` — Scrubbed public archive of independent cold-read technical and community peer reviews.
