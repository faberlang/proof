# Paper 08: Local Static Facts Without an SMT Solver: Unified Narrowing, Proven Indexing, and Policy Generics

**Pinned Language & Static-Analysis Report (`faber 1.33.0`, `2026-12-07`)**

**Read online:** [08-local-static-facts.pdf](https://faberlang.github.io/proof/papers/08-local-static-facts.pdf) (built and published automatically via [GitHub Pages](https://faberlang.github.io/proof/)).

This directory contains the LaTeX manuscript, verified `.fab` example programs, bibliography, and reproducible build/verification driver for **Paper 08** in the Faber Technical Papers series.

## Building

Requires [`tectonic`](https://tectonic-typesetting.github.io/) (or `xelatex` + `bibtex`), a usable `faber` compiler binary (`FABER_BIN=/path/to/faber` or `faber` on `PATH`), and `pdftotext` (`poppler-utils`). The default build is a **verified build**:

```bash
./scripta/build
```

A verified build:
1. Runs `faber check --deny-warnings` on every `examples/*.fab` file.
2. Executes every example and asserts exact verbatim `stdout` (including `--device cpu` parity on `examples/05_unified_iteration.fab`).
3. Runs `scripta/verify-prose-probes.py` to live-verify every cited diagnostic code, narrowing/invalidation boundary, GPU Metal shader proven-index check elision, and branch-free policy monomorphization against `faber 1.33.0`.
4. Compiles `main.tex` via `tectonic` (or `xelatex` + `bibtex`) and fails on any `Missing character`, undefined citation/reference, or `Overfull \hbox`.
5. Extracts text from the compiled PDF with `pdftotext` and verifies every embedded `.fab` listing matches source codepoint-verbatim per trimmed line and re-passes `faber check --deny-warnings`.
6. Runs `../../scripta/check-public-hygiene`.

Pass `--unverified` to compile typography without a `faber` binary (PDF listing extraction still runs if `pdftotext` is present). Built PDFs are gitignored (`08-local-static-facts.pdf`).

## Structure

- `main.tex` — Single-column technical report wrapper (`Libertinus` + `JuliaMono`).
- `sections/` — Modular sections (`01-intro.tex` through `08-conclusion.tex`).
- `examples/` — Five live-verified `.fab` programs embedded verbatim in the paper.
- `references.bib` — Primary-source bibliography covering occurrence typing, abstract interpretation, optimizer BCE, SMT/dependent verification, compile-time parameterization, and clause-based iteration.
- `reviews/` — Scrubbed archive of independent cold-read peer reviews.
- `scripta/` — Reproducible verification driver (`build`), PDF listing round-trip checker (`verify-pdf-listings.py`), live diagnostic/lowering probe suite (`verify-prose-probes.py`), and build regression tests (`test_build.py`).
