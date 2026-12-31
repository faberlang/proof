# Paper 05: Purpose-Built Intermediate Representations in Faber

**Pinned Compiler Architecture Report (`faber 1.45.0`, `2026-12-31`)**

**Read online:** [05-four-purpose-built-irs.pdf](https://faberlang.github.io/proof/papers/05-four-purpose-built-irs.pdf) (built and published automatically via [GitHub Pages](https://faberlang.github.io/proof/)).

This directory contains the LaTeX manuscript, verified `.fab` example programs, bibliography, and reproducible build/verification driver for **Paper 05** in the Faber Technical Papers series.

## Building

Requires [`tectonic`](https://tectonic-typesetting.github.io/) (or `xelatex` + `bibtex`), a usable `faber` compiler binary (`FABER_BIN=/path/to/faber` or `faber` on `PATH`), and `pdftotext` (`poppler-utils`). The default build is a **verified build**:

```bash
./scripta/build
```

A verified build checks and runs the examples, exercises prose probes, compiles the manuscript, verifies embedded listings and runs public hygiene checks. Target-specific checks depend on the corresponding toolchain or hardware; CPU results do not establish GPU or plugin parity. The build requires the pinned compiler version.

Pass `--unverified` to compile typography without a `faber` binary (PDF listing extraction still runs if `pdftotext` is present). Built PDFs are gitignored (`05-four-purpose-built-irs.pdf`).

## Build Script Regression Tests

```bash
python3 -m unittest papers/05-four-purpose-built-irs/scripta/test_build.py
```

## Structure

- `main.tex` — Single-column technical report wrapper (`Libertinus` + `JuliaMono`).
- `sections/` — Modular sections (`01-intro.tex` through `08-conclusion.tex`).
- `examples/` — Live-verified `.fab` programs embedded verbatim in the paper.
- `references.bib` — Primary-source bibliography covering multi-IR compilers, AD IRs, GPU/kernel IRs, S-expression boundaries, and verification oracles.
- `reviews/` — Scrubbed archive of independent cold-read peer reviews.
- `scripta/` — Reproducible verification driver (`build`), PDF listing round-trip gate (`verify-pdf-listings.py`), live CLI/refusal/plugin probe suite (`verify-prose-probes.py`), and build regression tests (`test_build.py`).
