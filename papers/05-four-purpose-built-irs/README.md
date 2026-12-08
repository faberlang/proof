# Paper 05: Four Purpose-Built IRs: Composing HIR, AIR, MIR, and KIR with Canonical S-Expression Boundaries

**Pinned Compiler Architecture Report (`faber 1.33.0`, `2026-12-07`)**

**Read online:** [05-four-purpose-built-irs.pdf](https://faberlang.github.io/proof/papers/05-four-purpose-built-irs.pdf) (built and published automatically via [GitHub Pages](https://faberlang.github.io/proof/)).

This directory contains the LaTeX manuscript, verified `.fab` example programs, bibliography, and reproducible build/verification driver for **Paper 05** in the Faber Technical Papers series.

## Building

Requires [`tectonic`](https://tectonic-typesetting.github.io/) (or `xelatex` + `bibtex`), a usable `faber` compiler binary (`FABER_BIN=/path/to/faber` or `faber` on `PATH`), and `pdftotext` (`poppler-utils`). The default build is a **verified build**:

```bash
./scripta/build
```

A verified build:
1. Checks that `examples/*.fab` matches the verified 4-file manifest and runs `faber check --deny-warnings` on each file (using `-t clif` on `02_air_autodiff.fab`, while separately asserting its fail-closed `E1667` refusal under default HIR-direct checking).
2. Executes every example and asserts exact verbatim `stdout`, including guarded cross-target parity across `--target go` (when `go` is on `PATH`), `--target ts` (when `tsc` and `node` are on `PATH`), default vs. `--deterministic --partitions 2` CPU kernel parity, and `--device metal` parity on Apple Silicon.
3. Runs `scripta/verify-prose-probes.py` (62 live probes: 23 positive and 39 fail-closed refusals) to verify schema versions, Figure 2–4 output anchors, parsed KIR Table 5 target JSON descriptors, in-file HIR `--cache`/`--verify-hir` tampering checks, every Table 6 refusal row, and stdin-verifying out-of-process `faber-emit-*` mock plugin handshakes against `faber 1.33.0`.
4. Compiles `main.tex` via `tectonic` (or `xelatex` + `bibtex`) and fails closed on missing `main.log`, any `Missing character`, undefined citation/reference, or `Overfull \hbox`.
5. Extracts text from the compiled PDF with `pdftotext` and verifies every embedded `.fab` listing matches source codepoint-verbatim per trimmed line and re-passes `faber check --deny-warnings`.
6. Runs `../../scripta/check-public-hygiene`.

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
