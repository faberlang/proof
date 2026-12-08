# Paper 03: One Sign, One Job: Lexical Semiotics, Mathematical Glyphs, and Positional Keywords in Faber

**Pinned Language Design & Front-End Report (`faber 1.33.0`, `2026-12-07`)**

**Read online:** [03-lexical-semiotics.pdf](https://faberlang.github.io/proof/papers/03-lexical-semiotics.pdf) (built and published automatically via [GitHub Pages](https://faberlang.github.io/proof/)).

This directory contains the LaTeX manuscript, verified `.fab` example programs, bibliography, and reproducible build/verification driver for **Paper 03** in the Faber Technical Papers series.

## Building

Requires [`tectonic`](https://tectonic-typesetting.github.io/) (or `xelatex` + `bibtex`), a usable `faber` compiler binary (`FABER_BIN=/path/to/faber` or `faber` on `PATH`), and `pdftotext` (`poppler-utils`). The default build is a **verified build**:

```bash
./scripta/build
```

A verified build:
1. Runs `faber check --deny-warnings` on every `examples/*.fab` file.
2. Executes every example and asserts exact verbatim `stdout` (including empty-stdin and piped-stdin runs on Example 04).
3. Runs `faber test` and `faber corpus -t clif-jit` on `examples/04_multisection_self_contained.fab`.
4. Runs `scripta/verify-prose-probes.py` to live-verify every Table 4 diagnostic trigger and core Section 5.1 probes (`schema` columns, unbraced `@` annotations, guarded `throw`/`panic`, bare `return`, expression `await`, and cross-line postfix `(`, `[`, `.` capture) against `faber`.
5. Compiles `main.tex` via `tectonic` (or `xelatex` + `bibtex`) and fails on any `Missing character`, undefined citation/reference, or `Overfull \hbox`.
6. Extracts text from the compiled PDF with `pdftotext` and verifies every embedded `.fab` listing matches source codepoint-verbatim per trimmed line and re-passes `faber check --deny-warnings`.
7. Runs `../../scripta/check-public-hygiene`.

Pass `--unverified` to compile typography without a `faber` binary (PDF listing extraction still runs if `pdftotext` is present). Built PDFs are gitignored (`03-lexical-semiotics.pdf`).

## Structure

- `main.tex` — Single-column technical report wrapper (`Libertinus` + `JuliaMono`).
- `sections/` — Modular sections (`01-intro.tex` through `08-conclusion.tex`).
- `examples/` — Live-verified `.fab` programs embedded verbatim in the paper.
- `references.bib` — Primary-source bibliography covering glyphic, keyword-disambiguation, call-site visibility, semicolon-free, and multi-section file lineages.
- `scripta/build` — Reproducible verification, execution-assertion, glyph/hbox audit, PDF round-trip, and hygiene script.
