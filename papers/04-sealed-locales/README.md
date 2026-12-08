# Paper 04: One Canonical AST, Thirteen Sealed Locales: Multilingual Programming Without Semantic Drift

**Pinned Language Architecture & Front-End Report (`faber 1.33.0`, `2026-12-07`)**

**Read online:** [04-sealed-locales.pdf](https://faberlang.github.io/proof/papers/04-sealed-locales.pdf) (built and published automatically via [GitHub Pages](https://faberlang.github.io/proof/)).

This directory contains the LaTeX manuscript, verified multi-locale `.fab` example programs and polyglot package, primary-source bibliography, and reproducible build/verification driver for **Paper 04** in the Faber Technical Papers series.

## Building

Requires [`tectonic`](https://tectonic-typesetting.github.io/) (or `xelatex` + `bibtex`), a usable `faber 1.33.0` compiler binary (`FABER_BIN=/path/to/faber` or `faber` on `PATH`), and `pdftotext` (`poppler-utils`). The default build is a **verified build**:

```bash
./scripta/build
```

A verified build:
1. Runs `faber check --deny-warnings` on every `examples/*.fab` file and on the three-locale package `examples/polyglot_pkg/`.
2. Executes every standalone example and `examples/polyglot_pkg/`, asserting byte-exact verbatim `stdout` and `faber test` results (`1 passed` on `04_preserve_and_collide.fab`).
3. Verifies that `examples/02_word_audit_la.fab` and `examples/03_word_audit_zh.fab` match the exact, unedited output of `faber convert examples/01_word_audit.fab --to la|zh-Hans --stdout`.
4. Runs `scripta/verify-prose-probes.py` to live-verify the 13-locale round-trip conversion census (idempotency, byte-exact stdout, canonical `en` round-trip), 13-locale runtime display tokens, 13-locale `--diagnostics-locale` decoupling, sealing refusal codes (`E0355`, `E0411`, `E0438`, `E0450`, `E0470`, `E1834`), polyglot `--locale en` override refusal, Tier 1/2/3 identifier collision taxonomy (`W0038`, `E0049`), and the documented five-pack `norma:sink` defect (`W0027`/`E1180`).
5. Compiles `main.tex` via `tectonic` (or `xelatex` + `bibtex`) with cached reproducible fonts (`JuliaMono` + `Noto` multi-script fonts) and fails on any `Missing character`, undefined citation/reference, or `Overfull \hbox`.
6. Extracts text from the compiled PDF with `pdftotext` and verifies every embedded `.fab` listing matches source codepoint-verbatim per trimmed line and re-passes `faber check --deny-warnings`.
7. Runs `../../scripta/check-public-hygiene`.

Pass `--unverified` to compile typography without a `faber` binary (PDF listing extraction still runs if `pdftotext` is present). Built PDFs are gitignored (`04-sealed-locales.pdf`).

Run build regression tests and the full 281-word Latin collision sweep with:

```bash
python3 -m unittest papers/04-sealed-locales/scripta/test_build.py
python3 papers/04-sealed-locales/scripta/run-collision-sweep.py --faber faber
```

## Structure

- `main.tex` — Single-column technical report wrapper (`Libertinus`, `JuliaMono`, and reproducible `Noto` fonts covering all seven writing scripts).
- `sections/` — Modular sections (`01-intro.tex` through `08-limitations-and-conclusion.tex`).
- `examples/` — Live-verified `.fab` programs and the three-locale `polyglot_pkg/` package embedded verbatim in the paper.
- `references.bib` — Primary-source bibliography covering multilingual languages, AppleScript/Excel precedents, Hedy/Scratch/Blockly, projectional editors, Unison, and Unicode/BCP 47 standards.
- `scripta/` — Reproducible `build` driver, PDF listing round-trip verifier, live prose-probe verifier, 281-word collision sweep driver (`run-collision-sweep.py`), and `test_build.py` regression suite.
- `reviews/` — Public archive of scrubbed independent cold-read reviews.
