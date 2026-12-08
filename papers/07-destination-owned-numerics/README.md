# Paper 07: Destination-Owned Numerics: Exact Intermediates, Store Policies, and Parameterized Floating Point

**Pinned Language & Numeric-Semantics Report (`faber 1.33.0`, `2026-12-07`)**

**Read online:** [07-destination-owned-numerics.pdf](https://faberlang.github.io/proof/papers/07-destination-owned-numerics.pdf) (built and published automatically via [GitHub Pages](https://faberlang.github.io/proof/)).

This directory contains the LaTeX manuscript, verified `.fab` example programs, bibliography, scrubbed adversarial reviews, and reproducible build/verification driver for **Paper 07** in the Faber Technical Papers series.

## Building

Requires [`tectonic`](https://tectonic-typesetting.github.io/) (or `xelatex` + `bibtex`), a usable `faber` compiler binary (`FABER_BIN=/path/to/faber` or `faber` on `PATH`), and `pdftotext` (`poppler-utils`). The default build is a **verified build**:

```bash
./scripta/build
```

A verified build:
1. Runs `faber check --deny-warnings` on every `examples/*.fab` file.
2. Executes every example (`--device cpu` and `--device cpu --deterministic` for the kernel listing `03_host_vs_kernel_floats.fab`; `--device metal` was additionally verified separately on Apple Silicon hardware) and asserts exact verbatim `stdout`.
3. Runs `scripta/verify-prose-probes.py` to live-verify compile-time refusal codes, runtime traps, behavioral witnesses, all six disclosed `faber 1.33.0` compiler defects, and the full 10-host × 22-feature plus 5-kernel × 15-feature capability matrices (including emitted-code checks for `OK*`/`OK†`/`OK‡` cells) against `faber 1.33.0`.
4. Compiles `main.tex` via `tectonic` (or `xelatex` + `bibtex`) and fails on any `Missing character`, undefined citation/reference, `Overfull \hbox`, or `Overfull \vbox`.
5. Extracts text from the compiled PDF with `pdftotext` and verifies every embedded `.fab` listing matches source codepoint-verbatim per trimmed line and re-passes `faber check --deny-warnings`.
6. Runs `../../scripta/check-public-hygiene`.

Pass `--unverified` to compile typography without a `faber` binary (PDF listing extraction still runs if `pdftotext` is present). Built PDFs are gitignored (`07-destination-owned-numerics.pdf`).

## Structure

- `main.tex` — Single-column technical report wrapper (`Libertinus` + `JuliaMono`).
- `sections/` — Modular sections (`01-intro.tex` through `09-conclusion.tex`).
- `examples/` — Live-verified `.fab` programs embedded verbatim in the paper.
- `references.bib` — Primary-source bibliography covering Ada/GNAT, Rust, Zig, Swift, Python, C23, IEEE 754, double-rounding proofs, OCP MX / FP8 / IEEE P3109 / Posits, complex division, decimal arithmetic, and GPU numeric models.
- `reviews/` — Scrubbed archive of independent cold-read technical and community peer reviews (`2026-12-07-review-01.md`, `2026-12-07-review-02.md`).
- `scripta/build` — Reproducible verification, execution-assertion, probe, glyph/hbox audit, PDF round-trip, and hygiene script.
- `scripta/verify-prose-probes.py` — Automated live verifier for prose diagnostics, runtime witnesses, disclosed defects, and full capability matrices.
- `scripta/test_build.py` — Unit tests for `scripta/build` verification modes, failure handling, and atomic publication.
