# Paper 00: Introducing Faber

Living technical overview of the **Faber** programming language: its post-keyboard design premise (*an LLM writes the code, a human reads it*), surface regularity, sealed multi-locale surfaces, value and memory lifecycle, destination-owned numerics, predictable local static facts, and four-IR ecosystem architecture.

**Read online:** [00-introducing-faber.pdf](https://faberlang.github.io/proof/papers/00-introducing-faber.pdf) (built and published automatically via GitHub Pages).

## Building

Requires [`tectonic`](https://tectonic-typesetting.github.io/) (or `xelatex` / `lualatex`), a `faber` compiler binary (`FABER_BIN=/path/to/faber`), and `pdftotext` from poppler-utils. The default build is **verified**: it live-verifies every `.fab` listing, asserts exact output parity between the English and Simplified Chinese heat-diffusion programs, and verifies the PDF-extracted listings against `faber`. It fails when the compiler or `pdftotext` is unavailable.

```bash
./scripta/build
```

Pass `--unverified` (or the legacy `--skip-faber` alias) for an explicitly unverified LaTeX-only build: it skips `faber` verification and does not require `faber` or `pdftotext`. Pass `--check-deps` to report whether the selected mode's dependencies are available and exit without building.

## Structure

- `main.tex` — Single-column technical report wrapper (`JuliaMono` + `NotoSansMonoCJKsc` via `xeCJK`).
- `sections/` — Modular paper sections (`01-premise.tex` through `08-status.tex`).
- `examples/` — Live-verified `.fab` programs embedded verbatim in the manuscript (including the Page-2 living vignettes).
- `references.bib` — Bibliography covering glyphic, systems, GPU, and differentiable programming lineages.
- `scripta/build` — Reproducible verification, parity-check, glyph-audit, and PDF build script.
