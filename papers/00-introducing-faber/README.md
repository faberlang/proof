# Paper 00: Introducing Faber

Rev. 3 (Faber 1.45.0), a living technical overview of the **Faber** programming language: its post-keyboard design premise (*an LLM writes the code, a human reads it*), surface regularity, sealed multi-locale surfaces, value and memory lifecycle, destination-owned numerics, predictable local static facts, and purpose-built compiler representations.

**Read online:** [00-introducing-faber.pdf](https://faberlang.github.io/proof/papers/00-introducing-faber.pdf) (built and published automatically via GitHub Pages).

## Building

Requires [`tectonic`](https://tectonic-typesetting.github.io/) (or `xelatex` / `lualatex`), a usable `faber` compiler binary (`FABER_BIN=/path/to/faber` or `faber` on `PATH`), and `pdftotext` (poppler-utils). The default build is a **verified build**: it live-verifies every `.fab` listing, asserts exact CPU output parity between the English and Simplified Chinese heat-diffusion programs, and checks the extracted PDF listings against `faber check`.

```bash
./scripta/build
```

Pass `--unverified` (or the legacy `--skip-faber` alias) to build without compiler verification. That mode also tolerates a missing `pdftotext`, in which case PDF listing extraction is skipped, and prints `Mode: UNVERIFIED`; it does not produce a compiler-verified artifact.

## Structure

- `main.tex` — Single-column technical report wrapper (`JuliaMono` + `NotoSansMonoCJKsc` via `xeCJK`).
- `sections/` — Modular paper sections (`01-premise.tex` through `08-status.tex`).
- `examples/` — Live-verified `.fab` programs embedded verbatim in the manuscript (including the Page-2 living vignettes).
- `references.bib` — Bibliography covering glyphic, systems, GPU, and differentiable programming lineages.
- `scripta/build` — Reproducible verification, parity-check, glyph-audit, and PDF build script.
