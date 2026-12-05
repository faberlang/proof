# Paper 00: Introducing Faber

Living technical overview of the **Faber** programming language: its post-keyboard design premise (*an LLM writes the code, a human reads it*), surface regularity, sealed multi-locale surfaces, value and memory lifecycle, destination-owned numerics, predictable local static facts, and four-IR ecosystem architecture.

**Read online:** [00-introducing-faber.pdf](https://faberlang.github.io/proof/papers/00-introducing-faber.pdf) (built and published automatically via GitHub Pages).

## Building

The default verified build requires [`tectonic`](https://tectonic-typesetting.github.io/) (or `xelatex` and `bibtex`), `pdftotext`, and a usable `faber` compiler (optionally specified with `FABER_BIN=/path/to/faber`). It checks and runs the examples, compares the English and Chinese CPU output, and checks the PDF-extracted listings with Faber:

```bash
./scripta/build
```

Pass `--unverified` (or the legacy alias `--skip-faber`) to build without compiler verification. PDF listings are compared when `pdftotext` is available. Ordinary GitHub Pages builds use `--skip-faber` unless compiler verification is explicitly enabled; they do not provide compiler verification.

## Structure

- `main.tex` — Single-column technical report wrapper (`JuliaMono` + `NotoSansMonoCJKsc` via `xeCJK`).
- `sections/` — Modular paper sections (`01-premise.tex` through `08-status.tex`).
- `examples/` — Live-verified `.fab` programs embedded verbatim in the manuscript (including the Page-2 living vignettes).
- `references.bib` — Bibliography covering glyphic, systems, GPU, and differentiable programming lineages.
- `scripta/build` — Reproducible verification, parity-check, glyph-audit, and PDF build script.
