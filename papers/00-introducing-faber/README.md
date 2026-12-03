# Paper 00: Introducing Faber

Living technical overview of the **Faber** programming language: its post-keyboard design premise (*an LLM writes the code, a human reads it*), surface regularity, sealed multi-locale surfaces, value and memory lifecycle, destination-owned numerics, predictable local static facts, and four-IR ecosystem architecture.

**Read online:** [00-introducing-faber.pdf](https://faberlang.github.io/proof/papers/00-introducing-faber.pdf) (built and published automatically via GitHub Pages).

## Building

Requires [`tectonic`](https://tectonic-typesetting.github.io/) (or `xelatex` / `lualatex`) and optionally a `faber` compiler binary (`FABER_BIN=/path/to/faber`) to live-verify every `.fab` listing and assert exact output parity between the English and Simplified Chinese heat-diffusion programs:

```bash
./scripta/build
```

Pass `--skip-faber` to compile LaTeX without re-running `faber check` / `faber run`.

## Structure

- `main.tex` — Single-column technical report wrapper (`JuliaMono` + `NotoSansMonoCJKsc` via `xeCJK`).
- `sections/` — Modular paper sections (`01-premise.tex` through `08-status.tex`).
- `examples/` — Live-verified `.fab` programs embedded verbatim in the manuscript (including the Page-2 living vignettes).
- `references.bib` — Bibliography covering glyphic, systems, GPU, and differentiable programming lineages.
- `scripta/build` — Reproducible verification, parity-check, glyph-audit, and PDF build script.
