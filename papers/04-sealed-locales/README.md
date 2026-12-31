# Paper 04: One Canonical AST, Fourteen Sealed Locales: Multilingual Programming Without Semantic Drift

**Pinned Language Architecture & Front-End Report:** Faber 1.45.0 (release 30 December 2026; revision 31 December 2026).

[Read the PDF](https://faberlang.github.io/proof/papers/04-sealed-locales.pdf). The manuscript inventories the release's fourteen reader packs, describes the common representation and mixed-locale packages, and evaluates one converted program. Historical 1.33.0 collision and HIR results are distinguished from current evidence.

## Building

A verified build requires Faber 1.45.0, `tectonic` (or `xelatex` and `bibtex`), and `pdftotext`:

```sh
FABER_BIN=/path/to/faber ./scripta/build
```

The build checks and executes examples, runs prose probes, compiles the manuscript, verifies extracted listings and checks public hygiene. `./scripta/build --unverified` is a typography preview, not a verified build. Built PDFs are not committed. The `sections/`, `examples/`, and `scripta/` directories contain the manuscript, examples and verification tools; `reviews/` preserves historical reviews.
