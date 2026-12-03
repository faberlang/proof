# Faber Technical Whitepaper (`paper/`)

Living, academic-oriented LaTeX technical report describing the **Faber** programming language, the **Radix** four-IR compiler and runtime, the **Gradus** autograd and ML library, and the **Proof** real-world workload and benchmark suite.

## Directory Structure

```text
paper/
├── main.tex              # Single-column ACM acmsmall preprint root (XeLaTeX / LuaLaTeX)
├── references.bib        # Peer-reviewed PL, compiler, AD, and GPU bibliography
├── CLAIMS.md             # Maps every prose and table claim to its repo source of truth
├── faber-whitepaper.pdf  # Generated locally (gitignored; published via GitHub Pages)
├── sections/             # Hand-authored prose (updated on language rulings / architecture shifts)
│   ├── 01-introduction.tex
│   ├── 02-philosophy.tex
│   ├── 03-formal-core.tex
│   ├── 04-architecture.tex
│   ├── 05-differentiable-ml.tex
│   ├── 06-evaluation.tex
│   ├── 07-related-work.tex
│   └── 08-limitations.tex
├── examples/             # Standalone .fab programs included verbatim and checked by `faber`
├── data/                 # Auto-generated macros, EBNF excerpts, and benchmark tables
└── scripta/
    ├── refresh-data      # Deterministic Python 3.11+ generator for data/*.tex
    └── build             # Verifies examples/*.fab, compiles PDF via Tectonic/XeLaTeX, runs hygiene
```

The paper carries no Faber version numbers: nightly builds bump the version every day, so any number in the text would be stale within a day. Snapshots are identified by the radix, gradus and proof commit SHAs plus the build date, and each benchmark run by its date and commit. Historical generated tables should not be read as release-sweep results.

## Building & Refreshing

Requirements:
- **LaTeX engine:** `tectonic` (recommended; installed via `brew install tectonic`), `xelatex`, or `lualatex`. Never use `pdflatex` — Faber's Unicode glyphs render natively via `JuliaMono` (cached automatically into `.cache/fonts/` on first build).
- **Optional live refresh:** sibling checkouts of `radix` and `gradus` (or `RADIX_ROOT` / `GRADUS_ROOT` environment variables) plus a built `faber` binary (`FABER_BIN`).

```bash
# Build PDF and verify examples/*.fab + public hygiene
./paper/scripta/build

# Refresh data/*.tex from live sibling checkouts first, then build PDF
./paper/scripta/build --refresh

# Build PDF offline without running faber check/run on examples/*.fab
./paper/scripta/build --skip-faber
```
