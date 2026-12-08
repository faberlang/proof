# Paper 11 — The Binary Is the Documentation: Self-Guided LLM Language Discovery and Ramp-Up

**Pinned empirical report (`faber 1.33.0`, `2026-12-08`)**

This directory contains the LaTeX manuscript, verified `.fab` listings, reproducible build and receipt-verification scripts, containerized zero-internet evaluation harness (`harness/`), and permanent immutable trial receipts (`runs/2026-12-08-v1.33.0/`) for **Paper 11** of the Faber Technical Papers series.

## Pinned Snapshot

- **Faber release:** `faber-v1.33.0` (`sourceCommit`: `c04070f45723feafa4d14899e768a13057d91272`, Linux `x86_64`)
- **Tarball SHA-256:** `0cf85f787f305f29cae47db99f79059da0690cbf27f0dd7f95775f16b66fcb7f`
- **Binary SHA-256:** `f92663900a79bc00452a36d4e73a9ca196f7c4e500d410c5324787e4e3d0d111`
- **Uniform agent scaffold:** `opencode 1.18.21` (`--pure`, web/MCP/external-directory disabled)
- **Permanent receipts:** `runs/2026-12-08-v1.33.0/` (325 unique airgapped Firecracker trials: 250 Study 1 + 75 Study 2 hardened ablations; 100-cell matched 4-arm factorial table; verified via `SHA256SUMS.txt`)
- **Companion Hugging Face dataset:** `faberlang/paper-11-llm-binary-discovery` (`v1.0.0`)

## Building & Verifying

Requires `tectonic` (or `xelatex` + `bibtex`), `pdftotext`, `python3`, and a `faber 1.33.0` binary on `PATH` (or via `FABER_BIN`):

```bash
cd papers/11-binary-is-the-documentation
./scripta/build
```

A verified build checks, formats, and executes all `examples/*.fab` programs (including byte-identical Latin-to-English `faber convert` parity), reconciles `runs/2026-12-08-v1.33.0/` receipts and SHA-256 hashes, compiles `main.tex`, audits `main.log` for zero missing glyphs or layout overflows, verifies PDF text round-trip extraction of every listing, and runs `scripta/check-public-hygiene`.

Pass `--unverified` only for quick layout drafts when no `faber 1.33.0` binary is available. Run build regression tests with:

```bash
python3 -m unittest papers/11-binary-is-the-documentation/scripta/test_build.py
```
