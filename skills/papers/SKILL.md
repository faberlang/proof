---
name: "papers"
description: "Author, build, verify, and critically review technical papers in proof/papers/ (Paper 00 living overview and numbered companion reports). Covers the public-repository boundary, verified LaTeX/PDF builds, embedded Faber listing checks, layout hygiene, and skeptical community peer-review standards."
---

# Faber Technical Papers (`proof/papers/`)

Use this skill whenever authoring, updating, building, or reviewing any document under `papers/` in the `proof` repository.

---

## 1. Public Repository & External Audience Boundary (Read First)

> **This repository (`faberlang/proof`) is public.** Every edit to a paper, build script, example, commit message, pull request, or **this skill itself** must be filtered through the lens of an external reader seeing Faber for the first time.

- **Zero private-infrastructure leaks:** Never include private sibling repository paths, internal hostnames, private issue/PR numbers, internal CI flag names, or machine-specific details. Always pass `./scripta/check-public-hygiene` before committing.
- **No insider compiler jargon:** Outside readers do not know internal struct names, Rust macro syntax, or workspace slang. Replace internal identifiers (`TensorHost`, `Arena.inf_free`, `LocalePack`, `ProvenIndex` as a heading, `clif-jit` before introduction, `If`/`For`/`Loop` enum variants, `rungs`, `exempla`, `trace parity`) with plain, self-contained technical terms.
- **Write for publication, not as a changelog:** Papers are conceptual overviews (Paper 00) or pinned empirical studies (Paper 01+), never release-notes dumps. When syncing a paper after compiler changes, integrate concepts cleanly and cut stale/microscopic detail rather than appending clauses into mega-paragraphs.
- **Honest boundaries build credibility:** State the open-core vs. prebuilt-binary split, unshipped features, and current runtime limits (e.g., host arena retention, emit-only targets, experimental surfaces) plainly and without contradiction.

---

## 2. Series Structure & Governance

- **`papers/00-introducing-faber/` (Paper 00):** Permanent **living conceptual overview** of Faber, revised in place (`Rev. 1`, `Rev. 2`, …). Avoids per-commit throughput tables so it stays durable.
- **`papers/01-*/`, `papers/02-*/`, … (Numbered Companion Reports):** **Pinned point-in-time** subsystem deep dives and empirical evaluations tied to a specific compiler version and date.
- **`papers/README.md`:** Canonical index of all papers, revisions, and PDF links. Keep it synchronized whenever a paper's revision, version tag, or title changes.
- **`papers/<paper-dir>/reviews/`:** Public archive of scrubbed critical/adversarial reviews (`YYYY-MM-DD-review-01.md`, `YYYY-MM-DD-review-02.md`, …) preserved for transparency and revision tracking.
- **Never commit built PDFs or font caches:** PDFs are built from LaTeX sources and published via GitHub Pages.

---

## 3. Building & Verifying a Paper

Each paper directory carries a reproducible `scripta/build` driver (requiring `tectonic` or `xelatex` + `bibtex`, `pdftotext`, and a usable `faber` binary via `FABER_BIN` or `PATH`):

```bash
cd papers/<paper-dir>
./scripta/build
```

A verified build enforces all of the following gates automatically:
1. **Live Faber verification:** Runs `faber check --deny-warnings` and executes every `examples/*.fab` program (using `--device cpu` with `--device interpreter` fallback for kernel examples in open-source builds).
2. **Cross-locale parity (Paper 00):** Asserts byte-identical CPU stdout between `02_heat_diffusion_en.fab` and `03_heat_diffusion_zh.fab`.
3. **LaTeX & glyph audit:** Compiles `main.tex` into an isolated temp directory and fails on any `Missing character: There is no` (Unicode/CJK glyph gap) or undefined citation/cross-reference in `main.log`.
4. **PDF listing round-trip gate:** Extracts text from the compiled PDF with `pdftotext` and verifies that every embedded `.fab` listing matches source verbatim and re-passes `faber check --deny-warnings`.
5. **Public hygiene gate:** Runs `scripta/check-public-hygiene` across the repository.

Also run build regression tests when touching build scripts:
```bash
python3 -m unittest papers/<paper-dir>/scripta/test_build.py
```

And check the compiled PDF directly for layout hygiene:
- Confirm **zero `Overfull \hbox`** warnings in build output.
- Inspect page count and page breaks (`pdfinfo` / `pdftotext`) for orphaned section headers at page bottoms, tables floating mid-sentence, broken monospace underscore wraps, or 2–4 line trailing orphan pages.

Pass `--unverified` only for quick typography drafts when no `faber` binary is installed; never merge a content or example change without a full verified build.

---

## 4. Critical Community Peer-Review Checklist

Before merging a significant paper revision, perform a skeptical cold read (ideally in a fresh session/agent with no prior context from the edit) across six axes:

1. **Cold-Read Notation & First-Use Definitions**
   - Define every non-standard shorthand or glyph on first appearance (e.g., `tf32[L, D] ≡ tensor<f32, [L, D]>` so GPU engineers do not read it as NVIDIA TensorFloat-32; `"§"(x)` format templates; zero-initialized `empty`; `[[row, col]]` 2D coordinate indexing).
   - Expand acronyms (`GQA`, `UE8M0`, `VJP`, `HSACO`) before or on first use, and avoid overloading a glyph visually in prose math (e.g., do not use `\sqsubset` when `⊏` is a Faber operator).

2. **Embedded `.fab` Example Rigor**
   - Verify **edge cases**, not just the happy path (e.g., test `k ≤ 0` on bounds-checked window helpers, test all-negative lists on peak/max reductions).
   - Keep examples idiomatic: avoid contrived casts to work around container homogeneity, showcase canonical idioms (`console.out ⇇`, `↤`, `when ... then ... else`), and confirm every output quoted in captions matches live execution verbatim.
   - Never use `T` for a `size` parameter in an example where readers expect `T` to mean a type parameter.

3. **Technical & Cross-Section Consistency**
   - Cross-check claims across sections (e.g., host vs. kernel numeric rules, `fn` helper inlining into `kernel`, host vs. device parallelism status, open-core vs. binary-only boundaries).
   - Check every count and list ("two choices" has 2 bullets, "four constructs" has 4 bullets; don't put float constants like `INFINITY`/`NAN` under an integer paragraph).
   - Never claim an invariant stronger than the language actually enforces (e.g., avoid "zero ambiguity" or "zero implicit overloading"; state the exact concrete guarantee).

4. **External Peer & Citation Accuracy**
   - Double-check claims about neighboring systems (C/CUDA integer promotion rules on `u8` vs. `u32`/`u64`, IEEE E4M3 vs. OCP E4M3FN, Enzyme differentiating mutating LLVM IR, Slang's modularity focus, abstract interpretation complexity — never call it $O(1)$).
   - Protect acronyms in BibTeX titles with braces (`{GPU}`, `{Rust}`, `{F}aber`) and use `@article`/`journal` for journal venues (`TOG`, `PACMPL`) rather than `@inproceedings`/`booktitle`.

5. **Preempt Obvious Skeptic Objections**
   - Explicitly state current runtime limits (host non-tensor arena retention vs. daemon workloads, synchronous vs. concurrent route handlers, emit-only targets, experimental AD surfaces, `faber convert` translating vocabulary rather than user identifiers).
   - Separate empirical claims from design bets, and never cite unmeasured performance numbers ("runs in milliseconds") without pinned data.

6. **Prose Economy & Scannability**
   - Keep paragraphs focused (avoid 250+ word multi-topic walls of prose).
   - Keep maturity/status tables structured by subsystem with crisp 1–2 line cells rather than semicolon-delimited release-note dumps.
   - Eliminate duplicated paragraphs across sections (e.g., state the open-core manifest once).

---

## 5. Archiving Scrubbed Reviews (`reviews/`)

When independent critical or adversarial reviews are conducted on a paper, archive them under `papers/<paper-dir>/reviews/YYYY-MM-DD-review-NN.md` for public transparency and change tracking:

- **Scrub before committing:** Strip local filesystem paths (`/Users/...`, `file://...`), agent/tool execution logs, private commit SHAs, internal hostnames, and private repository internals. Normalize all file references to repo-relative paths (`papers/...`).
- **Keep findings honest and intact:** Preserve blocking criticisms, counter-evidence, and edge-case bugs faithfully—do not sanitize away hard technical critiques—and note in the header which commit/revision was reviewed and which PRs addressed the findings.
- **Verify hygiene:** Run `./scripta/check-public-hygiene` before pushing.
