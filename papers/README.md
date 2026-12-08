# Faber Technical Papers

This directory hosts the numbered technical paper series for the **Faber** programming language, its **Radix** compiler, the **Gradus** ML library, and the **Proof** verification and workload suite.

## Series Governance

- **Paper 00 (*Introducing Faber*)** is the permanent **living overview** of the language. It is revised in place (`Rev 1`, `Rev 2`, …) as core language pillars or edition milestones evolve, keeping the entry point durable without coupling it to per-commit benchmark churn.
- **Numbered topic papers (`01`, `02`, `03`, …)** are **pinned point-in-time technical reports** assigned sequentially as subsystems mature (tensors & kernels, surface semiotics, locales, IR pipeline, cross-target compilation, destination-owned numerics, compile-time AD & Gradus, empirical authoring studies, etc.). Minor errata or clarifications revise the same number in place; generational redesigns receive a new number with a superseding banner on the earlier report.
- **Sub-numbered companion reports (`NN-01`, `NN-02`, …)** branch off an umbrella report when deep per-subsystem coverage serves distinct audiences (such as per-target backend studies branching off Paper `06`).
- **Reserved slots** are tracked in the roadmap tables below; paper directories are created only once a paper builds a verified PDF.
- **Exhaustive syntax & grammar authority** lives outside this paper series in the Faber language skill (`SKILL.md`) and generated `EBNF.md`.

## Published Index

PDFs are built automatically from LaTeX sources and published inline via [GitHub Pages](https://faberlang.github.io/proof/) (never committed to Git).

| # | Title | Kind | Status | PDF |
| :---: | --- | --- | --- | --- |
| `00` | [Introducing Faber](00-introducing-faber/README.md) | Living overview | Rev 2 (`1.33.0`) | [00-introducing-faber.pdf](https://faberlang.github.io/proof/papers/00-introducing-faber.pdf) |
| `01` | [Single-Source GPU Computing from Laptop to 8× B300](01-single-source-gpu-scaling/README.md) | Pinned empirical report | Rev 2 (`faber 1.33.0`, `2026-12-07`) | [01-single-source-gpu-scaling.pdf](https://faberlang.github.io/proof/papers/01-single-source-gpu-scaling.pdf) |
| `03` | [One Sign, One Job: Lexical Semiotics, Mathematical Glyphs, and Positional Keywords in Faber](03-lexical-semiotics/README.md) | Pinned language & front-end report | `faber 1.33.0` (`2026-12-07`) | [03-lexical-semiotics.pdf](https://faberlang.github.io/proof/papers/03-lexical-semiotics.pdf) |

## Reserved Roadmap (`02`, `04`–`12`)

Working titles and reserved numbers for upcoming companion reports (directories are added when each paper enters verified LaTeX builds):

| # | Working Title | Reserved Scope |
| :---: | --- | --- |
| `02` | *Multi-Node GPU Cluster Scaling (16–256 GPUs)* | Single-source scaling beyond a single 8-GPU node across 16, 32, 64, 128, and 256 GPUs. |
| `04` | *One Canonical AST, Thirteen Sealed Locales: Multilingual Programming Without Semantic Drift* | Canonical Latin-keyed semantic identity registry, thirteen sealed locale packs, lossless HIR-backed `faber convert`, decoupled code vs. diagnostic locales, and single-source localized `EBNF` generation. |
| `05` | *Four Purpose-Built IRs: Composing HIR, AIR, MIR, and KIR with Canonical S-Expression Boundaries* | Layer responsibilities and invariants across `HIR`, `AIR` (above `MIR`), `MIR`, and `KIR` (below `MIR`), canonical `faber emit` S-expression exports, external `faber-emit-*` plugins, fail-closed named refusals, and oracle isolation. |
| `06` | *One Source, Many Targets: Cross-Target Performance, Codegen Complexity, and Semantic Fidelity* | Umbrella methodology and cross-target study across `bench/`: runtime speed, cold startup, generated-code complexity, semantic wrapper cost, and capability refusal matrices (branches into `06-XX` below). |
| `07` | *Destination-Owned Numerics: Exact Intermediates, Store Policies, and Parameterized Floating Point* | Arbitrary-width host integer intermediates vs. the 64-bit kernel envelope, single-application store policies (`trapping`/`saturating`/`wrapping`) with interval refinements, host-vs.-kernel float semantics, `float[S, E, M]` & OCP `UE8M0`, `decimal[W, S]`, `bits[W]`, and `complex<T>`. |
| `08` | *Local Static Facts Without an SMT Solver: Unified Narrowing, Proven Indexing, and Policy Generics* | Deterministic intraprocedural range/null narrowing with versioned container lengths (`LiveLen`), three-way indexing & contracts, `<via P>` compile-time policy generics, stratified generics, and unified clause-based `for`/`∑`/`scan`/`sort`. |
| `09` | *Values, Arenas, and Conversations: Memory Without Lifetimes and Effects Without Shared State* | Three-tier value acquisition, explicit root arenas and frame-scoped tensor recycling, postfix callable discipline (`pure`/`static`/`readonly`/`capture`), statement-boundary `async`, and typed `call`/`@ answer` route conversations. |
| `10` | *Compile-Time Reverse-Mode Autodiff (`AIR`) and Pure-Faber Quantized ML (`Gradus`)* | Tape-free VJP companion synthesis in `AIR`, validated StableHLO export, and the compiler-vs.-library boundary across pure-Faber low-bit quantization formats in Gradus. |
| `11` | *The Binary Is the Documentation: Self-Guided LLM Language Discovery and Ramp-Up* | Empirical multi-model study giving LLMs only the standalone `faber` binary (embedded skills, reference corpus, `explain`, `doc`, structured diagnostics, and compiler loop) with zero external documentation, measuring convergence and ablations across model tiers. |
| `12` | *Programming After the Keyboard: Comparative LLM Authoring and Human Diff-Review Evaluation* | Controlled cross-language evaluation of Faber against Rust, Python, and Mojo on pass@1, token budgets, sealed-locale accuracy, and human diff-review comprehension. |

### Paper `06` Sub-Series: Per-Target Deep Dives (`06-XX`)

Each sub-numbered report isolates one compilation target—its lowering strategy, semantic fidelity and named refusals, emitted code complexity, runtime performance on `bench/`, and interoperability:

| # | Target | Reserved Scope |
| :---: | --- | --- |
| `06-01` | **Native Cranelift (`clif` / `clif-jit` & `fsh`)** | MIR-to-native lowering, instant JIT scripting vs. AOT binaries, root arena runtime, startup vs. throughput. |
| `06-02` | **C (`c`)** | HIR-to-C11 lowering, avoiding C undefined behavior while preserving exact checked numerics and store policies. |
| `06-03` | **Rust (`rust`)** | HIR-to-Rust lowering, mapping three-tier acquisition and aliasing containers onto Rust's borrow checker without lifetime annotations. |
| `06-04` | **Go (`go`)** | HIR-to-Go lowering, runtime/GC and slice/map trade-offs behind Go's cross-target timings, refusal boundaries. |
| `06-05` | **TypeScript (`ts`)** | HIR-to-TypeScript lowering, `number`/`BigInt` exact-numeric emulation, V8 behavior, application vs. library emission. |
| `06-06` | **Python (`python`)** | HIR-to-Python lowering, wrapper overhead of exact checked semantics vs. idiomatic CPython calibration, parameter naming conventions. |
| `06-07` | **Swift (`swift`)** | HIR-to-Swift lowering, external vs. internal parameter labels, ARC/value-type interaction, application vs. library emission. |
| `06-08` | **WebAssembly (`wasm`)** | Direct MIR-to-`.wasm` binary emission, linear-memory slices and opaque host handles, opt-in browser pairing with TypeScript. |
| `06-09+` | **External Plugin Targets (`faber-emit-*`)** | Open slots for external S-expression backend plugins (e.g., WGSL, Haskell, Racket, or legacy/domain targets). |
