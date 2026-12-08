# Faber Technical Papers

This directory hosts the numbered technical paper series for the **Faber** programming language, its **Radix** compiler, the **Gradus** ML library, and the **Proof** verification and workload suite.

## Series Governance

- **Paper 00 (*Introducing Faber*)** is the permanent **living overview** of the language. It is revised in place (`Rev 1`, `Rev 2`, …) as core language pillars or edition milestones evolve, keeping the entry point durable without coupling it to per-commit benchmark churn.
- **Numbered topic papers (`01`, `02`, `03`, …)** are **pinned point-in-time technical reports** assigned sequentially as subsystems mature (tensors & kernels, surface semiotics, locales, IR pipeline, cross-target compilation, destination-owned numerics, compile-time AD & Gradus, empirical authoring studies, etc.). Minor errata or clarifications revise the same number in place; generational redesigns receive a new number with a superseding banner on the earlier report.
- **Sub-numbered companion reports (`NN-01`, `NN-02`, …)** branch off an umbrella report when deep per-subsystem coverage serves distinct audiences (such as per-target backend studies branching off Paper `06`, or historical archaeology studies branching off Papers `13`–`15`).
- **Reserved slots** are tracked in the roadmap tables below; paper directories are created only once a paper builds a verified PDF.
- **Exhaustive syntax & grammar authority** lives outside this paper series in the Faber language skill (`SKILL.md`) and generated `EBNF.md`.

## Published Index

PDFs are built automatically from LaTeX sources and published inline via [GitHub Pages](https://faberlang.github.io/proof/) (never committed to Git).

| # | Title | Kind | Status | PDF |
| :---: | --- | --- | --- | --- |
| `00` | [Introducing Faber](00-introducing-faber/README.md) | Living overview | Rev 2 (`1.33.0`) | [00-introducing-faber.pdf](https://faberlang.github.io/proof/papers/00-introducing-faber.pdf) |
| `01` | [Single-Source GPU Computing from Laptop to 8× B300](01-single-source-gpu-scaling/README.md) | Pinned empirical report | Rev 2 (`faber 1.33.0`, `2026-12-07`) | [01-single-source-gpu-scaling.pdf](https://faberlang.github.io/proof/papers/01-single-source-gpu-scaling.pdf) |
| `03` | [One Sign, One Job: Lexical Semiotics, Mathematical Glyphs, and Positional Keywords in Faber](03-lexical-semiotics/README.md) | Pinned language & front-end report | `faber 1.33.0` (`2026-12-07`) | [03-lexical-semiotics.pdf](https://faberlang.github.io/proof/papers/03-lexical-semiotics.pdf) |
| `04` | [One Canonical AST, Thirteen Sealed Locales: Multilingual Programming Without Semantic Drift](04-sealed-locales/README.md) | Pinned language & front-end report | `faber 1.33.0` (`2026-12-07`) | [04-sealed-locales.pdf](https://faberlang.github.io/proof/papers/04-sealed-locales.pdf) |
| `05` | [Four Purpose-Built IRs: Composing HIR, AIR, MIR, and KIR with Canonical S-Expression Boundaries](05-four-purpose-built-irs/README.md) | Pinned compiler architecture report | `faber 1.33.0` (`2026-12-07`) | [05-four-purpose-built-irs.pdf](https://faberlang.github.io/proof/papers/05-four-purpose-built-irs.pdf) |
| `07` | [Destination-Owned Numerics: Exact Intermediates, Store Policies, and Parameterized Floating Point](07-destination-owned-numerics/README.md) | Pinned language & numeric-semantics report | `faber 1.33.0` (`2026-12-07`) | [07-destination-owned-numerics.pdf](https://faberlang.github.io/proof/papers/07-destination-owned-numerics.pdf) |
| `08` | [Local Static Facts Without an SMT Solver: Unified Narrowing, Proven Indexing, and Policy Generics](08-local-static-facts/README.md) | Pinned language & static-analysis report | `faber 1.33.0` (`2026-12-07`) | [08-local-static-facts.pdf](https://faberlang.github.io/proof/papers/08-local-static-facts.pdf) |
| `09` | [Values, Arenas, and Conversations: Memory Without Lifetimes and Effects Without Shared State](09-values-arenas-conversations/README.md) | Pinned language & runtime-semantics report | `faber 1.33.0` (`2026-12-07`) | [09-values-arenas-conversations.pdf](https://faberlang.github.io/proof/papers/09-values-arenas-conversations.pdf) |
| `10` | [Compile-Time Reverse-Mode Autodiff (AIR) and Pure-Faber Quantized ML (Gradus)](10-autodiff-and-gradus/README.md) | Pinned compiler & ML-library report | `faber 1.33.0` (`2026-12-07`) | [10-autodiff-and-gradus.pdf](https://faberlang.github.io/proof/papers/10-autodiff-and-gradus.pdf) |
| `11` | [The Binary Is the Documentation: Self-Guided LLM Language Discovery and Ramp-Up](11-binary-is-the-documentation/README.md) | Pinned empirical report | `faber 1.33.0` (`2026-12-08`) | [11-binary-is-the-documentation.pdf](https://faberlang.github.io/proof/papers/11-binary-is-the-documentation.pdf) |

## Reserved Roadmap (`02`, `06`, `12`–`15`)

Working titles and reserved numbers for upcoming companion reports (directories are added when each paper enters verified LaTeX builds):

| # | Working Title | Reserved Scope |
| :---: | --- | --- |
| `02` | *Multi-Node GPU Cluster Scaling (16–256 GPUs)* | Single-source scaling beyond a single 8-GPU node across 16, 32, 64, 128, and 256 GPUs ([pre-work smoke verification](02-multi-node-gpu-cluster-scaling/pre-work/README.md)). |
| `06` | *One Source, Many Targets: Cross-Target Performance, Codegen Complexity, and Semantic Fidelity* | Umbrella methodology and cross-target study across `bench/`: runtime speed, cold startup, generated-code complexity, semantic wrapper cost, and capability refusal matrices (branches into `06-XX` below). |
| `12` | *Programming After the Keyboard: Comparative LLM Authoring and Human Diff-Review Evaluation* | Controlled cross-language evaluation of Faber against Rust, Python, and Mojo on pass@1, token budgets, sealed-locale accuracy, and human diff-review comprehension. |
| `13` | *One Year, 44,000+ Commits: Architectural Pivots in the Evolution of Faber* | Historical archaeology of the language and Radix compiler from inception (`2025-12`) through `v1.33+`: commit-graph topology, reversed bets vs. durable invariants, and the pivots across compiler foundations, surface syntax, IRs, targets, semantics, and GPU computing (branches into `13-XX` below). |
| `14` | *Building a Compiler with Autonomous Agent Fleets: Four Generations of Orchestration* | Systems-engineering history of the four agentic control planes used to build Faber—local SQLite mailspaces, networked multi-host coordination, script-driven integration queues, and event-driven GitHub orchestration (`Shipyard`)—analyzing the scaling wall that forced each transition (branches into `14-XX` below). |
| `15` | *Quantitative Software Archaeology of an AI-Built Compiler: Throughput, Churn, Review Yield, and Cost* | Longitudinal empirical study pairing scrubbed commit graphs, coordination-log archives, and PR/CI telemetry with reproducible public Hugging Face datasets (`faberlang/paper-15-*`) measuring code survival, review calibration, and model-tier economics across orchestration eras (branches into `15-XX` below). |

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

### Paper `13` Sub-Series: Language & Compiler Archaeology (`13-XX`)

Each sub-numbered report traces one major architectural pivot through the Radix commit history—what design was tried first, what empirical failure or friction forced a change, and what invariant survived:

| # | Working Title | Reserved Scope |
| :---: | --- | --- |
| `13-01` | *Three Compiler Foundations in Sixty Days: TypeScript Bootstrap, Self-Hosting, and the Rust Rewrite* | Early bootstrap timeline (`2025-12`–`2026-04`), file-extension and grammar churn, lessons from an early self-hosted compiler attempt, and the consolidation onto a Rust compiler workspace. |
| `13-02` | *From Latin-Only Keywords to Mathematical Glyphs and Thirteen Sealed Locales* | The semiotic and multilingual pivot: replacing ASCII operator overloading with dedicated mathematical glyphs, separating canonical AST identity from surface vocabulary, and scaling to thirteen sealed locale packs. |
| `13-03` | *How One AST Split into Four IRs: The Emergence of HIR, MIR, KIR, and AIR* | Why a single tree-walking front end broke down under multi-target emission, native JIT execution, GPU kernel lowering, and compile-time autodiff, forcing four strict IR boundaries. |
| `13-04` | *Targets Born, Rewritten, and Retired: Cranelift, Source Emitters, WebAssembly, and External Plugins* | Historical arc of compilation targets—from initial TypeScript/Zig prototypes to the native Cranelift default, multi-language source emitters, direct WASM emission, and external S-expression plugins. |
| `13-05` | *Hardening the Semantics: Destination-Owned Numerics, Root Arenas, and Local Static Facts* | Evolution of the type system and runtime model from dynamic scripting toward exact checked intermediates, store policies, explicit root arenas, and deterministic intraprocedural narrowing. |
| `13-06` | *The GPU and Autodiff Pivot: Single-Source Kernels and the Compiler–Library Seam (`Gradus`)* | How tensor/kernel semantics, reverse-mode autodiff, and quantized ML workloads forced a hard architectural boundary between compiler lowering (`Radix`) and device-neutral library source (`Gradus`). |

### Paper `14` Sub-Series: Agentic Orchestration Archaeology (`14-XX`)

Each sub-numbered report examines one generation of the agentic engineering workflow—its state model, dispatch loop, failure modes, and the bottleneck that drove the next architectural migration:

| # | Working Title | Reserved Scope |
| :---: | --- | --- |
| `14-01` | *Era 1 — Local Multi-Agent Factories: SQLite Mailspaces, Mind/Hand Separation, and Wave Ledgers* | Moving from solo interactive sessions to a local SQLite-backed coordinator with hundreds of thousands of coordination records, strict orchestration-vs.-execution role splits, and wave-based work ledgers. |
| `14-02` | *Era 2 — Networked Control Planes: Central Coordination Servers, MCP State, and Multi-Host Routing* | Migrating coordination state off a single developer laptop to a networked MCP server, pooling heterogeneous build/execution hosts, and diagnosing cold-start and base-branch isolation failures. |
| `14-03` | *Era 3 — The Script-Era Bridge: Shared Integration Branches, Batch Queues, and Daemon Brittleness* | Short-lived script-driven integration queues bridging custom coordinators and GitHub PRs: why batch stacking, polling cron loops, and repo-local ledgers hit reliability walls. |
| `14-04` | *Era 4 — Event-Driven GitHub Orchestration (`Shipyard`): Issues as State, Honest Gates, and Zero Repo Ledgers* | Moving process state entirely onto GitHub issues, labels, comments, and PRs with reusable Actions workflows, executed `Done when` evidence gates, automated adversarial review, and tiered retry escalation. |
| `14-05` | *What Breaks at 400 Commits a Day: Build Caches, CI Contention, Merge Storms, and Spec Drift* | Postmortem of non-LLM scaling bottlenecks at high agent velocity: compiler artifact disk bloat, shared lock contention, merge-queue thrashing, flaky test amplification, and documentation drift. |

### Paper `15` Sub-Series: Longitudinal Telemetry & Economics (`15-XX`)

Each sub-numbered report pairs statistical methodology with scrubbed, reproducible public datasets derived from the historical archives:

| # | Working Title | Reserved Scope |
| :---: | --- | --- |
| `15-01` | *Code Survival, Churn Half-Life, and Revert Rates Across Four Orchestration Eras* | Longitudinal survival analysis of lines and modules across the 44,000+ commit graph, comparing rework, churn half-life, and defect-fix ratios before and after each control-plane transition. |
| `15-02` | *Adversarial Review Calibration: Catch Rates, False Positives, and Judge Fairness* | Empirical evaluation of automated code-review pipelines, meta-audits of reviewer fairness and drift, severity precision/recall, and how cold-diff review affects post-merge defect rates. |
| `15-03` | *Model-Tier Routing Economics: Cost, Latency, and Pass-Rate Scaling Across Task Classes* | Econometric analysis of heterogeneous model routing (frontier vs. mid-tier vs. fast models) across triage, planning, implementation, and review tasks, measuring cost per merged change and escalation yield. |
