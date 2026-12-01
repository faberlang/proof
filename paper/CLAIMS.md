# Whitepaper Claims & Authoritative Source Ledger

Every quantitative, semantic, architectural, and empirical claim in `paper/sections/*.tex` maps to an authoritative source in `radix`, `gradus`, or `proof`. Automated maintenance runs (`./paper/scripta/refresh-data` followed by `./paper/scripta/build`) regenerate `paper/data/*.tex` without churning prose; update `sections/*.tex` only when implemented language or compiler changes, IR/target changes, or new benchmark receipts alter a row below. The paper describes implemented behavior only; planned features stay out until the compiler accepts and runs them.

## 1. Metadata & Codebase Scale (`data/meta.tex`, `data/codebase.tex`)

| Macro / Claim | Authoritative Source | Refresh Mechanism |
| --- | --- | --- |
| `\RadixGitSha`, `\GradusGitSha`, `\ProofGitSha` | `git rev-parse --short=10 HEAD` across the 3 checkouts | `paper/scripta/refresh-data` |
| `\GrammarRuleCount` | `radix` `grammar/EBNF.md` (`# [NNN]` headers from `grammar/sources/source.fg`) | `paper/scripta/refresh-data` |
| `\LocalePackCount` (`8` sealed packs) | `radix` `locale/*/pack.toml` (`ar`, `en`, `hi`, `la`, `th-TH`, `vi`, `zh-Hans`, `zh-Hant`) | `paper/scripta/refresh-data` |
| `\DiagCodeCount` / `\DiagIssueCount` | `radix` `locale/en/pack.toml` (`[diagnostics.*.issues.*]`) & `crates/radix-semantic/src/catalog*.rs` | `paper/scripta/refresh-data` |
| `\RadixCrateCount`, `\RadixProdLoc`, `\RadixTestLoc` | `radix` `crates/*/Cargo.toml` + `runtime/clif/Cargo.toml` (`*.rs` vs `*_test.rs`) | `paper/scripta/refresh-data` |
| `\NormaModuleCount`, `\NormaLocCount` | `radix` `lib/norma/src/*.fab` | `paper/scripta/refresh-data` |
| `\GradusModuleCount`, `\GradusQuantFormatCount` (`39`), `\GradusLocCount` | `gradus` `src/**/*.fab`, `src/quant/*.fab`, `exempla/quant-corpus-*/src/main.fab` | `paper/scripta/refresh-data` |
| `\ProofSimCount`, `\ProofWorkloadCount`, `\ProofTrainingCount`, `\ProofInferenceCount`, `\ProofStencilCount`, `\ProofBenchCount` | `proof/{simulations,workloads,training,inference,stencil,bench,bench-gpu}/` | `paper/scripta/refresh-data` |

## 2. Surface Semantics & Formal Core (`02-philosophy.tex`, `03-formal-core.tex`)

| Claim | Authoritative Source |
| --- | --- |
| Default native Cranelift + GPU toolchain (`mir-clif`, `mir-metal`, `kir-ptx`, `device-runtime`, `hir-faber`; `hir-rust` optional) | `radix` `crates/faber/Cargo.toml` (`[features] default` & `run`) |
| Directional glyphs (`=`, `←`, `↤`, `↦`, `↞`, `↠`, `⇇`, `↢`, `→`, `⇥`, `⊥`, `✓`/`✗`, `∴`) and retired ASCII comparisons | `radix` `grammar/EBNF.md`, `skills/faber/SKILL.md`, `skills/faber/references/operators.md` |
| Type hole `_` vs. positional name hole `?`; `let`/`mut`/`ref`/`const` & `copy`/`own` acquisition | `radix` `skills/faber/SKILL.md` ("Type hole `_` and name hole `?`") & `crates/radix-semantic/src/passes/borrow*.rs` |
| Sealed single-locale packs (`PARSE040:wrong_locale_type`) & `faber convert` bijection | `radix` `crates/faber/src/package/locale.rs`, `crates/radix-hir-faber/`, `paper/examples/02_locale_{en,la}.fab` |
| Destination-owned store policies ("math in the ether", Ruling 51), `[-2^63, 2^64-1]` envelope, host `float_widen` round-once vs. kernel per-op | `radix` `docs/design/numeric-model.md`, `crates/radix-semantic/src/passes/float_widen.rs` |
| Raw-bits list reinterpretation and endian requirements | `radix` `grammar/EBNF.md` (bulk bits-list conversions), `crates/radix-hir-ts/src/expr/bits_list.rs`, `corpus/reference/conversio/bits/bits-bulk.fab` and `corpus/reference/reject/bits/bits-bulk-hint-reject.fab` |
| Policy generic domains, defaults, and forwarding subset checks | `radix` `grammar/EBNF.md`, `crates/radix-semantic/src/lower/policy_domain.rs`, `crates/radix-semantic/src/passes/typecheck/generic_policy_test.rs` |
| Parameterized binary floats `float[S, E, M]`, IEEE aliases (`f16`..`f64`), OCP `UE8M0` (`float[0, 8, 0]`), and single-rounded `.ldexp(k)` | `radix` `docs/design/parameterized-floats.md`, `crates/radix-types/src/float_format.rs`, `runtime/clif/src/param_float.rs` |
| First-class scalar `complex<T>` (`cf32`, `cf64`), Smith division, `via le\|be` codecs | `radix` `docs/design/complex.md`, `crates/radix-types/src/complex_math.rs` |
| Unified flow-sensitive range & null narrowing (`LiveLength`, `Binding`, `Axis`) -> `ProvenIndex` | `radix` `docs/design/range-narrowing.md`, `crates/radix-semantic/src/passes/typecheck/flow_range.rs` |

## 3. Compiler Architecture, AD & ML Boundary (`04-architecture.tex`, `05-differentiable-ml.tex`)

| Claim | Authoritative Source |
| --- | --- |
| Four-IR geometry (`HIR`, `AIR` above `MIR`, `KIR` below `MIR`), 5 `KIR` printers, determinism & total-order folds, `TileMma` fragments | `radix` `crates/radix-kir/src/lib.rs`, `crates/radix-air/src/lib.rs`, `crates/radix-kir-{msl,ptx,llvm,clif}/` |
| Cargo-enforced oracle isolation (`radix-kir-oracle`, `radix-air-nodes`, `radix-air-oracle`) | `radix` `crates/radix-kir/Cargo.toml`, `crates/radix-air/src/lib.rs` |
| Affine lane independence & lowest-failing-lane fault ordering | `radix` `crates/radix-semantic/src/passes/thread_independence.rs`, `crates/radix-kir/src/lib.rs` |
| Transitive synchronous kernel-helper eligibility (`Proven`/`Conditional`/`Rejected`/`Unproven`) | `radix` `crates/radix-semantic/src/passes/kernel_eligibility.rs` |
| KIR three-point uniformity lattice (`Uniform`, `SubgroupUniform`, `Varying`) & fault-before-barrier deadlock rejection | `radix` `crates/radix-kir/src/uniformity.rs`, `crates/radix-kir/src/validate/` |
| Cranelift host root arena (`__faber_clif_v1_main`) & steady-loop zero-allocation device promise (`R7`, `SteadyProbe`) | `radix` `docs/design/allocation-and-memory-lifecycle.md`, `runtime/clif/src/arena_region.rs`, `crates/faber/src/package/device/session_dispatch.rs` |
| Runtime-ID `table.gather(ids)` -> `ScatterAdd` VJP & uniform out-of-range fault | `radix` `docs/design/runtime-id-gather.md`, `crates/radix-air/src/reverse_ad/` |
| Three-way boundary law (`gradus` vs. `radix` vs. hosts; `ENGINE001`/`ENGINE002` fail-closed) | `gradus/AGENTS.md`, `radix` `skills/faber/SKILL.md`, `gradus/src/model/{gguf_manifest,safetensors,linear_weight}.fab` |

## 4. Empirical Evaluation & Limitations (`06-evaluation.tex`, `08-limitations.tex`)

| Claim | Authoritative Source |
| --- | --- |
| Multi-target compatibility matrix (target-specific analyzable cases) | `radix` `corpus/reference/measurement/compat/*.json` (`data/corpus.tex`) |
| `ProvenIndex` GPU speedup (`193 us -> 121 us` on `attention-forward-lane`) | `proof/training/README.md` ("attention forward" findings) |
| Historical SmolLM2 Metal GPU ramp vs. MLX ceiling; 2026-11-29 release sweep and follow-up | `proof/training/README.md` (2026-11-29 full sweep and post-release KIR loop-counter follow-up; historical `data/benchmarks.tex`) |
| 2026-11-29 release inference and stencil Metal sweeps, shader expansion and setup costs | `proof/inference/README.md` and `proof/stencil/README.md` (2026-11-29 sweeps) |
| Historical `prefill-layer` transposed-view anomaly and 2026-11-29 plain-layout measurement | `proof/inference/README.md` ("Prefill" and 2026-11-29 sweep) |
| External baselines (`numba-grayscott2d` `0.018x` med / `0.071x` large; `numba-particles` CPU `t4`..`t18` `0.90x` & Metal `0.59x` / `56.9 ms` GPU) | `radix` `corpus/bench-gpu/{numba-grayscott2d,numba-particles}/` JSONL & `REPORT.md`, `proof/bench-gpu/README.md` |
| Gradus Stage-4 `full` AC-gated baseline & 4 non-comparability exit codes (`3`..`6`) | `gradus/bench/baselines/baseline-20260827-re792964-hc9cfb5a-g536b7ab.{json,md}`, `gradus/docs/benchmark-method.md` |
