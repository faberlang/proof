# Whitepaper Claims & Authoritative Source Ledger

Every quantitative, semantic, architectural, and empirical claim in `paper/sections/*.tex` maps to an authoritative source in `radix`, `gradus`, or `proof`. Automated maintenance runs (`./paper/scripta/refresh-data` followed by `./paper/scripta/build`) regenerate `paper/data/*.tex` without churning prose; update `sections/*.tex` only when implemented language or compiler changes, IR/target changes, or new benchmark receipts alter a row below. The paper describes implemented behavior only and omits rolling version numbers (identifying snapshots by commit SHA and build date); planned features stay out until the compiler accepts and runs them.

## 1. Metadata & Codebase Scale (`data/meta.tex`, `data/codebase.tex`)

| Macro / Claim | Authoritative Source | Refresh Mechanism |
| --- | --- | --- |
| `\RadixGitSha`, `\GradusGitSha`, `\ProofGitSha`, `\BuildDate` | `git rev-parse --short=10 HEAD` across the 3 checkouts + `radix` commit date | `paper/scripta/refresh-data` |
| `\GrammarRuleCount` (`303` productions) | `radix` `grammar/EBNF.md` (`# [NNN]` headers from `grammar/sources/source.fg`) | `paper/scripta/refresh-data` |
| `\LocalePackCount` (`13` sealed packs) | `radix` `locale/*/pack.toml` (`ar`, `de`, `en`, `es`, `fr`, `hi`, `la`, `pt-BR`, `ru`, `th-TH`, `vi`, `zh-Hans`, `zh-Hant`) | `paper/scripta/refresh-data` |
| `\DiagCodeCount` (`1,749`), `\DiagErrorCount` (`1,678`), `\DiagWarnCount` (`61`), `\DiagInfoCount` (`10`) | `radix` `locale/en/pack.toml` (flattened `[EWI]nnnn` `[diagnostics.<ID>]` entries), `crates/radix-diagnostics/src/{registry,legacy_bridge}.rs` | `paper/scripta/refresh-data` |
| `\RadixCrateCount`, `\RadixProdLoc`, `\RadixTestLoc` | `radix` `crates/*/Cargo.toml` + `runtime/clif/Cargo.toml` (`*.rs` vs `*_test.rs`) | `paper/scripta/refresh-data` |
| `\NormaModuleCount`, `\NormaLocCount` | `radix` `lib/norma/src/*.fab` | `paper/scripta/refresh-data` |
| `\GradusModuleCount`, `\GradusQuantFormatCount` (`39`), `\GradusLocCount` | `gradus` `src/**/*.fab`, `src/quant/*.fab`, `exempla/quant-corpus-*/src/main.fab` | `paper/scripta/refresh-data` |
| `\ProofSimCount`, `\ProofWorkloadCount`, `\ProofTrainingCount` (`58`), `\ProofTrainingMeasuredCount` (`55`), `\ProofTrainingPassCount` (`50`), `\ProofInferenceCount`, `\ProofStencilCount`, `\ProofBenchCount` | `proof/{simulations,workloads,training,inference,stencil,bench,bench-gpu}/` & `proof/training/README.md` (2026-11-29 sweep) | `paper/scripta/refresh-data` |

## 2. Surface Semantics & Formal Core (`02-philosophy.tex`, `03-formal-core.tex`)

| Claim | Authoritative Source |
| --- | --- |
| Default native Cranelift + GPU toolchain (`mir-clif`, `mir-metal`, `kir-ptx`, `device-runtime`, `hir-faber`, `faber shell`/`fsh`; `hir-rust` & linked `mir-wasm` under `full-targets`) | `radix` `crates/faber/Cargo.toml` (`[features] default` & `full-targets`), `crates/faber/src/cli/mod.rs` |
| Directional & relational glyphs (`=`, `←`, `↤`, `↦`, `⇇`, `↢`, `→`, `⇥`, `⊥`, `✓`/`✗`, `∴`, ordering `≺`/`≻`/`≼`/`≽`, set/range inclusion `⊂`/`⊆`/`⊃`/`⊇`, shaped all-element `⊏`/`⊑`/`⊐`/`⊒`, whole-value `≡`/`≅`/`≈` vs. `.eq()`/`.neq()`; `↞`/`↠` reserved & gated via `shaped_conversion_execution_unsupported`) | `radix` `grammar/EBNF.md`, `skills/faber/SKILL.md`, `crates/radix-intrinsics/src/registry.rs`, `crates/radix-semantic/src/catalog_semantic.rs` |
| Unified `[...]` bounded capacities (`string[N]`, `ascii[N]`, `list<T, [N]>`, `list<T, [lo ‥ hi]>`, `[_]`), text/ASCII `char` indexing, failable `.slice()`, and `char` Unicode predicates | `radix` `skills/faber/SKILL.md`, `skills/faber/references/grammar.md` |
| Three-tier value/acquisition model (register scalars, explicit non-aliasing bounded buffers with `copy`/`own`/freezing `ref`, aliasing containers with cursor `ref`), capture-free closures by default (`capture`/`captura`), and postfix `static` (`generis`) callable modifier | `radix` `skills/faber/SKILL.md`, `crates/radix-semantic/src/passes/{borrow*,callable_purity}.rs` |
| Sealed 13-locale syntax packs & `faber convert` bijection; flat `[EWI]nnnn` diagnostic registry with transitional `(code, issue)` bridge | `radix` `crates/faber/src/package/locale.rs`, `crates/radix-hir-faber/`, `crates/radix-diagnostics/src/{registry,legacy_bridge}.rs`, `paper/examples/02_locale_{en,la}.fab` |
| Destination-owned store policies ("math in the ether"), `[-2^63, 2^64-1]` envelope, host `float_widen` round-once vs. kernel per-op; ranged float stores on `clif-jit` & Rust; kernel `trapping<float>` vs. refused `saturating`/ranged float cells | `radix` `docs/design/numeric-model.md`, `crates/radix-semantic/src/passes/{float_widen,kernel_legality}.rs` |
| Parameterized binary floats `float[S, E, M]`, IEEE aliases (`f16`..`f64`), OCP `UE8M0` (`float[0, 8, 0]`), and single-rounded `.ldexp(k)` | `radix` `docs/design/parameterized-floats.md`, `crates/radix-types/src/float_format.rs`, `runtime/clif/src/param_float.rs` |
| First-class `complex<T>` (`cf32`, `cf64`), Smith division, and packed `[re, im]` `list<complex<T>>` / `tensor<complex<T>, S>` storage & `via le\|be` codecs | `radix` `docs/design/complex.md`, `crates/radix-types/src/complex_math.rs`, `crates/radix-mir-values/src/complex_abi.rs` |
| Unified flow-sensitive range & null narrowing (`LiveLength`, `Binding`, `Axis`), host `for ∞`, `for ... until` (`donec`) stop-guard narrowing, and scoped `<via P ∈ Domain>` policy specialization (`match P` folding, `via _`, `.rope`/`.softmax` forwarding) | `radix` `docs/design/range-narrowing.md`, `crates/radix-semantic/src/passes/typecheck/flow_range.rs`, `skills/faber/SKILL.md` |

## 3. Compiler Architecture, AD & ML Boundary (`04-architecture.tex`, `05-differentiable-ml.tex`)

| Claim | Authoritative Source |
| --- | --- |
| Four-IR geometry (`HIR`, `AIR` above `MIR`, `KIR` below `MIR`), 5 `KIR` printers (`msl`, `ptx`, `llvm`, `clif`, `wgsl`), determinism & total-order folds, `TileMma` fragments | `radix` `crates/radix-kir/src/lib.rs`, `crates/radix-air/src/lib.rs`, `crates/radix-kir-{msl,ptx,llvm,clif}/`, `crates/radix-mir-wgsl/` |
| Cargo-enforced oracle isolation (`radix-kir-oracle`, `radix-air-nodes`, `radix-air-oracle`) | `radix` `crates/radix-kir/Cargo.toml`, `crates/radix-air/src/lib.rs` |
| Affine lane independence, lowest-failing-lane fault ordering, and host `for ... thread` worker pools (C, Rust, Python, TS vs. sequential `clif-jit`) | `radix` `crates/radix-semantic/src/passes/thread_independence.rs`, `crates/radix-kir/src/lib.rs`, `crates/radix-mir-clif/src/lower/call.rs` |
| Transitive synchronous kernel-helper eligibility (`Proven`/`Conditional`/`Rejected`/`Unproven`) | `radix` `crates/radix-semantic/src/passes/kernel_eligibility.rs` |
| KIR three-point uniformity lattice (`Uniform`, `SubgroupUniform`, `Varying`) & fault-before-barrier deadlock rejection | `radix` `crates/radix-kir/src/uniformity.rs`, `crates/radix-kir/src/validate/` |
| Cranelift host root arena (`__faber_clif_v1_main`), three-class value taxonomy (`own` zero-alloc vs. `copy` deep duplicate), & steady-loop zero-allocation device promise (`R7`, `SteadyProbe`) | `radix` `docs/design/allocation-and-memory-lifecycle.md`, `runtime/clif/src/arena_region.rs`, `crates/faber/src/package/device/session_dispatch.rs` |
| Runtime-ID `table.gather(ids)` -> `ScatterAdd` VJP, `TARGETLANE001` MIR-route gate on AIR units, and live shaped-tensor intrinsics | `radix` `docs/design/runtime-id-gather.md`, `crates/radix-air/src/reverse_ad/`, `crates/radix-intrinsics/src/registry.rs` |
| Three-way boundary law (`gradus` vs. `radix` vs. hosts; `ENGINE001`/`ENGINE002` fail-closed) & `gradus` CI (`check-compile` + ratcheted `faber test .`) | `gradus/AGENTS.md`, `gradus/.github/workflows/ci.yml`, `gradus/src/model/{gguf_manifest,safetensors,linear_weight}.fab` |

## 4. Empirical Evaluation & Limitations (`06-evaluation.tex`, `08-limitations.tex`)

| Claim | Authoritative Source |
| --- | --- |
| Multi-target compatibility matrix (`634/634` on `faber`, `rust`, `ts`, etc.) | `radix` `corpus/reference/measurement/compat/*.json` (`data/corpus.tex`) |
| `ProvenIndex` GPU speedup (`193 us -> 121 us` on `attention-forward-lane`) | `proof/training/README.md` ("attention forward" findings) |
| Committed 2026-11-29 SmolLM2 Metal GPU sweep (`radix@1c13ad768e` + `7c5e5360f3` loop-counter fix; `50/55` ramp cases) & verified live execution of RMSNorm AD rungs and `cross-entropy-ad` (`loss_outside_tolerance 1`) | `proof/training/README.md` (2026-11-29 sweep & follow-up; `data/benchmarks.tex`) |
| 2026-11-29 inference (`22` runs, `SharedInputGemv` `qkv-glyph` `1.00x`) and stencil (`13` runs, shader-expansion setup) Metal sweeps; resident-transposed & spanned CUDA transpose folding vs. Metal `prefill-layer` Form 0 | `proof/inference/README.md`, `proof/stencil/README.md`, `radix` `crates/radix-kir-{lower,ptx}/` |
| Window-timed Metal GPU sweep (`05-gemv` `64.98 ms` / `581 GB/s` / `0.84x` MLX on `[49152, 960]`, `01-saxpy` `0.59x`--`0.75x` MLX, `03-scan` `0.26x`--`0.46x` MLX, `07-a2-microsim` `0.08x`--`0.18x` MLX) | `proof/bench-gpu/README.md` (`protocol = "window_ns"` Metal sweep; `data/benchmarks.tex`) |
| Process-wall external baselines (`numba-grayscott2d` `0.018x` med / `0.071x` large; `numba-particles` CPU `t4`..`t18` `0.90x` & Metal `0.59x` / `56.9 ms` GPU) | `proof/bench-gpu/README.md` (`data/benchmarks.tex`) |
| Statement `CarriedReduce` vs. unlowered expression `CarriedReduction` (`carried_reduction_source_shape_not_lowered`), `return thread` refusal, and Gradus Stage-4 `full` AC-gated baseline | `radix` `crates/radix-mir-lower/src/lower.rs`, `gradus/bench/baselines/baseline-20260827-re792964-hc9cfb5a-g536b7ab.{json,md}` |
