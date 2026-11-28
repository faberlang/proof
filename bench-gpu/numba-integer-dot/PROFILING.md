# Integer dot profiling and bounded optimization

The initial profile uses the existing debug compiler at integrated source
`b32a6ff4fd4ad9fa20ec86647fcaa1e66d5c314b`, compiler SHA256
`898a8781bbaa6485d6f2ee9107314ad633edb2b6cf2c8e13de11b24bafa4ccc8`.
The laptop was on AC before and after the profile. Sampling perturbs execution;
these are attribution observations, not benchmark timings.

A three-second, 1ms-interval macOS `sample` run captured 1,833 main-thread
samples during repeated large solves. The two indexed list-read call sites
accounted for 772 + 672 = 1,444 inclusive samples (78.78%). Their children include
`__faber_clif_v1_list_get`, `ArenaBuf::get/as_slice`, integer index conversion,
slice bounds and raw-slice precondition checks. The remaining samples are mostly
unsymbolized JIT instructions. This does not establish a count of calls or
attribute all remaining time to arithmetic. The debug-built runtime is a material
part of the original gap; compare an optimized existing build before proposing
compiler or language changes.

The installed Numba/LLVM assembly for the same int32-input/int64-output function
contains vector loads and `smlal.2d` / `smlal2.2d` multiply-accumulates. The sample
and compact assembly excerpt are under `evidence/2026-11-01-profile/`; full raw
LLVM IR and assembly remain in ignored `target/.../profiles/numba-assembly/`.
The native object disassembly also shows scalar multiply/high-half arithmetic
and indirect runtime list-read calls. No runtime or compiler was edited.

## Timing correction

The first attach attempt waited for the warmup vector and found the process
already exiting. A second attach at a fixed launch delay succeeded. Live runtime
code explains the result: `runtime/clif/src/lib.rs` buffers stdout in `OUT` and
flushes on completion. Thus the historical multi-window process's first observed
stdout timestamp includes all warm calls. It is **not a valid startup-latency
measurement**. Historical warm intervals remain valid: they are read inside
Faber around each complete dot call and checked against the independent oracle.
Earlier immutable receipts are retained; their first-result interpretation is
superseded here.

The measurement runner now uses a separate zero-window process for first-result
latency, validates its entire output, and records its power/memory/host state.
Warm windows run in a second process. The protocol checker requires exactly one
complete vector for a cold process and rejects accidental warm samples there.
No runtime buffering or language semantics were changed.

## Bounded search

The permitted search is limited to the original list loop, a scalar-expression
family (combined hoist/product-cell and hoist-only variants), a typed tensor
candidate using existing syntax, the unmodified optimized release build, and the existing release Rust backend.
Both products and all complete sums retain exact int64 semantics. No candidates
may replace real inputs with a formula or precomputed results. The natural serial
Numba fused loop is retained with fastmath disabled. All later timings remain
exploratory until a quiet measurement window is reserved.


## Selection and remaining profile

The bounded medium trials used two fresh processes per competitor and three
windows per warm process, with separate single-result startup processes. Power
was AC at all recorded endpoints. These are selection trials, not final quiet-host
measurements; source/compiler/artifact identities are retained with each receipt.

| Existing route / candidate | Exploratory medium median |
| --- | ---: |
| Release CLIF, original list loop | 637,563 ns |
| Release CLIF, combined scalar rewrite | 533,396 ns |
| Release Rust, original list loop | 173,104.5 ns |
| Release Rust, combined scalar rewrite | 213,874.5 ns |
| Release Rust, row-start hoist only | 214,771 ns |

Select the existing release Rust application backend with the original fused
source. Reject both source rewrites on that selected path. No language semantics,
compiler optimization passes or runtime implementation were changed. The helper
`build-rust` copies source to an owned ignored target directory before invoking
the existing release target, and hashes source, generated Rust, compiler and
executable. Production warm measurements exclude that separately recorded AOT
build; prepared-artifact startup is not a cold build-to-result claim.

A later 3-second sample at a 4-second launch delay, over 1,000 repeated large
solves, captured 2,539/2,547 main-thread samples (99.69%) in generated native
`dot_rows`. The indexed generic CLIF helper stack is absent. A preliminary
1-second-delay Rust sample included input parsing and is retained only in raw
scratch, not used as warm-loop attribution. The retained warm sample and its
receipt identify the actual artifact and source. Native disassembly still has
scalar wide arithmetic (`mul` / `smulh`, carry and condition checks); Numba's
vector multiply-accumulate excerpt differs. This localizes remaining work to the
compiled computation, but does not prove one proposed transformation is sufficient
or authorize removing exact arithmetic or bounds checks.

Typed host tensors pass runner checks but CLIF intentionally rejects them with
`PKG001:clif-policy`. CPU kernel attempts report named wide/trapping proof gaps.
Existing ranged host cells can express `trapping<i32, -1000 … 1000>`, but kernel
parameters of that type are refused by `SEM008:nucleum_ranged_policy_not_built`.
The alternatives and unchanged numeric invariants are filed for operator review
as [issue #22](https://github.com/faberlang/radix/issues/22). They were not
implemented. Candidate packages and exact proofs remain under `candidates/`.

## Current integration

Before final measurements, merged `upstream main` from `b32a6ff4fd` to
`569b9ab67fbaa095af433147569dab876834342c` in merge `ae8c037bb5`. The upstream
changes concern C code generation and locale diagnostics; this scenario has no
changes there. Rebuilt release compiler in 38.455s and debug compiler in 29.523s,
then rebuilt the prepared Rust application. Earlier profiling/build receipts
retain their own b32a source identities; new paired measurements use the current
integrated source and freshly rebuilt artifacts. No comparison mixes source tips.

The final fresh-artifact profile at integrated `569b9ab67f` independently repeats
the attribution: 2,308/2,316 samples (99.65%) in native `dot_rows`, with no generic
CLIF getter stack. Its compiler and executable hashes match the final Rust
measurement receipts. The retained prior-artifact disassembly is explicitly
labelled with that older artifact; no cross-tip timing ratio uses it.

The final application-build wrapper confines embedded-runtime extraction with
`XDG_CACHE_HOME` under the owned target tree. The measured executable's identity
remains unchanged in its receipts; the separately rebuilt contained artifact
passes full three-size correctness and records its own hash/toolchain/lock.
