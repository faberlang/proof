# Proposed next experiment: native slice ABI and SIMD

Status: review proposal only. No compiler or language change implemented.

The application-only search still leaves a roughly 5.2× large-grid gap. Raw
observations are in `receipts/production-discovery/`:

- Numba LLVM IR contains four-wide integer loads and vector reductions.
- The flat native advance function is scalar; its disassembly has no vector
  registers. Static conditional-branch counts include cold failure paths.
- Fixed Faber vectors emitted arrays/from_fn and did not yield SIMD in the
  observed stencil experiment. Manual four-output grouping was slower.
- Row slicing with explicit source borrowing was correct but slower; copies
  remain inside the timing boundary. Bulk output widening was a small gain.
- Host-native CPU flags did not improve the remaining gap.
- Instrumented flat timings put about 84% of phase time in fused update/sum,
  9% in initialization and 7% in materialization. These are diagnostic totals,
  not primary benchmark samples.

## First bounded compiler experiment

Investigate whether index-only list parameters can lower to borrowed Rust
slices (`&[i32]` and `&mut [i32]`) rather than borrowed Vec descriptors. This
is a code-generation hypothesis, not a claim that slices alone guarantee SIMD.
Rust slice arguments may expose stronger buffer alias/length information to
LLVM than the current generated `&Vec<i32>`/`&mut Vec<i32>` call boundary.

Initial write scope requested: native Rust emitter and its focused tests in
`crates/radix-hir-rust/`, particularly existing parameter-borrow analysis
(`src/param_borrow.rs`, its emission tests and signature/call emission).
No grammar, locale, numeric model, runtime policy, public Faber syntax or new
language annotation is proposed. No unsafe indexing or weakened overflow policy.

Eligibility must reject shape-changing, escaping, ownership-sensitive and
unsupported call sites. Preserve current lowering for those cases. Prove
borrow/call compatibility, alias cases, empty/boundary reads and original fatal
index failures; preserve stores and observable numeric behavior.

Success criteria:

1. Same independent complete outputs for all declared sizes and edge/group/tail
   cases; original failure behavior remains intact.
2. Generated-code evidence of any change in alias checks, loop vectorization or
   hot-path branching. If no useful change occurs, record and reject it.
3. Paired, full-output-checked measurements against Numba and the current app,
   with AC/battery, exact flags/artifacts and all samples recorded.
4. Relevant emitter tests and strict Clippy for changed Rust. Existing unrelated
   reds remain visible; no allowances or test weakening.

If this does not expose vectorization, the next investigation is safe loop
bounds-check hoisting with proven extents, or native lowering of existing vector
operations. That is a separate bounded unit, not preapproved scope here.

The original assignment restricts writes to `bench-gpu/numba-heat2d/**` and
explicitly excludes shared compiler/runtime edits. Operator authorization is
required to cross that boundary. This proposal is ready for that decision.
No new language feature has been shown necessary; any actual language proposal
must be filed as an issue for review before implementation.
