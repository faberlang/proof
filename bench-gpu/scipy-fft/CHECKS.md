# Timed-path check census and application feature use

Scope: every path inside `transform`, `fft`, timed repetition and result
consumption in this scenario. Input parsing, validation, planning and final
serialization are classified separately. This is a source/emission census
with executable correctness/performance checks; it is not a cross-family
paired-verdict certification. The native subagents available here are all GPT
models; two Luna advisers supplied source/capability inventories and the parent
verified probes, changes and results.

An emitted helper is **not proof of a surorchestratorng release-machine-code branch**:
LLVM may inline and eliminate it. Benchmarks use release executables. Claims
below distinguish application facts, facts the Faber emitter consumes, and
remaining generated guards. No compiler/language change is authorized here.

| Path/check family | Fact available | Compiler behavior / application disposition |
| --- | --- | --- |
| External dimension/argument/input checks | Values come from a file/CLI; not statically known | Keep parsing, positive dimensions, power-of-two and exact input-count validation before timing. They are necessary admission checks. |
| Private FFT positive/power-of-two check | Main and packing establish it for every current caller; ordinary ranges cannot express power-of-two | Keep the helper precondition. It is once per FFT, not per butterfly. Runtime assertions do not become arithmetic type-range facts in the current Rust emitter. |
| Bit-reversal XOR/AND/right shifts | This is manipulation of a finite bit pattern; permutation keeps j<n≤2^62 | Use `b64`, not mathematical integer bit operations. Repeated exact integer width/cap helpers disappear. Shift count is literal 1; emitted checked-shift handling can fold in release. |
| Bit seed `n/2` conversion | Every i64 value divided by positive 2 fits i64 | Declare an i64 cell, then reinterpret as b64. The trapping-store proof elides its guard; explicit `↦ i64` unnecessarily emitted `TryFrom`. See seed-width probe. |
| Butterfly add/multiply counters and indices | half/base/pos stay in [0,n]; a/b<n; t<plan_stride*n/2 | Existing wrapping-i64 cells emit native arithmetic. Values never wrap, so behavior equals exact arithmetic on admitted inputs. Keep plain-int aliases at subscripts for MIR support. |
| Stage stride division | Positive power-of-two n, half>0; plan_stride is 1 or 2 at callers | Current numeric proof can bound division results but does not emit division as a native arithmetic tree. Exact helper remains; only O(log N) evaluations per row. No unsafe replacement or unproved annotation added. |
| Packing `2*k`, `2*k+1` | 0≤k<m=n/2 implies even<n and odd<n, with no overflow | Use bounded wrapping counters consistently; repeated exact-store helpers and generic checked range iterators disappear. |
| Reconstruction `m-k`, `k+m` | q=0 at k=0, otherwise 1≤q<m; upper<n | Same bounded counter treatment. No negative index or wrap is reachable; array checks remain as a guard against broken invariants. |
| FFT reads/writes (re/im/twiddles) | Algorithmically bounded, but dynamic vector lengths are separate values | Rust emission still uses checked Vec access. Do not call human invariants compiler proofs or remove checks with unsafe code. |
| Packing/reconstruction reads/writes | Bounded by loop/paired shapes; no dependent list-length contract in these signatures | Same remaining Vec guards. Numeric ranges alone do not establish receiver length. |
| Zero-fill and row/output append | Runtime lengths and capacity; appending changes shape | Vec growth/allocation checks are not arithmetic trap checks. No current runtime reserve facility was verified. Finite list ranges add shape guards; do not use them as a reserve hint. Allocation remains timed. |
| Row iteration | Read-only input; emitted loop clones a row | This is copying, not a check. Borrowing/elision is a separate codegen issue; no semantic or compiler change made. |
| Timed repetition loop | Repetition count is positive but runtime-selected | Its range iterator retains checked increment in emitted Rust. Cost is once per complete transform, not per element; no language feature shown to eliminate it safely here. |
| Timed scalar consumption | Result is nonempty for valid positive batch/n | Current return type is an unbounded list, so Rust emission still checks both accesses and clones the first row. Preserve consumption and timing boundary; changing it is a different benchmark contract. |
| Timer calls | Host call is failable by its API | Keep required error handling. No static feature certifies host success. |
| Floating-point stores | Contract is ordinary float64/IEEE, matching SciPy | No trapping-float checks are emitted. Adding `trapping<f64>` would change non-finite semantics and add checks; it is not an optimization. |
| Final serialization indexing | Outside warm timing | Previously row-bound once to avoid O(N²) cloning. Its remaining bounds guards do not explain warm FFT timings. |

## What ranges and trapping actually prove

The Rust arithmetic proof reads literal values and stored integer type/range
bounds. It supports interval facts for +, −, ×, negation, division/remainder,
and literal power-of-two masks. A trapping store is elided when the proof fits
its destination. General loop induction, relations such as k<m, assertions and
power-of-two tests are not inputs to this arithmetic proof.

Narrowing every counter to a trapping range is therefore not automatically
better: a counter of range [0,L] incremented by one has the type-level interval
[1,L+1]. Unless the loop guard's fact reaches that proof, the compiler must
check the store. Likewise, a ranged list retains a plain Vec carrier and finite
append bounds add checks. The application uses the features that actually
remove work here rather than adding annotations that create new guards.

Relevant compiler owners: `expr/exact_int_range.rs` and `expr/exact_int.rs` in
`radix-hir-rust`; semantic `flow_range_index.rs` supplies proven index facts to
the HIR→MIR path. The HIR Rust emitter does not consume that proof table.
`.at()` does not provide a general unchecked Rust read; replacing `[]` by it
also changes error-channel handling. No such substitution was made.

## Compiler-review reproductions (no patches)

The probes under `issues/check-elision/` show actual current generation:

- `range-arithmetic.fab`: ranged k makes 2*k native and elides the fitting store,
  but even+1 retains an exact helper. The conservative proof requires all
  intermediates to lie inside the **result** interval, rejecting the possible
  intermediate zero even though a native carrier can hold every value. This is
  a proof-precision opportunity, not evidence that a release branch survives.
- `known-bounds.fab`: exact-length-four input and an index in [0,3] still emit
  `.get(...)+trap::some` in the Rust function. Static Faber facts are not encoded
  in the Vec carrier or host access lowering. LLVM may erase checks after inlining.
- `seed-width.fab`: an implicitly stored i64 n/2 omits the `TryFrom` check that
  explicit conversion retained. This feature is now used by the application.

Emit a probe using `target/debug/faber emit --target rust --output
 target/scipy-fft/check-review/PROBE.rs bench-gpu/scipy-fft/issues/check-elision/PROBE.fab`.
Review any compiler improvement separately for soundness, error semantics,
proof transport and release code. No unsafe kernel tier, unchecked access,
fast-math flag, weakened tolerance or unproved numeric-policy weakening was introduced.

## Added parallel control path

The optional worker budget is a trapping range 1…8, admitted once before timing.
The direct W=1 path uses the same FFT. Chunk boundaries are incremental and
balanced using quotient/remainder; their dynamic relations to batch length are
not type-level bounds in the current emitter, so required store/index guards
remain. Frame opener/reply conversion is a dynamic boundary and keeps its type,
shape/empty-reply and access guards. No unchecked array operations were added.
Task/controller/frame/join costs are explicitly part of the secondary workload.
See PARALLEL.md for limits of the native host, CPU lane and cluster paths.

The final controller keeps its validated worker count as
`trapping<i64,1…8>` rather than widening it to plain int. This lets the stored-
range proof establish a nonzero divisor and fitting quotient/remainder stores;
those store guards disappear in emitted Rust. The small-batch cap retains a
range check because its input length is dynamic. This is a confirmed example
of preserving a useful type fact instead of merely asserting it in a comment.


Final validation: release primary/secondary passes check every coefficient;
normal formatting/stage-1/stage-2 gates pass. Remaining strict-pedantic findings
are outside scope and ignored by explicit operator instruction. Native f64
kernel execution is filed for review in GitHub issue #24. No claim of unchecked
host indexing or cross-family independent certification is made.
