# Proof-directed check audit and parallel follow-up

Frozen audit baseline: 5e294cccf6ac56a6889df38b9f3a72bfcfa52e35.
The audit covers both performance Faber programs present at that commit, their
Rust host call graph, integer-range lowering, tensor access and native row
parallelism. It is not an audit of every Faber backend or every future scenario.

Two independent families reviewed the same baseline: native GPT
gpt-6.1-sol (/root/check_audit_gpt) and GLM glm-5.3 (Grok session
01a1996b-767b-7252-92b8-7279ac7fb594). A glm-5.3-flash Hand reconciled their
reports and verified six source excerpts against frozen Git source. The parent
used that short receipt, not a purported consensus inferred from matching
reports. Both audits are residual, with their validation limits retained.
The reports, harness identities and source-verification hashes are under
receipts/check-audit-2026-11-01/.

## Findings and implementation frontier

| Surface | Finding | Disposition |
| --- | --- | --- |
| CLI and RNG integer facts | Bare integers discard known dimension/count/state bounds; exact-fit wrappers appear in untimed preparation | Application now uses trapping range aliases; invalid values still fail once at the boundary |
| Kernel WARN033 | Warning consumer ignores interval facts already used by HIR/MIR bounds proofs | Warning now consults the same per-axis interval query; this is diagnostic consistency, not a new runtime proof |
| Standard-layout admission | A stride Vec is allocated for a predicate; large path checks the same immutable layout twice | Allocation-free predicate and consolidated admission under implementation |
| Row contraction | Repeated checked row/k slices follow whole-buffer admission | Checked entry slices followed by chunk/zip walking under implementation; ascending-k math unchanged |
| Literal tensor get | Method emission builds an index Vec; bracket emission has a stack path | Stack lowering under implementation, with numeric store/error behavior preserved |
| Ranged integer conversion | Explicit widening of an alias can be misclassified as string parsing | Numeric classification/proof-directed conversion fix under implementation; unsafe narrowing remains checked |
| Worker configuration | Environment and available-core values are dynamic | Keep per-call reads; do not silently cache configuration or assume dedicated cores |
| Opaque timestamp results | No static nonnegative/ordering postcondition is carried by the declared return type | Keep required conversion/result checks; no trusted-fact invention |

Trapping is not a request to suppress failures. The useful facts are the stored
ranges: dimensions 1..2048, repeat/window bounds, input count up to 4,194,304,
and the Park-Miller state below 2,147,483,647. Its multiplication by 48,271 is
below 2^47. Bounds apply at stores, not per operation. No wrapping or saturating
substitute is introduced to get green results. Bare float32 tensor math is
retained; adding trapping float wrappers would change the requested policy.

The primary application parses text through int and stores into each trapping
alias once, replacing the former duplicate manual guard. Loop limits use legal
local widening because the current interval syntax requires bare integer
endpoints. Required malformed/zero/oversized argument failures are tested by
direct native invocation.

## Checks that remain necessary

Dynamic parser failures, tensor shape/backing-length validation, physical offset
overflow, custom-view resolution, stale/aliased buffer ownership and allocation
budgets are not licensed away by a logical index interval. Shared runtime APIs
also serve dynamic and external callers. Optimizations must preserve their
errors, validate actual buffers at admission, and avoid unchecked indexing.

The checked_add range-iterator source is not proof of surorchestratorng warm-loop cost:
the native auditor inspected optimized code and found the timed walks reduced
by LLVM. Such source checks are not removed merely to improve a grep count.
Preparation and warm measurements remain distinct.

## Parallel execution follow-up

The new secondary package uses existing Faber @kernel, size parameters and
for-from coordinate/thread-lane constructs. HIR already proves the inner
0 <= k < K reads, MIR carries ProvenIndex, and CPU dense reads can skip the
logical-extent comparison. WARN033 previously contradicted that proof.

A release Faber host was built for CPU-device measurements. Instrumented stats
runs establish worker/partition/workgroup coverage; timed runs omit --stats.
Native Rust worker scaling and the CPU-device/MIR route are separate curves and
will not be combined into one ratio. The full last timed result is checked,
not an untimed recomputation.

A private-local cluster diagnostic admitted six partitions and eighteen threads
but refused this matrix kernel before launch: E_DEVICE_UNSUPPORTED /
private_partition_facts_unproven. Zero launches and zero completed logical calls
were recorded. Numeric index bounds do not prove a private-partition data plan.
No transport change or unchecked override was attempted. CUDA-spanned slabs are
not a local CPU path and are not claimed as benchmarked.

The implementation checkpoint and preliminary secondary samples are recorded in
PAUSE.md. The full worker sweep and repeated secondary sampling remain pending
at the operator's requested pause; this audit is not marked complete.
No language syntax, arithmetic policy, proof requirement or test budget changes
are authorized or implemented.
