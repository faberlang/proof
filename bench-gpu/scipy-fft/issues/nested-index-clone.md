# Open compiler performance issue: nested read copies the intermediate row

Status: reproduced; follow-up for compiler owner/operator review. No language
or compiler change made in this branch. This appears to be a lowering/codegen
optimization opportunity; a language semantic change is not proposed.

On integrated origin/main `b32a6ff4fd4ad9fa20ec86647fcaa1e66d5c314b`, run
from this checkout:

```sh
target/debug/faber emit --target rust --output target/scipy-fft/nested-index-repro.rs bench-gpu/scipy-fft/issues/nested-index-repro.fab
```

The pure read `rows[0][i]` in the attached four-element minimal reproduction
emits an inner `rows.get(0usize).cloned()` before reading `[i]`. For a
`Vec<Vec<f64>>`, this clones the complete inner vector for each scalar read.
The FFT output loop originally read both `result[2*row][k]` and
`result[2*row+1][k]` for every coefficient. For a row of length N this creates
O(N²) copied elements during full serialization, despite output containing
only O(N) coefficients. The timing boundary excludes serialization, so this
finding is not an FFT speedup claim.

Scenario workaround: bind each real/imaginary row once outside the coefficient
loop. This preserves the complete output contract and requires no language
change. The corresponding generated scalar reads operate on the row vectors.
The first release large verification took approximately 14.6 seconds per native
process including this output path; retain the receipts as historical evidence.
An after-change duration is recorded in the scenario ledger after rerunning the
same correctness workload.

Candidate follow-up: determine when a read-only nested projection can borrow
its intermediate container instead of cloning it, without changing alias,
mutation, lifetime or error semantics. Require generated-source inspection and
behavioral regression proof. This branch does not implement that change.
