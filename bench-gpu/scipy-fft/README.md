# Batched FFT against SciPy

**Status:** implemented and check-reviewed; primary and host-task parallel passes verified. Normal gates pass; exploratory AC results archived.
**Assigned branch:** `spike/perf-scipy-fft`
**Integration ref:** `origin/main` (operator-directed switch, 2026-11-01)
**Start commit:** `1b0a2636ca5bf268acb6a56d9b3739bbc499e5cd`.

Read [the performance corpus contract](../README.md), the repository agent file
and the Faber skills before implementing this scenario.

## Workload contract

Compute an unnormalized forward complex DFT for each row of real-valued deterministic input, matching scipy.fft.fft along the final axis. Return every complex coefficient as explicit real and imaginary arrays if the Faber target has no complex carrier. Initial lengths are powers of two so an actual radix-2 Faber implementation is feasible. SciPy keeps its production FFT implementation; record worker settings.

The initial sizes and dtype are in `scenario.toml`. A size is an execution
dimension of this one scenario. The manifest is a workload contract; no shared
manifest runner is implemented by this initialization.

## Baseline and correctness

Pin Python, NumPy and SciPy. Begin with scipy.fft.fft workers=1; record any later worker grid. Do not substitute a NumPy FFT as the primary competitor.

Independent direct DFT at small size and analytic impulse/constant/single-frequency fixtures; full-output reference checks at performance sizes with a derived, documented error bound. Check sign, normalization, ordering, real/imaginary components and deliberate corruption.

## Performance question

Butterfly execution, complex arithmetic, indexing and buffer traffic. This initial float64 contract is CPU-oriented; other precisions need separate explicitly labelled contracts.

## Initial skeleton assignment

Implement only `bench-gpu/scipy-fft/**` in the assigned isolated checkout.
Create the real `faber/` package, pinned `baseline/` environment, deterministic
inputs, independent checker and a working small verification entry point.
Keep generated builds and environments in the checkout's ignored `target/`.
Document exact working commands and add a checker corruption test. Report
compiler limitations with a minimal reproduction rather than patching shared
compiler/runtime code in this phase. Do not edit shared performance files,
Cargo workspace files, integration branches or unrelated scenario directories.

Initial scope is a verified small skeleton, not large benchmarks or compiler
optimization. Record all missing deliverables honestly. Even if the smoke works,
the initial phase is incomplete until the format, Clippy, strict pedantic and
scenario gates in the parent README pass on the current integrated source.

## Phase ledger

| Phase | Status | Required evidence |
| --- | --- | --- |
| Contract initialization | committed scaffold; not phase-gated | Bootstrap commit, assigned branch and input contract |
| Initial skeleton | implemented; out-of-scope pedantic explicitly ignored | Real baseline and Faber outputs, independent full-output smoke verification, corruption rejection, pinned environment, exact commands and clean quality gates |
| Measurement | implemented; exploratory AC samples archived, final qualification open | Multiple-process interleaved samples, complete correctness checks, immutable receipts and report |
| Optimization | planned | Profile-backed gaps, scoped improvements and fresh paired measurements after integration |

Record start/sync SHAs, actual commands and elapsed times, pass/fail/unrun gates,
blockers, artifact identity and commit hashes below as work proceeds. Update only
this scenario's status; the coordinator reconciles the top-level inventory.

## Implemented small slice (2026-11-01)

The package implements an iterative radix-2 Cooley–Tukey FFT with bit reversal,
float64 real/imaginary lists, negative-sign twiddles, and no normalization. It
computes independent rows and emits every coefficient in row-major order as
`row,index,real,imag`. Input is a text file: batch count, power-of-two length,
then one real value per line. Guards reject inconsistent dimensions and lengths.
Input conversion, twiddle planning, allocation and output are currently part of
execution; there is no timed workload region and no benchmark ratio.

The expert baseline uses the public SciPy `fft` function on one contiguous
float64 batch, `axis=-1`, `norm="backward"`, `workers=1`. Dependencies are
CPython 3.12.15, NumPy 2.2.6 and SciPy 1.17.0, with a distribution hash lock.
SciPy 1.15.3 was tried first but its macOS wheel failed to import a PROPACK
native library on macOS 27.0.1; it was replaced, without bypassing public FFT.

From this checkout root, install the environment as described in
[baseline/README.md](baseline/README.md), then:

```sh
cargo build --locked -p faber
bench-gpu/scipy-fft/verify
PYTHONDONTWRITEBYTECODE=1 target/scipy-fft/venv/bin/python -m unittest discover -s bench-gpu/scipy-fft -p 'test_*.py' -v
target/scipy-fft/venv/bin/python bench-gpu/scipy-fft/gates.py fmt
target/scipy-fft/venv/bin/python bench-gpu/scipy-fft/gates.py stage1
target/scipy-fft/venv/bin/python bench-gpu/scipy-fft/gates.py stage2
target/scipy-fft/venv/bin/python bench-gpu/scipy-fft/gates.py pedantic
```

`verify` copies the package into `target/scipy-fft/package` before building the
native Rust debug target. Both native and MIR-interpreter outputs are checked,
alongside SciPy, against a separately implemented direct O(N²) DFT using
`math.fsum`. The five fixtures are deterministic mixed dyadic values, shifted
impulses, constants, single-frequency cosines and zeros, each batch 2 × length
16. Analytic spectra independently check impulse phase/sign, DC normalization,
and frequency-bin ordering. Every output component is checked. Real/imaginary
corruption, NaN, missing coefficients and reordered coefficients are rejected
for each fixture (25 rejections). Four checker unit tests also pass.

The smoke absolute component bound is `128 * epsilon64 * N * max(1, L1(row))`.
Phase formation and trig error in the direct DFT grow with phase magnitude
(up to approximately 2πN); fsum avoids sequential accumulation error. The FFT
has log2(N) butterfly stages. The factor 128 conservatively covers those
roundoff terms for N=16 and ordinary libm trig accuracy (a few ulps); it is an
engineering error envelope, not a formal libm proof. No relative tolerance
hides zero bins. Medium/large bounds and full-output references remain to be
qualified separately; the small oracle is deliberately not offered as a
performance-size checker.

`target/scipy-fft/verify/receipt.json` records compiler/executable/generated
source hashes, input hashes, upstream/source commits, Python/native-library
configuration, maximum observed errors and rejection results. Process seconds
are diagnostic only: includes startup/I/O and interpretation, with no quiet
host reservation. They are not FFT performance samples. Builds, dependency
environments, generated inputs and logs remain under the ignored target tree.

## Execution ledger

- Start sync: locked `git fetch origin main` and `git merge --no-edit upstream main`;
  already current at `3ff80d5a91059c20f03d4e0dbb32e5c8860f1233`, no merge commit.
  Bootstrap remains an ancestor. All Git mutations use the common-directory
  `performance-writes.lock` with bounded exclusive flock acquisition.
- Cold `cargo build --locked -p faber`: PASS, 203.987 s, 290 s cap.
- `cargo fmt --all -- --check`: PASS, 44.452 s.
- Initial stage 1 with system Python 3.9: FAIL, 16.006 s; seven gate-self-test
  failures from unsupported Python union syntax. Corrected PATH, no code changes.
- `PATH=/opt/homebrew/bin:$PATH ./scripta/test --stage 1`: PASS, 122.018 s;
  all 63 workspace members formatting clean.
- Stage 2 with corrected PATH: PASS, 82.989 s (290 s cap).
- `./scripta/test --pedantic` with corrected PATH: FAIL, 21.244 s.
  Strict pass reports `clippy::doc_markdown` at
  `crates/handroll/src/entropy.rs:50`, `crates/radix-abi/src/lib.rs:597` and
  `:612`. These files match upstream and are outside scenario scope. Owner:
  integration/compiler maintainers. No allowances or lint weakening added.
- Native `faber build --target rust target/scipy-fft/package`: PASS, 10.187 s.
  Generated Rust emits 72 compiler-generated warnings; no generated Rust is
  hand-edited. No maintained Rust source is changed, so additional touched-Rust
  Clippy coverage is not applicable.
- Full-output smoke and deliberate corruption checks: PASS on interpreter,
  native Rust and SciPy. Final synchronized receipts recorded below.
- Four focused checker unit tests: PASS. No full suite or release gates run.

Remaining: strict pedantic blockers above; medium/large full-output checking
and numerical bounds; performance entry point and report generation; reserved
host measurements with interleaved fresh processes and complete resource/power
provenance. No compiler/runtime limitation has been found for this small FFT.
The full corpus suite and this phase remain incomplete.

### Final synchronized closeout

The second locked fetch/merge again found upstream unchanged at
`3ff80d5a91059c20f03d4e0dbb32e5c8860f1233`; no merge commit was created and
no compiler rebuild was needed. Repository instructions and live ladder were
read again. Implementation commit: `a06e63fae5` — Add verified float64 batched
FFT and pinned SciPy skeleton.

On that integrated source, the final required commands passed formatting
(13.009 s), stage 1 (83.869 s), and stage 2 (10.752 s). Strict pedantic failed
again, with the same three inherited `doc_markdown` errors; the last run took
7.615 s. The local gate wrapper's exit-status propagation was corrected and
its failing process status verified. No maintained Rust source was touched.
The initial Python 3.9 failure was environmental and the supported-PATH rerun
passed. No command timed out. The final Faber format check also passed.

Compact immutable receipts are in [evidence/2026-11-01](evidence/2026-11-01/):
`smoke.json` contains every fixture's full-output comparison summary, source,
generated-artifact and input hashes, dependency/native configuration and
corruption results; `gates.json` contains commands, statuses, elapsed times and
log hashes. `pedantic.log` preserves the complete blocker diagnostics. Full
stage logs remain under `target/scipy-fft/`. Smoke source identity is the
implementation commit plus explicit scenario file hashes; subsequent changes
are gate-wrapper correctness and closeout evidence/documentation only.

**Phase complete: no.** The three upstream pedantic findings require a fix by
the integration/compiler maintainers. Small correctness is complete on both
Faber execution paths and SciPy. Performance sizes and measurements remain
unrun. This branch has not been merged into integration, pushed or released.

### Origin integration (operator request, 2026-11-01)

Switched the selected integration reference to `origin/main` at the
operator's explicit request. Under the common `performance-writes.lock`, fetched
`origin main` and merged `origin/main` into this branch. The upstream
advanced from `3ff80d5a91059c20f03d4e0dbb32e5c8860f1233` to
`6cd3b4c3c2379738bed0b5eb8de6f70e39d556c9`. Merge commit:
`1a8cfbb8c8a5a02d60e7a579669375dd32cf9ea1`. No conflicts; both scenario
commits and the bootstrap remain in history. The ordinary radix checkout and
integration branches were not modified.

Reread repository instructions and the live ladder. Rebuilt with
`cargo build --locked -p faber`: PASS, 52.334 s (290 s cap).
`bench-gpu/scipy-fft/verify`: PASS on the merged compiler/runtime for native
Rust, interpreted Faber and SciPy, with all five full-output fixtures and 25
corruption rejections. Four checker unit tests also passed. New identities and
results are preserved in `evidence/2026-11-01-origin-sync/`; older receipts are
unchanged. The receipt records the merge commit plus scenario file hashes
because the integration-reference update was not yet committed when run.

Formatting/stage 1/stage 2/pedantic phase gates were not rerun for this sync-only
request. Prior gate results describe the earlier source state; the phase
remains incomplete and no new performance measurements were collected.

### Implementation continuation (operator ruling, 2026-11-01)

The operator authorized continued implementation and benchmarking, requested
regular commits and pushes, and explicitly said to ignore pedantic errors outside
this scenario's write scope. Such errors remain recorded but no longer block
this scenario's implementation closeout. This is an explicit amendment for
out-of-scope pedantic findings only; scenario findings, normal lint and
correctness still require resolution. No Faber language/compiler changes are
authorized. A proposed language performance change must be raised as an issue
for operator review, not implemented here.

The package now loads and decodes shared input once and constructs its twiddle
plan before timing. A whole-batch `transform` allocates fresh real/imaginary
outputs, resets them from immutable input and executes every FFT. Each warm
sample includes output allocation/copy/reset, all butterflies, replacing the
previous output, and one scalar consumption per workload. Final output
serialization and complete correctness checking are outside timing. The SciPy
worker calls production `scipy.fft.fft` over a contiguous float64 batch with
workers=1, allocating its complex128 result each workload. Its different
algorithm/carrier and smaller copy requirement are permitted: this comparison
is time to the same useful complete result, not matched butterfly instruction
counts. A first-workload time is reported separately from warm samples; it
excludes process startup, loading, decoding and Faber twiddle construction and
must not be called end-to-end cold latency.

`bench-gpu/scipy-fft/prepare` builds this checkout's compiler and the staged
native Rust release package under `target/scipy-fft/`. Its build receipt records
flags, source identities, executable and generated-source hashes. No release
compiler build is required. `baseline/worker.py INPUT WINDOWS REPETITIONS`
uses the same F/T/C timing protocol and complete coefficient CSV as the native
program. Without timing arguments, the original smoke verifier remains valid.
Power metadata must be collected before and after every benchmark process;
AC/battery status changes or unknown status invalidate a measurement window.

#### Performance-size correctness and input family

The dense deterministic performance input is an affine-permuted ramp:
`x[r,j] = (((2*r+3)*j+c[r]) mod N)/N - 1/2`, where
`c[r]=(20261101+r*0x9E3779B1) mod N`. All values are exact dyadic float64
values at the declared power-of-two sizes. This structured family has a closed
form at every frequency and exercises dense nonzero input and output. It does
not claim to represent every signal distribution.

Writing `m=k*(2*r+3)^(-1) mod N`, the exact forward spectrum is DC `-1/2`
and, otherwise, `exp(2πi*m*c[r]/N) * (-1/2 + i*cot(π*m/N)/2)`.
`analytic.py` evaluates this formula using modular integer phase reduction and
elementary trigonometry, with no FFT call. Small tests compare every odd
multiplier through N=32 against the independent direct DFT.

The per-coefficient complex error envelope is
`64*eps*(log2(N)+1)*L1(input_row) + 64*eps*(1+abs(reference[k]))`.
The first term allows multiple real roundoff operations per butterfly stage;
the second covers the reduced-angle trig and complex multiplication in the
closed form. This conservative engineering bound assumes ordinary few-ulp libm
trigonometry; it is not a formal guarantee over every libm. It is specific to
this float64 FFT contract and does not substitute a universal relative tolerance.
Every coefficient is checked, including DC and near-zero bins. Malformed shapes,
wrong dtypes, non-finite values and out-of-bound coefficients fail.

After `prepare`, run the complete native/SciPy verifier separately per size:

```sh
bench-gpu/scipy-fft/verify-sizes --size smoke
bench-gpu/scipy-fft/verify-sizes --size medium
bench-gpu/scipy-fft/verify-sizes --size large
```

Each command checks all coefficients for the dense permuted ramp, shifted
impulse, constant and single-frequency fixtures. Both real and imaginary
corruption of the final coefficient must be rejected at every size. Generated
inputs, complete CSV outputs and receipts stay under
`target/scipy-fft/correctness/`. Verification process durations are not FFT
benchmark samples. The original five-fixture small direct-DFT verifier remains
available as `bench-gpu/scipy-fft/verify`.

#### Benchmark entry point

`bench-gpu/scipy-fft/benchmark --size smoke|medium|large` interleaves fresh
Faber and SciPy processes, alternating which goes first in each pair. Defaults
are three pairs, three warm windows per process and one workload per window;
`--repetitions` can amortize timer/loop overhead for small inputs. Each process
also reports its first transform separately. Every process's final complete
output is checked against the analytic oracle outside timing. The benchmark
rejects missing/duplicate/invalid timing fields, failed consumption checks,
incorrect coefficients, stale executable/source identities, and power-source
changes or unknown power. It preserves invalid samples rather than dropping
slow or failed results.

The JSON receipt retains all windows, before/after raw `pmset -g batt` output,
AC/battery classifications, process order, per-process peak RSS from macOS
`time -l`, load, inherited priority, exact source/build/dependency identities,
thread environment and native SciPy configuration. AC and battery distributions
are kept separate. Output logs, inputs and generated Markdown reports remain
under `target/scipy-fft/benchmark/`; their compact receipts/reports can be
archived into this scenario's evidence tree after review. There is no pooled
cross-size score. The ratio convention is Faber warm seconds / SciPy warm
seconds, matching `faber perf`; values above one mean Faber is slower.

All collected runs in this implementation session are exploratory. No quiet
host window has been reserved. Worker thread counts and QoS are explicitly
unmeasured, so reports cannot certify a final performance claim. Battery runs
also remain exploratory. A `--quiet-reserved` flag alone does not make an
unqualified receipt final. Each invocation has a bounded budget below five
minutes, and individual processes have their own shorter cap. Process wall
seconds include startup and all serialization and never form the primary ratio.

#### Reviewed implementation milestone

The original small direct-DFT proof and all four analytic fixtures passed on
both native Faber and SciPy at smoke, medium and large sizes. Large means
1,048,576 complex coefficients per competitor per fixture. Every performance-
size fixture also rejects real and imaginary corruption in the final coefficient.
All 32 focused unit tests pass, including full-output parsing, timing corruption,
AC/battery parsing, mixed-power summaries, actual macOS RSS layout, budget failure
reporting and the benchmark process-to-oracle path.

A real one-pair/two-window/ten-repetition wiring benchmark completed with both
process samples valid. Power was AC before and after both processes. The source
was intentionally still dirty during that integration test, and the receipt is
exploratory; it is not the final measurement set. Its full logs and receipt are
`target/scipy-fft/benchmark/wiring-smoke.*`.

The generated nested-list read issue is documented with a minimal reproduction
in [issues/nested-index-clone.md](issues/nested-index-clone.md). Binding the two
output rows once avoids repeated intermediate row copies during serialization.
On the same large correctness workload, native process durations fell from
about 14.6 seconds to 2.1–2.4 seconds, with all coefficients still verified.
These process durations include I/O and are not primary FFT timing evidence.
No compiler/runtime/grammar code or language semantics were changed.


### Implementation closeout and push (2026-11-01)

Current report: [REPORT.md](REPORT.md). Implementation milestone commits were
`53db42154b` (full-batch timing and analytic oracle) and `a138569872`
(power-aware interleaving, reports and complete-output verification); both were
pushed to `origin/spike/perf-scipy-fft` during implementation. The last locked
upstream sync, immediately before closeout gates/measurements, found
`origin/main` unchanged at `b32a6ff4fd4ad9fa20ec86647fcaa1e66d5c314b`.
Compiler and native release artifacts were rebuilt after synchronization, with
source/toolchain/flags/lockfile and executable hashes recorded.

All 32 focused tests and all size/fixture/native/SciPy checks pass. The original
interpreter/native/SciPy smoke and 25 deliberate corruptions also pass.
Final gates: `cargo fmt --all -- --check` PASS (6.055 s); current
`./scripta/test --stage 1` PASS (50.514 s); `--stage 2` FAIL (5.364 s) on two
inherited non-pedantic findings; `--pedantic` FAIL (7.591 s) on the three known
out-of-scope documentation findings. The operator's pedantic exception is
recorded above and applies to those three findings. It does not turn the two
normal stage-2 errors green. No maintained Rust was authored, so additional
touched-Rust Clippy is not applicable. Full suites/release gates were not run.

Normal lint owners/evidence: `crates/faber-leaf/src/clock.rs:58` is
`clippy::empty_line_after_doc_comments` (blank line introduced by
`dfdd437a4b2`); `crates/radix-mir-sexp/src/capability.rs:732` is
`unreachable_patterns` (arm introduced by `eef75f68523`). Both files match the
integrated upstream exactly. Integration/compiler maintainers own the fixes;
this scenario did not edit their paths or weaken a gate.

Three interleaved benchmark sizes completed with 18/18 valid process samples,
15 warm windows per implementation per size, every final output checked, and
AC at all 36 before/after power snapshots. No quiet-host reservation was made;
worker thread/QoS/pool metadata remain unmeasured, so all reports are explicitly
exploratory. The raw distributions include slower medium/large Faber results.
The source tree was clean at all three measurement starts. Compact immutable
receipts/reports and inherited-failure logs are archived in
`evidence/2026-11-01-implementation/`; full inputs and outputs remain in ignored
target paths. No command timed out. No language/compiler/runtime/grammar edits,
release or integration merge were performed; only upstream-to-scenario merges.

**Implementation work: complete for the declared CPU sizes. Phase-complete: no**
until the two inherited non-pedantic errors are resolved. Final performance
qualification also requires reserved-host metadata/reruns. No benchmark ratio
gates success. The final evidence/documentation commit is pushed with the branch.

### First measured hot-path optimization

Sampling a 400-workload large process located the bulk of execution in the
inlined FFT/transform body. Disassembly at the sampled offsets shows repeated
wide checked index arithmetic in the butterfly. The app now uses explicit
wrapping-i64 index cells and reuses one twiddle index for real and imaginary
reads. Its precondition is a positive power-of-two signed-i64 length, hence
N ≤ 2^62; half/base/pos and every index store remain in [0,N], with data indices
below N and twiddle indices below N/2. These cells never actually wrap.
Floating arithmetic and all numeric policies retain their specified semantics.
No planning, allocation or computation was moved outside the timing boundary.
Plain-int aliases at subscripts preserve the interpreter lowering route; a
minimal [wrapping-index lowering issue](issues/wrapping-index-lowering.md)
records the compiler limitation without patching it.

Three alternating same-host before/after process pairs, five windows and three
workloads per window, gave large warm medians 24.328 ms before and 17.556 ms
after: 27.8% less time, 1.386× speedup. Every process's million-coefficient output
passed the independent oracle and all before/after power snapshots report AC.
These are exploratory optimization samples, not final performance claims.
Executable hashes and every sample are in
`evidence/2026-11-01-index-optimization/paired.json`. The trial and final program
have the same arithmetic; the final program additionally uses the int aliases
needed by the interpreter. All four large/medium native fixtures and the
five-fixture interpreter/native/SciPy smoke proof pass. No compiler, runtime,
grammar or language change was authored.

### Packed-real FFT optimization

The second change exploits the declared real-valued input: pack even/odd
samples into a complex vector of length M=N/2, compute that complex FFT, then
reconstruct every one of the N complex coefficients. With A=Y[k],
B=conj(Y[(M-k) mod M]), S=A+B, D=A-B and P=W_N[k]*D, the two outputs are
X[k]=(S-iP)/2 and X[k+M]=(S+iP)/2. The trial had an explicit N=1 identity path; the final size selection below preserves it through the direct path.
Allocation, packing, the half-size FFT and complete reconstruction are all
inside the same timed workload. The twiddle table/planning and all outputs are
unchanged; no work was moved outside timing and no output was omitted.

Three alternating process pairs (5 windows, 3 repetitions) gave 17.377 ms for
the indexed full-complex implementation and 10.877 ms for the packed-real
implementation, a further 37.4% time reduction (1.598×). All six complete
million-coefficient outputs passed the analytic checker; every process power
snapshot reports AC. These are exploratory samples, preserved with executable
hashes in `evidence/2026-11-01-real-optimization/paired.json`.

The final source passes all four large/medium analytic fixtures on native Faber
and SciPy, the original five small direct-DFT fixtures on interpreter/native/
SciPy, and direct-DFT tests for N=1,2,4,8,16 using negative/mixed data on both
interpreter and native. Reproduce the edge checks after `prepare` with:
`PYTHONDONTWRITEBYTECODE=1 target/scipy-fft/venv/bin/python bench-gpu/scipy-fft/verify_edges.py`.
No tolerance, precision, language, compiler, runtime or grammar change was made.


### Final optimization validation

The first two fixes are pushed as `4db78776cc` and `880a30e5c9`.
`df513293c2` preserves the lower-overhead direct complex path for N≤16 after
measuring packing overhead in the smoke dimension. The packed path remains
selected for medium/large. A final upstream merge `ebdacc7687` integrated
`569b9ab67fbaa095af433147569dab876834342c`; compiler/native artifacts were
rebuilt and correctness rerun. The latest results are in [REPORT.md](REPORT.md).

Final clean-tree AC runs: 18/18 processes valid; all 36 power snapshots AC.
Faber warm medians: smoke 0.325 µs, medium 0.187 ms, large 10.671 ms.
Corresponding SciPy medians: 1.562 µs, 0.123 ms, 4.930 ms. All samples are
exploratory; slower results and complete distributions remain archived. No
planning or allocation was moved outside timing to obtain these gains.
All final outputs were checked against the independent analytic oracle.
Edge direct-DFT checks also covered both backends at N=32 and N=64, exercising
the packed branch with mixed data after adding the tiny-transform dispatch.

Latest format check passes (6.226 s), stage 1 passes (47.267 s); normal stage 2
still fails on the same two inherited findings (3.357 s), and strict pedantic
reports the three known outside-scope findings (4.615 s), ignored under the
operator ruling. No allowances or compiler changes were added. No command
timed out. Evidence and exact identities are in
`evidence/2026-11-01-optimized/`. Formal phase status remains incomplete on
normal lint, while these performance fixes are implemented and pushed.

### Check-elision source review

[CHECKS.md](CHECKS.md) inventories all timed checks and classifies compiler facts,
human invariants, required dynamic checks and checks outside timing. Current
range/trapping/list-size features were tested with compiler probes, not assumed
from documentation. The application now uses raw b64 patterns for bit reversal,
a trapping i64 seed cell whose fitting store is proved, and consistently bounded
wrapping counters in packing/reconstruction. It does not replace necessary bounds
checks or use trapping floats/unsafe kernels to change the contract.

All medium/large native/SciPy fixtures, small interpreter/native/SciPy proof,
and native/interpreter direct-DFT edge lengths 1 through 64 pass unchanged.
The reviewed release trial improved the large warm median by approximately 6%
in alternating AC-powered before/after processes, with full output checked each
time; every window and binary hash is in `evidence/2026-11-01-check-review/`.
Probes under `issues/check-elision/` identify remaining compiler proof-precision
and host bounds-proof transport opportunities, without patching the compiler.
A separately labelled parallel pass is now authorized; single-thread evidence
will remain distinct and SciPy worker budgets will match the Faber budgets.

### Parallel secondary pass implementation

Existing `@call` conversations now provide bounded native row-chunk execution,
with a trapping 1…8 worker budget and the main thread counted as a worker.
Worker=1 remains the direct path. SciPy's public FFT receives the same requested
worker budget. New reports label single-thread/parallel passes and never pool
budgets. Full native outputs pass at large size for W=2,4,8, at edge sizes
16,32,64 and uneven/capped batches; W=0 and W=9 reject before timing.
All 34 focused tests pass. Sampling confirms FFT code on multiple OS threads.
[PARALLEL.md](PARALLEL.md) defines the timing/resource contract and records why
f64 CPU kernel lanes/slabs/clusters cannot be silently substituted.


### Check-review and secondary-pass closeout

Normal blockers were fixed upstream in `bb04f79810f4bbd450ec9a1f86850df9eee6cd0a`,
integrated by `82717f6b71`; this branch did not edit their shared files. The final
worker controller keeps its trapping 1…8 fact rather than widening it. All final
primary and secondary receipts name clean source `5dfc19723e`. The comparison
contains 66 valid processes and 132 AC endpoint snapshots; complete outputs
were checked for every process. Earlier controller samples are retained in a
separate evidence subdirectory and are not mixed into the final grid.

Latest required gates: cargo fmt PASS (6.253 s), current stage 1 PASS (49.441 s),
stage 2 PASS (4.331 s), strict pedantic FAIL (7.672 s) only on the three recorded
outside-scope findings, ignored under the operator's explicit instruction.
All 34 focused tests, direct-DFT edge proofs, full-size native/SciPy fixtures,
parallel large outputs, uneven/capped batches and invalid-budget rejection pass.
No maintained Rust was authored, so additional touched-Rust Clippy does not apply.
No full release suite was run and no command timed out.

Scoped application/check-review and native host-task secondary implementation
are complete under the pedantic exception. Final performance qualification is
still open: all measurements are exploratory, and native f64 CPU kernel/lane/
slab/cluster execution is unsupported. Operator review issue:
https://github.com/faberlang/radix/issues/24. [REPORT.md](REPORT.md),
[CHECKS.md](CHECKS.md), and [PARALLEL.md](PARALLEL.md) distinguish these results
and limits. No compiler/runtime/grammar/language edit, unsafe tier, numeric
precision change or tolerance relaxation was authored. All work is committed
and pushed on the scenario branch; no integration merge or release is made.
