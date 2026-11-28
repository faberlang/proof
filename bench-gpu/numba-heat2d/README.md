# 2D heat diffusion against Numba

**Status:** serial and secondary CPU passes verified; release worker/partition scaling measured; normal gates green; literalized 9×13 rank-two private-cluster solve verified after layout-reuse and rank-two planner fixes. Generic size-parameterized `<size R, size C>` kernels still refuse private admission and remain out of scope.
**Assigned branch:** `spike/perf-numba-heat2d`
**Integration ref:** `origin/main`
**Start commit:** `1b0a2636ca5bf268acb6a56d9b3739bbc499e5cd`.

Read [the performance corpus contract](../README.md), the repository agent file
and the Faber skills before implementing this scenario.

## Current one-command entry point

Use the shared runner and strict `perf.toml` manifest for current comparisons:

```sh
faber perf bench-gpu/numba-heat2d --size smoke
faber perf bench-gpu/numba-heat2d --size medium
faber perf bench-gpu/numba-heat2d --size large
```

The former `benchmark.py` runner and its harness tests have been retired; the pinned
Numba baseline worker, `checker.py`, and Faber packages remain. Historical receipts below
retain their original runner commands as provenance, not as current entry points.

## Workload contract

Advance a rectangular integer field for a fixed timestep count using two ping-pong buffers. All outer boundary cells remain zero. Each interior update is floor((north + south + west + east) / 4). Inputs are deterministic nonnegative integers in [0, 255], so no intermediate overflow or division-semantics ambiguity occurs. Return the complete final field and the exact interior sum after every timestep. Include reset and final result materialization consistently on both sides.

The initial sizes and dtype are in `scenario.toml`. A size is an execution
dimension of this one scenario. The manifest is a workload contract; no shared
manifest runner is implemented by this initialization.

## Baseline and correctness

Pin Python, NumPy, Numba and llvmlite. Use a compiled serial fused update/sum as the first baseline, fastmath disabled; add documented parallel settings only with a bounded tuning search.

Independent scalar Python recurrence; compare every cell and every timestep sum exactly. Check rectangular dimensions, fixed boundaries, zero steps and a deliberately corrupted result.

## Performance question

Rank-2 indexing, checked neighbor reads, memory reuse and per-step reduction costs. Read the corresponding kernel-clusters side study without bulk-merging it.

## Initial skeleton assignment

Implement only `bench-gpu/numba-heat2d/**` in the assigned isolated checkout.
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
| Initial skeleton | correctness delivered; outside-scope pedantic waived | Real baseline and Faber outputs, independent full-output smoke verification, corruption rejection, pinned environment, exact commands and clean quality gates |
| Measurement | implemented; AC exploratory runs complete; final quiet-window measurements open | Multiple-process interleaved samples, complete correctness checks, immutable receipts and report |
| Optimization | existing host-lane implementation verified and measured; no language/compiler edits | Profile-backed gaps, scoped improvements and fresh paired measurements after integration |

Record start/sync SHAs, actual commands and elapsed times, pass/fail/unrun gates,
blockers, artifact identity and commit hashes below as work proceeds. Update only
this scenario's status; the coordinator reconciles the top-level inventory.

## Implemented skeleton (2026-11-01)

The package is English-locale Faber. It uses two runtime-shaped `i32` rank-2
buffers, checked bracket neighbor reads, integer floor division and a fused
interior sum. Swapping tensor handles preserves the two backing buffers
(`runtime/rust/src/tensor.rs` stores data in `Arc<Mutex<Vec<T>>>`; generated
Rust clones the handle and shape metadata, not the complete field).

Shared deterministic input: boundary zero; each interior `(r,c)` is
`(17*r + 31*c + 7*r*c + 19) % 256`, using zero-based coordinates. There is no
random generator or mutable seed. The checker uses a coordinate dictionary and
neighbor displacement set, independently of both implementations' buffer loops.
Output is one decimal integer per line: first every timestep's interior sum,
then every final cell in row-major order. Zero steps returns the initial field
and no sums. Dimensions below three and negative/non-numeric steps are refused.

The Numba baseline is serial `njit`, `parallel=False`, `fastmath=False`, with
an int32 C-contiguous field and int64 sums. Allocation/reset and final copies
are present. Verification includes 9×13×3, 9×13×0, 3×5×1 and 5×3×4. It compares
every integer from both the MIR runner and a native generated Rust executable.
It deliberately corrupts a sum/first value and the last boundary cell in each
case and requires rejection; it also checks invalid native CLI arguments.
No output sampling or float tolerance is used.

Run from this checkout's root (each subprocess in verification is bounded):

```sh
cargo build -p faber
bench-gpu/numba-heat2d/baseline/setup.sh
target/heat2d/venv/bin/python bench-gpu/numba-heat2d/verify.py
PATH=/opt/homebrew/bin:$PATH python3 -m unittest discover -s bench-gpu/numba-heat2d -p 'test_*.py'
```

Python is pinned to 3.12.8. The baseline lock contains exact versions and hashes
for NumPy 2.2.6, Numba 0.61.2 and llvmlite 0.44.0. `uv` bootstraps that Python;
the numerical environment is local to `target/heat2d/venv`. Native build staging,
compiler logs and scratch receipts are under root `target/heat2d/`.
Verification explicitly selects this checkout's runtime with
`FABER_RUST_RUNTIME_CRATE`; the initial manual native probe used the compiler's
default embedded runtime cache before that override was added. Verification now
stages a package copy under root target, because package builds ignore
`--out-dir` for their Cargo target tree.

`verify.py` writes `target/heat2d/verification.json` with full outputs, input
hashes, source hashes, compiler/native/generated-source identities, dependency
versions, platform and backend. Committed receipts are immutable snapshots;
rerunning produces a new scratch receipt. There are no timing samples or ratios.
Native debug and interpreted verification establish correctness only. Medium and
large runs, warm/cold timing boundaries, interleaving, quiet-host reservation,
peak memory and performance reports remain the measurement phase's work.
The side study was read, not merged: its center-weighted `/8` recurrence differs
from this scenario's required four-neighbor `/4` recurrence.

### Execution ledger

- Bootstrap retained: `1b0a2636ca5bf268acb6a56d9b3739bbc499e5cd`.
- Branch: `spike/perf-numba-heat2d`; initial sync fetched and merged
  `upstream main`, unchanged at `3ff80d5a91059c20f03d4e0dbb32e5c8860f1233`.
  Git mutation groups use the common Git directory's `performance-writes.lock`
  with bounded exclusive advisory acquisition. No integration branch is updated.
- `cargo build -p faber`: PASS, 202.008 s wall under sibling-build load.
- `cargo fmt --all -- --check`: PASS, 50.871 s.
- Initial `./scripta/test --stage 1`: FAIL, 27.838 s, system Python 3.9 cannot
  evaluate the lock-resolution check's `list[str] | None` annotation. This was
  an invocation/environment error, corrected by the documented Homebrew PATH.
- `PATH=/opt/homebrew/bin:$PATH ./scripta/test --stage 1`: PASS, 149.279 s,
  all 63 workspace members included in its formatter gate.
- `PATH=/opt/homebrew/bin:$PATH ./scripta/test --stage 2`: PASS, 115.032 s,
  compiler-set normal Clippy, 0 errors; this is not the strict pedantic gate.
- Strict pedantic gate and final synchronization: recorded below.
- `PATH=/opt/homebrew/bin:$PATH ./scripta/test --pedantic`: FAIL, 19.530 s,
  three inherited `clippy::doc_markdown` errors: `handroll/src/entropy.rs:50`
  (`SplitMix64`), `radix-abi/src/lib.rs:597` and `:612` (`ORed`). Verified
  these exact lines in `upstream main`. Owner: upstream integration/compiler
  maintainers; edits are outside this scenario's authorized scope. No lint
  allowances or budget changes were introduced. Initial phase remains incomplete.
- `verify.py`: PASS, all four full-output cases on Numba, MIR runner and native
  Rust debug; eight deliberate corruptions rejected; five invalid native CLI
  invocations rejected. Immutable full receipt: `receipts/initial-verification.json`.
  Receipt `source` is the bootstrap HEAD before scenario commit; source hashes
  identify the uncommitted implementation precisely, and `dirty=true` records it.
- Checker unit tests: PASS, 4 tests. Pinned setup script rerun: PASS with hash
  verification. No Rust source was edited, so no additional touched-package
  Clippy coverage beyond the mandated lanes applies.
- Unrun: medium/large dimensions, performance measurements, GPU/parallel tuning,
  full compiler unit/corpus suites and release gates (outside initial slice).

- Implementation commit: `9ca2d6616a` — Add exact heat2d Faber and Numba
  correctness skeleton. Closeout fetch/merge again found integration unchanged
  at `3ff80d5a91059c20f03d4e0dbb32e5c8860f1233`; no merge commit or upstream
  compiler changes. Read the unchanged agent file and live lint ladder again.
- Post-sync `cargo build -p faber --locked`: PASS, 0.453 s. `verify.py`: PASS,
  2.312 s; checker unit tests: PASS, 0.113 s. The closeout source-hashed
  receipt is `receipts/closeout-verification.json`; its `dirty=true` records final verifier/ledger work over the implementation
  commit. Gate identities, actual
  durations and local log hashes are in `receipts/quality.json`.
- Normal Clippy and formatter results remain applicable to the identical Rust
  source after the no-op sync. The unchanged strict pedantic failure was not
  rerun. Stage 1 is rerun after tracking the scenario files; final result below.
- This skeleton emits sums during the solve and serializes cells afterward.
  Before measuring warm execution, define equivalent result materialization and
  reset boundaries for both implementations; these correctness invocations do
  not establish a comparable timing boundary.

- Final tracked-file `PATH=/opt/homebrew/bin:$PATH ./scripta/test --stage 1`:
  PASS, 85.122 s. Final diff inspection and `git diff --check`: PASS.
- Closeout decision: initial skeleton correctness is delivered; initial phase
  is **incomplete** until upstream resolves the three strict pedantic findings
  and the branch syncs/rebuilds/rechecks. No compiler limitation was encountered.

### Integration refresh superseding the earlier closeout

The final scheduled fetch advanced `upstream main` from
`3ff80d5a91059c20f03d4e0dbb32e5c8860f1233` to
`ab27570ff2eba9d2f3f75fc15ea5b4a690b58c47` and merged cleanly as
`f8bce8fd8a22ba4b9c54a7f704102ade0bc88098`. This is an upstream-to-scenario
merge, with bootstrap history retained; no integration branch was updated.
Upstream changed MIR eligibility/default lowering, runner conversions, Metal
queue behavior, runtime-contract code and perf-loop tooling. No scenario-specific
compiler optimization is claimed. Earlier receipts remain immutable historical
evidence and do not certify this new source tip. The agent file and current
stage-2/pedantic definitions were reread after synchronization.

- Post-merge `cargo build -p faber --locked`: PASS, 38.765 s.
- Post-merge `cargo fmt --all -- --check`: PASS, 11.020 s.
- Remaining post-merge checks and final receipt are recorded below.

- Post-merge `PATH=/opt/homebrew/bin:$PATH ./scripta/test --stage 1`: PASS,
  72.06 s, all 63 workspace members formatted cleanly.
- Post-merge `PATH=/opt/homebrew/bin:$PATH ./scripta/test --stage 2`: PASS,
  11.118 s, zero normal Clippy errors.
- Post-merge `verify.py`: PASS, 7.775 s, all four full-output cases across
  Numba/MIR/native Rust, eight corruption rejections and five invalid CLI
  rejections. Checker unit tests rerun: PASS, 4 tests.
- Post-merge `PATH=/opt/homebrew/bin:$PATH ./scripta/test --pedantic`: FAIL,
  9.985 s, exactly the same three inherited `doc_markdown` errors at
  `handroll/src/entropy.rs:50` and `radix-abi/src/lib.rs:597,612`. The lines
  were verified at the new integration ref; ownership remains upstream.
- Current evidence: `receipts/integrated-verification.json` and
  `receipts/integrated-quality.json`, identifying merge source `f8bce8fd8a` and
  integration source `ab27570ff2`. Phase remains incomplete solely on the
  inherited strict pedantic gate. No measurements or release checks were run.

### Operator-requested origin sync (2026-11-01)

Fetched `origin main` and merged `origin/main` at
`6cd3b4c3c2379738bed0b5eb8de6f70e39d556c9` into this scenario branch as
`92fedf056d`. The merge was conflict-free and retained all scenario changes.
This origin synchronization was explicitly requested by the operator; the prior
hub synchronization history remains recorded above. All Git mutations used the
shared advisory lock. Repository instructions were reread after the merge.

- `cargo build -p faber --locked`: PASS, 27.068 s.
- `target/heat2d/venv/bin/python bench-gpu/numba-heat2d/verify.py`: PASS,
  3.451 s. Four full-output cases on Numba, MIR and native Rust; deliberate
  corruption and invalid inputs rejected. Source/artifact identities and full
  results: `receipts/origin-sync-verification.json`, identifying the merge tip.
- `origin/main` is an ancestor of the resulting branch. No scenario source
  changes or conflict resolutions were required.
- Formatting, Stage 1, Stage 2 and strict pedantic were not rerun for this sync.
  Their earlier receipts are historical, not current-tip certification. Current
  phase remains incomplete pending those gates; prior inherited pedantic errors
  have not been reassessed against this new upstream state.

### Continued implementation and operator rulings (2026-11-01)

The operator authorized continued implementation and benchmarking, explicitly
waived pedantic errors outside this scenario, required recording AC/battery
state, requested periodic commits/pushes, and prohibited Faber language changes
without review. These rulings supersede the earlier inherited-pedantic blocker
for this scenario. No lint allowances, compiler changes or language changes are
introduced. Normal development delegation uses Luna at xhigh; the parent owns
review, correctness checks, commits and measurements.

The integration source is now `origin/main`, following the operator's
explicit origin synchronization request. At this phase start it advanced to
`b32a6ff4fd4ad9fa20ec86647fcaa1e66d5c314b` and merged cleanly as `a1e5b2c692`.
Post-sync compiler build passed in 3.402 s. The agent file was reread.

The Faber solve is now a reusable function with allocation, deterministic reset,
all timesteps/sums and complete int64 output materialization inside the timed
boundary. Printing is outside timing. Optional fourth CLI argument `samples`
produces one cold first-call sample plus that many warmed samples; every sample
returns its complete output. Numba has an equivalent serial compiled complete
solve. Warm measurements exclude JIT, process startup, printing and checking.
First-call times remain separate; Numba's first call includes JIT compilation.

`verify.py --all-sizes` passed all six cases: four small edge/smoke cases plus
127×193×12 and 512×512×10. Native Rust and both Numba entry points are checked
against the full independent oracle at every size. MIR is checked on the four
small cases; it is not run for medium/large grids. No sample-only checks.

The compiler now deliberately selects its embedded runtime for worktree builds;
the old `FABER_RUST_RUNTIME_CRATE` setting is ineffective. Current commands use
`XDG_CACHE_HOME=target/heat2d/cache` (absolute in the harness) so embedded runtime
extraction remains under the checkout's ignored target. Receipts identify the
compiler-embedded runtime and actual generated manifest/lock identities.

A native emitter widening defect was found and avoided with explicit `↦ int`:
see `repro/append-i32-to-int.fab`. The program checks but native `Vec<i64>::push`
receives an `i32` tensor element without conversion. This is a compiler defect,
not a language-change request; no compiler changes were made.

Current quality checks:

- `cargo fmt --all -- --check`: PASS, 6.383 s.
- Homebrew PATH `./scripta/test --stage 1`: PASS, 54.811 s (64 members).
- Homebrew PATH `./scripta/test --stage 2`: FAIL, 5.526 s: inherited
  `faber-leaf/src/clock.rs:58` (`empty_line_after_doc_comments`) and
  `radix-mir-sexp/src/capability.rs:732` (`unreachable_patterns`). Both files
  match `origin/main`; upstream integration/compiler owners own the fixes.
- Homebrew PATH `./scripta/test --pedantic`: FAIL, 8.251 s: the same three
  inherited doc-markdown findings in handroll/radix-abi, waived by the operator.
- Correctness at all declared sizes: PASS. Normal-Clippy reds still prevent a
  fully green branch-wide quality claim. Scenario work continues independently.

### Benchmark implementation checkpoint

`a94d06fdea` (reusable complete solves and all-size correctness) was pushed to
`origin/spike/perf-numba-heat2d`. A Luna xhigh development subagent implemented
`benchmark.py` and measurement tests; the parent reviewed the changes, aligned
Numba metadata with the actual one-thread worker environment, and ensured prior
results are released outside the timed boundary on both sides.

The release build passed in 12.640 s. The first smoke benchmark passed in
3.519 s: three fresh processes per engine, three warmed samples per process,
with a separate cold first call. All 24 complete outputs were checked. All power
snapshots reported **AC**. This first run is exploratory: no quiet-host window
was reserved. No conclusion about general language speed is drawn from it.

Commands now available from the checkout root:

```sh
target/heat2d/venv/bin/python bench-gpu/numba-heat2d/verify.py --all-sizes
faber perf bench-gpu/numba-heat2d --size smoke
faber perf bench-gpu/numba-heat2d --size medium
faber perf bench-gpu/numba-heat2d --size large
PATH=/opt/homebrew/bin:$PATH python3 -m unittest discover -s bench-gpu/numba-heat2d -p 'test_*.py'
```

The retired benchmark used the pinned interpreter even when launched by another Python.
Each size runs 3 fresh processes per engine and 3 warm samples by default,
alternating Faber/Numba and Numba/Faber process order. The complete output of
**every cold and warm call** is independently checked after timing. Receipts
retain every duration, process peak RSS, raw AC/battery state before/after each
process, load averages, priority, dependencies, Rust toolchain/environment,
source/artifact hashes and the generated runtime dependency identity. Cold
first-call time includes Numba JIT but excludes process startup/import; it is
reported separately and never folded into the warm ratio. Whole-process peak
RSS includes imports/JIT; it is not described as warm-only memory.

Receipts and reports are generated under unique `target/heat2d/benchmark-*`
directories. Failed attempts retain their partial receipt and failure reason.
Unknown/battery/changed power is explicitly labelled. A zero/negative timing,
missing sample, malformed output, corrupt cell/sum, invalid RSS, incomplete
process pair or mismatched sample count is rejected. Timeout cleanup terminates
the entire worker process group. Eleven focused tests pass, including corruption
at every position in every sample and timeout escalation.

### First scalar measurements and profile

The first AC-only exploratory receipts are preserved in
`receipts/scalar-first-measurements/` (every raw duration, full-output check count,
input/output hashes, environment, power snapshots and generated-artifact identity).
Smoke was measured before the harness commit with source hashes and dirty state
recorded; medium and large were measured on clean `8c4edb2764`.

| Size | Faber warm median ms | Numba warm median ms | Faber/Numba |
| --- | ---: | ---: | ---: |
| smoke | 0.012042 | 0.001000 | 12.042× |
| medium | 10.933958 | 0.091208 | 119.879× |
| large | 86.398833 | 0.823917 | 104.864× |

Each row has nine warm samples per competitor across three fresh processes;
cold/JIT times remain separate. All recorded power snapshots were AC. There was
no reserved quiet-host window, so these are exploratory same-host observations,
not final performance claims or an overall language score. The ratios compare
complete warm solve times, not cold startup or printing.

A one-second `/usr/bin/sample` profile at a 10 ms interval is retained beside
the receipts. It sampled the native large-grid driver with 40 repetitions and
stdout directed to `/dev/null`. The sampled solve stacks include repeated
`Tensor::index_get` and `pthread_mutex_lock/unlock`. Of 89 whole-process samples,
61 were in **untimed printing**, and only 28 in solve call stacks. Therefore it
cannot establish a timed-solve percentage spent locking. Source inspection
confirms scalar rank-two accesses use locked element reads; a separate
application-only candidate will test the existing kernel/TensorLoopAccess path.
No runtime, compiler or language changes are authorized or included.

### Existing host-lane optimization candidate

A second application package, `faber-lanes/`, uses existing host lane iteration
and tensor sum intrinsics. It has the same values, dtype, boundary conditions,
per-step sums, complete result and allocation/reset/materialization boundary.
It computes stencil updates and sums in **two passes** per step, while Numba and
the original scalar Faber implementation fuse update and sum. This permitted
schedule difference is explicit. It is a single-thread native Rust experiment,
not Metal/CUDA execution and not a language or compiler change.

The initial `@kernel` formulation did not emit bulk access in this experiment.
Using ordinary host lane functions with the same existing lane-loop syntax
emitted `TensorLoopAccess::try_with_destination` for initialization and
`TensorLoopAccess::try_with` for stencil updates, including checked neighbor
reads and the normal fallback. The parent independently inspected this output.
The candidate passed all six full-output oracle cases, including medium/large,
zero steps, odd/even timestep counts and rectangular boundary cases. No MIR run
is claimed for the lane candidate. The scalar remains available unchanged as a
measured reference.

```sh
target/heat2d/venv/bin/python bench-gpu/numba-heat2d/verify.py --all-sizes --variant lanes
faber perf bench-gpu/numba-heat2d --variant lanes --size large
```

Both verification and `faber perf` accept `--variant scalar` (default) or `lanes`.
The harness records the chosen schedule, package, executable and generated
source identities. Existing scalar receipts remain immutable. The candidate's
performance is unclaimed until fresh full-output-checked measurements below.


### Current closeout (supersedes earlier pending markers)

Read [REPORT.md](REPORT.md) for the current comparison and reproduction commands.
`8c4edb2764` (benchmark harness) and `3ed77e58a7` (host-lane formulation plus
scalar evidence) were pushed after `a94d06fdea`. The pre-measurement fetch/merge
of `origin/main` found no new commits; the selected upstream remains
`b32a6ff4fd4ad9fa20ec86647fcaa1e66d5c314b`. All final measurements used clean
source `3ed77e58a7078f30acec581a73f0e88b721d307f`. Final evidence/status changes
are documentation and receipts only; numerical and harness code is unchanged.

Both variants passed six independent full-output correctness cases on that
source. The final build passed in 0.255 s; scalar correctness took 7.289 s;
lane correctness took 4.749 s. Eleven focused checker/measurement tests passed.
The native widening reproduction separately failed as expected with rustc
E0308 in 5.810 s; this compiler defect was avoided, not hidden or patched.

All six final benchmark runs passed (scalar/lanes × smoke/medium/large).
Each checked 24 complete outputs, for 144 checked outputs total. Every recorded
power snapshot reported **AC**. Runs were sequential, not concurrent. Complete
raw receipts and human-readable reports are in
`receipts/measurement-2026-11-01/`, including cold/JIT distributions, every warm
sample, whole-process memory, environment, power/load and artifact identities.
All are exploratory because a quiet-host window was not reserved.

Large-grid warm medians: scalar Faber 83.906666 ms; lane Faber 14.014500 ms;
Numba paired with lanes 0.813542 ms. This is a 5.987× reduction in Faber time
between the adjacent variant batches; lane Faber remains 17.227× Numba's time.
The report preserves the slower scalar results and all other dimensions. No
cross-host, cold/warm or overall language score is claimed.

Final separate quality gates on the integrated source:

- `cargo fmt --all -- --check`: PASS, 5.647 s.
- Homebrew PATH `./scripta/test --stage 1`: PASS, 47.287 s, 64 members.
- Homebrew PATH `./scripta/test --stage 2`: FAIL, 3.349 s, the same two inherited
  normal-Clippy findings (`faber-leaf/src/clock.rs:58` doc-comment spacing and
  `radix-mir-sexp/src/capability.rs:732` unreachable pattern).
- Homebrew PATH `./scripta/test --pedantic`: FAIL, 4.980 s, the same three
  inherited doc-markdown errors, explicitly waived by the operator.
- Full source diff inspection and `git diff --check`: PASS. No Rust source,
  language, compiler, runtime, grammar, shared Cargo or shared performance files
  were edited by this scenario. Generated Rust still has inherited Norma time
  helper warnings; no allowances were added and no generated code was patched.

Scenario implementation is delivered. Branch-wide phase quality is still
incomplete **because of the inherited normal Clippy errors**, not because of
waived pedantic errors. Upstream integration/compiler maintainers own those
normal-lint fixes. Final quiet AC measurements, GPU/parallel work, additional
compiler optimization and full compiler/release suites remain unrun and are
not claimed. No language-change proposal was needed for this improvement.

### Remaining-gap investigation (2026-11-01)

The operator requested further application-only optimization of the remaining
17× gap using existing Faber features, Luna xhigh development, continued full
correctness checks and periodic commits/pushes. Any needed language change must
be raised for review, not implemented. Write scope remains this scenario only.

The phase-start fetch of `origin/main` was a no-op at
`b32a6ff4fd4ad9fa20ec86647fcaa1e66d5c314b`; start source is `c13734f11c`.
The laptop reported AC power (99%, finishing charge). Independent Luna xhigh
slices implement a flat-list candidate, a diagnostic phase probe and harness
variant routing. The parent reviews emitted code and owns measurements/commits.

`faber-flat/` retains the `i32` field, two ping-pong buffers, exact deterministic
inputs, boundary zeros and all required outputs, but uses flat row-major
`list<i32>` buffers with fused update/sum. Step parity avoids whole-list copies.
An intermediate `i32` neighbor-sum store is safe by induction: cells remain
0..255 and each neighbor sum lies in 0..1020. No overflow policy is weakened.
Generated native Rust uses Vec buffers and checked list reads, with exact
integer index arithmetic; `/4` still emits the existing exact division helper.

After parent review removed an unnecessary initialization conversion fallback,
the current source was rebuilt and `verify.py --all-sizes --variant flat`
passed all six independent full-output cases, corruption rejection and invalid
CLI checks. No MIR coverage is claimed for this candidate. Benchmark and verify
now route `scalar`, `lanes` and `flat` explicitly, each with separate staged
packages/receipts. The harness also bounds child waits to the remaining
collection budget, including cleanup grace. Primary timing boundaries and the
Numba baseline are unchanged.

### Profile-guided arithmetic refinement

The diagnostic-only package `profiling/` repeats complete host-lane solves but
prints only the last result. Per-phase timers and an out-of-timer checksum
prevent untimed cell printing from dominating the profile. The parent checked
the complete large result and repeated checksum against the reference. A 200-
repeat AC diagnostic measured approximately 3.98% initialization/allocation,
74.57% stencil advance, 7.50% reduction and 13.95% materialization within the
instrumented phases. This is not a primary benchmark; timer bookkeeping, the
checksum and one final retention clone are documented separately. The native
sample shows the actual bulk-access advance closure in the hot stack, not the
old per-element tensor-locking fallback. Raw data and source/artifact hashes:
`receipts/gap-investigation/lanes-phase-diagnostic.json` and the adjacent sample.

Bounded, fully output-checked AC large-grid experiments:

| Application formulation | Faber median ms | Paired Numba median ms | Faber/Numba |
| --- | ---: | ---: | ---: |
| Flat `i32` neighbor temporary, `/4` | 6.927167 | 0.806209 | 8.592× |
| Flat `i32` neighbor temporary, numeric `⇒2` | 6.022167 | 0.800833 | 7.520× |
| Flat `i64` neighbor temporary, numeric `⇒2` | 4.653667 | 0.827625 | 5.623× |
| Rolling-index loop, otherwise same wide temporary | 4.738041 | 0.806750 | 5.873× |

All experiments passed six full-output oracle cases before measurement. Each
paired run checked all 24 cold/warm outputs on AC; source snapshots/hashes and
all samples remain in `receipts/gap-investigation/`. These are sequential,
exploratory screens, not a reserved quiet-host final comparison. The rolling
loop showed no improvement and added complexity, so it was rejected. Its source
and receipt remain available; the simple range-loop source was restored exactly
to the verified wide-temporary snapshot.

Numeric right shift is an existing Faber operation defined as floor division by
2^n (`grammar/EBNF.md`, numeric shift rule; corpus numeric-shift exempla). Thus
`neighbors ⇒ 2` preserves the required floor(`/4`) result. An `i64` temporary
holds the sum of four arbitrary `i32` values in `[-2^33, 2^33−4]`; shifting by two
then fits exactly in `i32`. The field still uses `i32` and all original overflow
policies remain intact. Generated Rust replaces exact division with exact shift
and removes the unnecessary narrower intermediate store. No language/compiler
change is needed for these improvements, and none was authored.


### Optimized-flat final closeout

`9bd6d6c246` (flat-list candidate and variant routing) and `9b9d692ad6` (selected
arithmetic refinement, diagnostic probe and retained experiments) were committed
and pushed during development. The pre-closeout fetch advanced origin from
`b32a6ff4fd4ad9fa20ec86647fcaa1e66d5c314b` to
`569b9ab67fbaa095af433147569dab876834342c`, merged cleanly as
`a27a43f6f52a2d147ffba1e9fe8d84c8533c585f`. The upstream changes concern C
code generation and locale diagnostics. They were integrated, not authored by
this scenario. The repository guidance was reread after the sync.

On that integrated source, `cargo build -p faber --locked` passed in 24.551 s.
All three variants passed all six full-output correctness cases: scalar proof
7.209 s, lanes proof 4.833 s, flat proof 7.600 s. Twelve focused checker/harness
tests passed (unit command 0.148 s). No lane/flat MIR execution is claimed.

All final measurements used clean `a27a43f6f5` and the freshly rebuilt compiler.
Six paired runs (lanes/flat × smoke/medium/large) passed, checking all 144 cold
and warm outputs. Every recorded power snapshot was **AC**. Complete receipts
and reports are under `receipts/gap-final-2026-11-01/`. Each engine/row has nine
warm samples across three fresh processes; cold/JIT times remain separate.

Large-grid results: prior lanes 18.677542 ms vs its paired Numba 1.031750 ms
(18.103×); optimized flat 5.028625 ms vs its paired Numba 0.921292 ms (5.458×).
Baseline times varied between adjacent batches. These remain exploratory
sequential-window results, not a controlled causal app-speedup claim or a
reserved quiet-host final performance claim. The previous reports and rejected
experiment are retained. See [REPORT.md](REPORT.md) for all sizes and usage.

Final independent quality gates:

- `cargo fmt --all -- --check`: PASS, 6.289 s.
- Homebrew PATH `./scripta/test --stage 1`: PASS, 53.870 s (64 members).
- Homebrew PATH `./scripta/test --stage 2`: FAIL, 4.138 s, the same inherited
  `faber-leaf/src/clock.rs:58` doc-comment spacing and
  `radix-mir-sexp/src/capability.rs:732` unreachable pattern.
- Homebrew PATH `./scripta/test --pedantic`: FAIL, 5.393 s, the same three
  outside-scope doc-markdown errors, waived by the operator.
- Parent source/generated-code review, full input/output digest agreement
  between paired variants and `git diff --check`: PASS.

No numerical/harness code changes follow the measured source; final changes
record documentation, status and immutable evidence. The implementation is
complete. Branch-wide phase quality remains incomplete solely on inherited
normal Clippy errors, owned by upstream integration/compiler maintainers.
Outside-scope pedantic errors are not a blocker under the operator's ruling.
No language, compiler, runtime, grammar or shared performance changes were
authored. Existing features sufficed, so no language-change issue was needed.
GPU/parallel work, full compiler/corpus/release suites and reserved quiet-host
final measurements remain unrun and unclaimed.

### Production-path discovery (2026-11-01)

The operator asked to keep drilling toward production performance. Phase start
`c715ff9973` fetched `origin/main` with no changes (upstream
`569b9ab67fbaa095af433147569dab876834342c`). All application development uses
Luna xhigh; parent review and exact full-output verification remain mandatory.
The laptop reported AC at phase start.

Direct inspection found Numba's update IR has four-wide i32 loads and i64
vector reductions. The current flat native `advance` disassembly has no vector
register instructions and 25 conditional-branch instructions across its body,
including failure paths; that static count is not a dynamic hot-branch count.
This motivates existing-feature experiments rather than changing semantics.

Three new candidates preserve the same field dtype, two persistent buffers,
input generator, exact output and complete-solve timed boundary:

- `windows`: borrowed source field, three copied row slices per interior row,
  fused update/sum. Slice failures panic explicitly; no manufactured fallback.
- `vector`: four adjacent outputs with independent exact sum lanes and scalar
  tails. Explicit fixed vectors compiled as arrays without native SIMD in the
  inspected experiment; the retained candidate is honestly labelled unrolled.
- `bulk`: existing flat arithmetic with explicit int64 list widening and
  `extend` for final result construction. Extra conversions/copies count in time.

All three passed eight independent full-output cases, including exact groups
of four/eight interior columns and tail cases, zero steps and both buffer
parities. A separate `profiling-flat/` diagnostic preserves the winning flat
arithmetic while separating initialization, fused update/sum and materialization
and suppressing repeated untimed printing. It is not a primary benchmark.
No language, compiler or runtime edits were authored. Benchmarks follow only
after every development build has stopped.


### Production-path checkpoint and next scope decision

`f6032a84e6` was committed/pushed before measurements. The post-experiment origin
fetch/merge was a no-op at `569b9ab67f`. All development builds were stopped
before each measurement batch; AC state is captured before/after each process.
The latest [REPORT.md](REPORT.md) records every candidate and rejected result.

Large generic screens (Faber / its paired Numba warm median): flat 4.336750 /
0.789750 ms; windows 4.753958 / 0.801917 ms; four-output unrolled 5.969000 /
0.809167 ms; bulk output 4.165000 / 0.808792 ms. The best observed ratio is
5.150×; production parity is **not** achieved. A separate host-native CPU build
with 20 warm samples per engine measured 4.184459 / 0.806125 ms (5.191×), so
CPU flags were not retained as an improvement. All timed outputs passed full
oracle checking, and all power snapshots reported AC. These remain exploratory
runs, not a reserved quiet-host final measurement or an overall language score.

The flat phase diagnostic checked the last complete large output and repeated
checksum, and sampled the actual solve rather than repeated printing. Phase
shares were 83.80% fused update/sum, 9.17% initialization and 7.03% materialization.
Numba IR has SIMD operations; the selected Faber advance remains scalar even
with native CPU flags. Static branch counts include error paths and are not
asserted as dynamic event percentages. Evidence, exact flags, source/native
hashes, baseline configuration, profiles and all distributions are preserved in
`receipts/production-discovery/`.

Final checks: flat expanded eight-case proof PASS (3.994 s); twelve focused tests
PASS (0.058 s); formatting PASS (5.954 s); Stage 1 PASS (48.181 s). Stage 2 FAIL
(3.660 s), with the same inherited doc-comment spacing/unreachable-pattern errors
in faber-leaf and radix-mir-sexp. Pedantic FAIL (5.068 s), with the same outside-
scope errors waived by the operator. No allowances or policies were weakened.
All new candidates separately passed eight full-output cases. No MIR coverage
is claimed for them. The normal inherited lint errors keep branch-wide phase
quality incomplete; they do not invalidate the measured scenario outputs.

The next concrete hypothesis is a compiler-only slice-ABI/vectorization
experiment, specified in [BACKEND_EXPERIMENT.md](BACKEND_EXPERIMENT.md). It has
not been implemented: the original assignment restricts writes to this scenario
and excludes shared compiler changes. Authorizing writes to the native Rust
emitter and focused tests is the next scope decision. Existing language semantics
remain mandatory; no needed language change has been established or authored.

### Secondary parallel pass (2026-11-01)

The operator requested parallel execution as a secondary benchmark focus,
including lanes, row/slab partitions and clusters. The serial AOT comparison
remains unchanged. New scenario-only work uses Luna xhigh development and
parent review, full-output correctness and sequential measurements.

The phase-start origin sync integrated `bb04f79810` (upstream normal-lint fixes
and lane-copy tests). A genuine release-mode Faber CLI was built in two bounded
stages: foundation 15.278 s, product 68.815 s. CPU-device kernels execute inside
this binary; using only release generated Rust would not prove that executor
was optimized. No separate compiler tree or debug performance binary is used.

`faber-parallel/` expresses the exact four-neighbor heat recurrence with real
`@kernel` rank-two lanes, i32 fields and i64 per-step reductions. Twelve complete
oracle cases passed at both one and four CPU workers, with two logical
partitions, using the release CLI. A 33×41 runtime receipt shows update workgroups
scheduled across the partitions and correct field/sum readback. The matching
new Numba baseline uses row-level prange with deterministic int64 row totals.
It passed all declared sizes plus edge cases at one and four threads.

Execution identity is explicit: direct CPU device sessions and current private/
process cluster workers execute device-form MIR through CpuLaneEngine. The word
'native worker' describes its ABI/process, not machine-code kernel compilation.
These real parallel routes are reported separately from serial generated Rust.
The initial large CPU4 preflight completed two exact solves in about 6.86 s;
this is feasibility evidence, not a production-native performance claim.

The bounded secondary grid is worker budgets 1/2/4/8 at one partition, then
partitions 2/4 at fixed four workers. Logical partitions do not multiply threads.
An additional same-host private cluster smoke will verify admission separately;
no physical multi-host execution is inferred. Priority fairness is being made
explicit: Faber's CPU workers use Utility QoS, and Numba's actual compute threads
will be set/observed outside timing rather than relying on inheritance.

### Parallel matrix results and private-layout discovery

`1efc1e9aad` (CPU kernels/Numba baseline) and `4980feae87` (driver, verified
Numba worker QoS and cluster probe) were committed and pushed during the work.
The release CPU-MIR pass completed the full six-cell large-grid matrix with
all 72 complete outputs checked. Medium and smoke at 4 workers/2 partitions
checked another 24. Every captured power state was AC. Numba actual worker
counts and Utility QoS were verified per pthread; separate Faber runtime
receipts verify worker counts, partition ranges and Utility on every worker.

The best tested direct CPU configuration was 4 workers/1 partition: about
2.42 s versus 6.21 s at one worker (2.57× relative throughput). Eight workers
and extra partitions were slower in these exploratory windows. This execution
route interprets device MIR inside the release CLI, so its seconds-scale times
are not combined with serial release-AOT milliseconds or a general language
score. Per-row Numba parallel comparisons and distributions are retained.

The optional flattened private probe now has a valid static-shape form. Release
checks and direct CPU 9×13 outputs pass at 0/3/4 steps. Private initialization
also passes, with 59/58 lanes completed across both endpoints. The three-step
private run is refused with `logical buffer is reused with incompatible private
layout facts`; the four-step private run was not attempted. Generic failed
prototypes are retained separately. No full cluster solve or timing pass is
claimed. All results and limitations are in PARALLEL_REPORT.md and the
parallel-secondary receipt directory. Physical multi-host and GPU runs remain
outside this secondary pass.


### Secondary pass closeout

The six large-grid resource cells and two medium/smoke cells completed 96 exact
cold/warm output comparisons. Separate release edge and runtime-budget probes
passed; actual CPU worker counts, partition ranges and Utility classes were
checked. The primary serial AOT report and its measurements were not changed.
All release builds and measured executors remain identified independently.

Final `python3 -m unittest discover -s bench-gpu/numba-heat2d -p 'test_*.py'`
passed 20 tests (0.069 s). Formatting passed (5.568 s); Stage 1 passed (47.644 s);
Stage 2 passed (5.869 s). The upstream merge fixed the prior two normal Clippy
errors. Strict pedantic remains red (5.006 s) only on the same three inherited
handroll/radix-abi doc-markdown errors, covered by the operator's waiver. No
allowances, numeric policies or tests were weakened. Full compiler/corpus suites
and release gates were not run for this scenario-only secondary addition.

The direct secondary CPU pass is delivered. The historical private-cluster
limitation below is superseded for the literalized 9×13 rank-two scenario by
the layout-reuse fix and rank-two planner. The fixed-shape package
[`faber-parallel-rank2-9x13/`](faber-parallel-rank2-9x13/) passes private
runs for 0, 3, and 4 steps on two partitions/four threads; the committed
receipts are in [`receipts/private-rank2-layout-reuse/`](receipts/private-rank2-layout-reuse/).
The private results match the direct CPU route byte-for-byte, as recorded in
the promotion receipt at
`docs/audits/2026-11-05-rank-two-planner/RECEIPT.md`.

This is a literal-shape proof only. The generic `faber-parallel` package
continues to refuse private admission because `<size R, size C>` kernel facts
are not yet proven by the private planner; that residual is explicitly not
changed here. Physical multi-host, socket-worker transport and GPU performance
remain unrun. The older refused-layout receipts above are retained as
historical evidence, not as the current status. No compiler, runtime, grammar
or language changes were authored in this scenario follow-up.
