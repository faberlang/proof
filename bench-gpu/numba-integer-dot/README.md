# Exact integer dot products against Numba

**Status:** paused at operator request — secondary parallel refresh checkpoint saved; see [parallel/PAUSED.md](parallel/PAUSED.md).
**Assigned branch:** `spike/perf-numba-integer-dot`
**Integration ref:** `upstream main`
**Start commit:** `1b0a2636ca5bf268acb6a56d9b3739bbc499e5cd`.

Read [the performance corpus contract](../README.md), the repository agent file
and the Faber skills before implementing this scenario.

## Workload contract

Compute one exact dot product for each row of A against vector b. A has shape [batch, length]; rows are distinct deterministic inputs. Return all batch results as exact integers. Values are bounded by 1000 in magnitude; select fixtures whose products and complete sums fit int64, while retaining Faber store-boundary semantics. Distinct rows prevent reusing one dot result for every repetition. The Numba baseline uses a natural compiled fused loop with fastmath disabled. Faber may need two passes; disclose that limitation instead of modifying the baseline.

The initial sizes and dtype are in `scenario.toml`. A size is an execution
dimension of this one scenario. The manifest is a workload contract; no shared
manifest runner is implemented by this initialization.

## Baseline and correctness

Pin Python, NumPy, Numba and llvmlite. Start with one actual compute thread; record compilation separately and any later parallel tuning.

Independent arbitrary-precision Python sums for every output, including the largest declared size. Exercise signs, zeros, odd lengths and a deliberately corrupted result.

## Performance question

Reduction overhead, intermediate materialization, fusion limits and vectorization. Inspect the kernel-clusters side study as historical evidence; do not import its compiler patches.

## Initial skeleton assignment (historical scope)

Implement only `bench-gpu/numba-integer-dot/**` in the assigned isolated checkout.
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
| Initial skeleton | complete; unrelated pedantic waived by operator | Real baseline and Faber outputs, independent full-output smoke verification, corruption rejection, pinned environment, exact commands and clean quality gates |
| Measurement | active; exploratory runs only | Multiple-process interleaved samples, complete correctness checks, immutable receipts and report |
| Optimization | planned | Profile-backed gaps, scoped improvements and fresh paired measurements after integration |

Record start/sync SHAs, actual commands and elapsed times, pass/fail/unrun gates,
blockers, artifact identity and commit hashes below as work proceeds. Update only
this scenario's status; the coordinator reconciles the top-level inventory.

## Implemented skeleton and commands

From this checkout's root, create the baseline environment and verify smoke:

```sh
PATH=/opt/homebrew/bin:$PATH python3 bench-gpu/numba-integer-dot/verify --setup
# Subsequent runs use the pinned interpreter directly:
target/performance/numba-integer-dot/venv/bin/python bench-gpu/numba-integer-dot/verify
```

Build this checkout's production compiler first with `cargo build --release -p faber`. The quality
helper captures a bounded build with `python3 bench-gpu/numba-integer-dot/quality build`.
The `verify` launcher needs Python 3.11+; the baseline is exactly CPython 3.12.12,
NumPy 2.2.6, Numba 0.61.2 and llvmlite 0.44.0. `uv pip sync --require-hashes`
uses the committed fully pinned `baseline/requirements.lock`. Regenerate it with
the command recorded in its header. No dependency or build cache is committed.

The shared input is ASCII decimal integers, one per line: batch, length, all b
values, then A in row-major order. Formula version 1 uses seed/offset 17:
`b[i] = (73*i+17)%2001-1000`, `A[r,i] = (97*i+211*r+17)%2001-1000`.
Set `b[0]=0`, `A[0,0]=-1000`, and `A[0,length-1]=1000`. All rows are distinct.
Smoke is four rows of odd length 33, exercising signs, zero and both input bounds.
Every product is at most 1,000,000 in magnitude. Even the large sum of absolute
products is bounded by 131,072,000,000, so every intermediate fits int64.
There is no cross-language overflow or store-policy difference in this fixture.

The current primary backend is the existing optimized **Rust** target. `verify`
and `benchmark.py` build its prepared native artifact through `build-rust`,
copying package source and all generated output under this checkout's ignored `target/`. `--backend clif-jit` is an explicit comparison route;
`verify --backend runner` supplies an interpreted cross-check. All use the same
English-locale int32-list package and fused int64 accumulation.
Numba uses contiguous int32 arrays and a serial fused `njit` function, with
fastmath disabled. No language/compiler/runtime changes are made.

`check.py` uses arbitrary-precision Python sums for every result. `verify`
checks all rows and rejects changed, missing, reversed and malformed results.
`--size smoke|medium|large` selects the declared size; all three now pass native
correctness checks. Shared inputs, environments and raw outputs stay in ignored
`target/performance/numba-integer-dot/`.

Run one bounded measurement size at a time from the checkout root:

```sh
faber perf bench-gpu/numba-integer-dot --size smoke
# Medium/large variants use the same manifest interface.
PYTHONDONTWRITEBYTECODE=1 target/performance/numba-integer-dot/venv/bin/python -m unittest discover -s bench-gpu/numba-integer-dot -p '*_test.py'
```

The custom measurement protocol described in the historical ledger below has
been retired as a command-line runner. The current release-package smoke path is
`faber perf`, configured in `perf.toml`, with the existing Numba worker adapted to
normalized output and the existing exact `check.py` oracle. It performs fresh
interleaved processes, checks every output, and reports host/load JSONL when
requested; it does not recreate the former cold-start, RSS, and power receipt
schema. Old benchmark receipts and report text are historical provenance only.

Each competitor gets three warm processes and seven warm windows by default,
plus a separate zero-window startup process for each warm process.
The order alternates Faber/Numba then Numba/Faber across process pairs.
Every process reads the same shared fixture, compiles/warms up, then times each
complete row-dot function call including new output allocation. Input parsing,
compilation, warmup, printing, deallocation of the previous output and full-output
checking are outside warm intervals. Numba includes its normal Python dispatcher;
Faber calls from compiled Faber. No BLAS dot or device transfer is involved.
Every warmup and timed vector must match the independent oracle completely.

First-result latency uses a separate zero-window process: wall time from launch
to the consumer receiving its one complete serialized output vector. It includes
imports/JIT, parsing, computation and serialization. Process-total time covers
that startup plus all warm windows. They are never mixed into a warm ratio.
Numba compilation seconds and configuration are also recorded independently.
Rust produces a prepared executable whose hash and generated Rust/build receipt
are retained; CLIF is JIT-only. Rust startup excludes its separately recorded
AOT build, while CLIF/Numba startup includes their JIT work. No cold-start ratio
is inferred across those different preparation boundaries. Peak RSS includes startup and input parsing.

Every competitor process records **AC/battery/unknown**, raw `pmset` output,
charge state, load averages, CPU model/count, OS, thermal status, process count,
priority and inherited QoS limitation before and after execution. Thread pool
caps are one; both compute loops are serial. Unknown power, missing memory,
invalid timings, wrong outputs, failed processes and timeouts invalidate ratios.
Battery, a power transition or shared load is disclosed. All runs are explicitly
**exploratory** because this session does not reserve a quiet host window.
No final performance claims are made, even on AC. All samples and slow results
are retained. Reports show min/median/max and a same-host exploratory warm ratio.
Timing/metadata rejection tests include battery, unknown power, corrupt complete
outputs, missing samples, nonpositive times and incomplete process sets.

The runner writes immutable timestamped directories under `target/.../benchmarks/`
with full stdout/stderr, resource usage, dependency evidence, `receipt.json` and
`report.md`. It caps each child at 120 seconds and the run budget at 240 seconds.
There is no tuning search or silent change to workload sizes. Final quiet-host
measurement and profile-driven optimization are separate future work.

Quality commands (each captures exact elapsed time and complete log in target):

```sh
python3 bench-gpu/numba-integer-dot/quality format
python3 bench-gpu/numba-integer-dot/quality stage1
python3 bench-gpu/numba-integer-dot/quality stage2
python3 bench-gpu/numba-integer-dot/quality pedantic
```

The helper kills the entire command process group on timeout. No Rust was
changed, so the extra touched-Rust strict Clippy requirement is not applicable.

## Execution ledger — 2026-11-01

- Branch `spike/perf-numba-integer-dot`; bootstrap retained at
  `1b0a2636ca5bf268acb6a56d9b3739bbc499e5cd`.
- Start sync: `git fetch origin main`, `git merge --no-edit upstream main`:
  already current; upstream `3ff80d5a91059c20f03d4e0dbb32e5c8860f1233`, no merge
  commit. Mutations serialized through the common Git directory's
  `performance-writes.lock`, acquired with Python `fcntl.flock` and a 60s bound.
- Cold `cargo build -p faber`: PASS, 203.843s (280s cap); log
  `target/integer-dot-build.log`. Compiler SHA256 and exact source identities
  are recorded in the correctness receipt.
- `uv venv --python 3.12.12 .../venv`: PASS, 0.022s;
  `uv pip sync --python .../venv/bin/python --require-hashes .../requirements.lock`:
  PASS, 0.237s. Hash lock generation also passed.
- First standalone `cargo fmt --all -- --check`: PASS, 37.307s.
- First `./scripta/test --stage 1`: TIMEOUT at 90.014s; log
  `target/performance/numba-integer-dot/stage1.log`. Last active test was
  `CheckNoKeyMaterial.test_untracked_key_file_is_not_flagged`. This is an
  inherited gate-duration finding, not a pass. Original timeout killed only the
  parent; descendants exited subsequently. The quality helper now bounds whole
  process groups. Stage-1 investigation and current closeout results follow below.
- Initial verification attempts used the wrong generic `read_file<list<string>>`
  API and failed during I/O/conversion. Replacing it with the dedicated
  `fs.read_lines` API and explicitly selecting `--device interpreter` resolved the probe.
  No compiler change was needed. A separate ad hoc checker invocation on system
  Python 3.9 failed (`zip(strict=...)`); the documented pinned interpreter works.
- Smoke correctness: PASS, all four exact results
  `[1016520, -791608, -2585684, -3873507]`; Faber and Numba output SHA256
  `0eae535b33976718e493d7705591f532ffe0f02981d55396c1d57fcb35fd25b1`.
  Changed/missing/reordered/malformed outputs all rejected. Initial full verify
  subprocess times: Numba 1.447s, Faber check 2.090s, Faber runner 2.470s.

### Closeout checks and inherited blocker

Closeout sync after implementation commit `e8910516c7`: `git fetch origin main`
and `git merge --no-edit upstream main` again reported already current at
`3ff80d5a91059c20f03d4e0dbb32e5c8860f1233`. No new compiler/runtime changes arrived,
so the compiler artifact remains the fresh build of this same integrated state.

| Exact command (from checkout root) | Result | Wall time |
| --- | --- | --- |
| `cargo fmt --all -- --check` | PASS | 37.307s |
| `./scripta/test --stage 1` | TIMEOUT; replaced by complete split coverage below | 90.014s |
| `python3 bench-gpu/numba-integer-dot/quality stage1a --seconds 180` | PASS | 52.607s |
| `python3 bench-gpu/numba-integer-dot/quality stage1b --seconds 180` | PASS | 29.585s |
| `python3 bench-gpu/numba-integer-dot/quality stage1fmt --seconds 120` | PASS, all 63 members named | 14.988s |
| `python3 bench-gpu/numba-integer-dot/quality stage2` | PASS (`./scripta/test --stage 2`) | 29.807s |
| `python3 bench-gpu/numba-integer-dot/quality pedantic` | FAIL (`./scripta/test --pedantic`) | 27.088s |
| `target/performance/numba-integer-dot/venv/bin/python bench-gpu/numba-integer-dot/verify --setup` | PASS after idempotent environment fix | subprocess times in receipt |
| `git diff --check` | PASS | under 1s |

The stage-1 timeout was an aggregate duration issue under four-session host
load. The fixture at the timeout boundary passed alone in 0.892s. Rather than
rerunning the unchanged slow command with a larger limit, `quality` splits the
**live** `check-static-gates` script immediately before
`python3 scripta/check-no-key-material-test.py`. Batch A runs every earlier
command; batch B runs that command and every remaining command, with the same
preamble. `stage1fmt` extracts and runs the live `run_workspace_formatter`
function from `scripta/test`. Nothing is skipped, budgets are unchanged, and
the 63-member formatter table is retained. Receipt hashes identify the actual
executed bash bodies and full raw logs. Total split wall time was 97.181s;
static work is not the old 19–23s stage-1 baseline on this source and host.

Strict pedantic's final `-D warnings` pass reports three `clippy::doc_markdown`
errors, already present in `upstream main` (the scenario has no diff in either
file):

- `crates/handroll/src/entropy.rs:50`, `SplitMix64` missing backticks;
  upstream introducing commit `028fa7f3668`.
- `crates/radix-abi/src/lib.rs:597` and `:612`, `ORed` missing backticks;
  upstream introducing commit `babc8cd2f33`.

Fix owner: the integration/compiler maintainer for those two crates. This
scenario session is not authorized to edit them, and did not dispatch work or
create external state. Import the scoped upstream documentation fixes through
`upstream main`, rebuild if that source changes, then rerun current quality
checks and smoke verification. No lint allowances or budget changes were added.

**Initial skeleton phase is incomplete because strict pedantic is red.**
Functional smoke delivery is complete. Medium/large execution, native compiled
Faber performance, device/tensor optimization, measurements, timing validity
checks and the measurement report are unrun and remain later-phase work. No
release, integration merge, speedup claim or benchmark suite was performed.

Compact evidence is in `evidence/2026-11-01-smoke/`: shared smoke input, complete
outputs, Numba environment/configuration, hashed correctness receipt, gate
receipts and strict lint diagnostics. Raw logs/builds/envs stay in ignored
`target/`. The receipt's commit plus explicitly recorded dirty state and source
hashes identify the verified launcher correction; this closeout commit includes
those exact source bytes. The bootstrap and implementation commit remain in
history. All changes and commits are restricted to this scenario.

The committed pedantic log trims trailing blank lines; `gates.json` hashes the
original raw log retained in `target/`. Final staged whitespace checking caught
and corrected that artifact-only formatting before the evidence commit.

### Requested origin sync — 2026-11-01

At the operator's explicit request, fetched `origin main` and merged
`origin/main` (`b32a6ff4fd4ad9fa20ec86647fcaa1e66d5c314b`) into this branch.
Prior branch tip was `c3b8f3955b`; merge commit is `f2e7196db6`. No conflicts.
The existing hub integration contract is retained; this records the explicitly
requested origin sync without silently changing the default integration ref.
Git mutations used the shared advisory lock. Re-read current agent guidance
and ladder; `cargo build -p faber` passed in 28.169s, then the pinned-interpreter
`verify` command passed all four complete outputs and all four corruption
rejections. New raw receipts are in ignored `target/`; their `source_commit`
identifies the merge, while their legacy `integration_commit` field still names
`upstream main`, not this requested origin tip. Earlier committed evidence is
unchanged. Full quality gates were not rerun for this sync, so their earlier
results do not certify the new merged source state.

### Native measurement continuation — 2026-11-01

Operator amendment: proceed with scenario implementation; unrelated pedantic
findings outside this scenario do not block it. Do not change Faber language
semantics; proposed language changes require an issue and operator review.
Commit and push coherent checkpoints. Record laptop AC/battery power on every
benchmark. Normal development workers prefer Luna xhigh; parent retains review.
This amendment supersedes the historical strict-pedantic blocker recorded above,
without claiming inherited errors passed or adding lint allowances.

Start/resume sync fetched and merged `upstream main`, already integrated at
`b32a6ff4fd4ad9fa20ec86647fcaa1e66d5c314b`; no additional merge commit. Built the
current compiler (incremental 0.129s), verified explicit `clif-jit` support and
pushed existing history to `origin/spike/perf-numba-integer-dot`.

Native medium verification: all 16 outputs exact. Native large verification:
all 64 outputs exact. All four deliberate corruption variants rejected at both
sizes. A two-process-per-competitor, three-window smoke benchmark passed with
AC → AC evidence for each process. Full output and timing rejection tests are
maintained in `benchmark_test.py`; Luna xhigh authored them and parent reviewed
and executed them. New checkpoint/results/gates are recorded below.

### Measurement checkpoint and current gates

Three new commits form this continuation: `316fb723e7` implements native warm
measurement, validation and power/resource capture; `0aa446946d` moves baseline
receipt I/O after first-result delivery and stops process-wall timing before
parent log writes; the evidence closeout follows them. Both code checkpoints
were pushed immediately to `origin/spike/perf-numba-integer-dot`.

The corrected retained measurements all use full source commit
`0aa446946d6bd326aee53e6e9e058661388d55ce` and integrated upstream
`b32a6ff4fd4ad9fa20ec86647fcaa1e66d5c314b`. They run each size separately,
three fresh processes per competitor, seven windows each. AC power was recorded
before and after all 18 processes. There was no reserved quiet-host window;
all samples and ratios are exploratory. The uncorrected preliminary run remains
in ignored `target/`, identified by its original source, and is not mixed into
these summaries. No samples were removed from the retained distributions.

| Size | Native Faber warm median | Numba warm median | Exploratory Faber/Numba time |
| --- | ---: | ---: | ---: |
| Smoke | 3.166 µs | 0.458 µs | 6.91× slower |
| Medium | 2.601042 ms | 0.012916 ms | 201.38× slower |
| Large | 166.715708 ms | 0.746083 ms | 223.45× slower |

[RESULTS.md](RESULTS.md) records complete boundaries, distributions, startup
latency, memory, host state and reproducible commands. Compact immutable evidence
is under `evidence/2026-11-01-native/`; full large input files and build/dependency
artifacts remain under ignored `target/`. Input hashes and the deterministic
formula permit exact regeneration without committing multi-megabyte fixtures.
The parent independently re-read all transcripts, recomputed every size's Python
oracle, verified source/input/output hashes, resource evidence and summaries,
and checked all **144 complete vectors / 4,032 integer outputs / 126 warm timing
samples**. The interpreted runner smoke also passed after the final code change.

| Check | Current result | Elapsed |
| --- | --- | ---: |
| Focused `unittest discover ... -p '*_test.py'` | PASS, 18 tests after final code correction | 0.001s |
| `verify --size smoke --backend runner` | PASS, exact outputs and four corruptions rejected | per-subprocess receipt |
| `verify --size medium` / `--size large` | PASS, native full-output checks and four corruptions each | per-subprocess receipts |
| `benchmark.py --size smoke` / `medium` / `large` | PASS, six fresh processes and all vectors/timings per size | full per-process receipts |
| `cargo fmt --all -- --check` | PASS | 6.782s |
| `./scripta/test --stage 1` | PASS, full live lane including all-member formatter | 50.809s |
| `./scripta/test --stage 2` | inherited FAIL, two upstream diagnostics | 5.860s |
| `./scripta/test --pedantic` | inherited FAIL, three upstream diagnostics; operator waived outside-scope pedantic blockers | 8.361s |

The broad compiler/static gate receipts identify scenario checkpoint
`316fb723e7` and the same integrated compiler tree as the final runs. Subsequent
code changes affect only Python receipt timing; focused tests and all benchmark
sizes were rerun after that correction. No Rust, compiler, runtime, grammar or
language file changed in this scenario; additional touched-Rust Clippy is not
applicable. Full unit/release suites and GPU/backend qualification are unrun.

Normal Clippy's inherited failures are not covered by the pedantic waiver:
`crates/faber-leaf/src/clock.rs:58` (`empty_line_after_doc_comments`, blank line
introduced in `dfdd437a4b2`) and `crates/radix-mir-sexp/src/capability.rs:732`
(`unreachable_patterns`, introduced in `eef75f68523`). Both already exist in
`upstream main` and have no scenario diff. Fix owner is the integration/compiler
maintainer of those crates. The existing three pedantic findings remain in
`handroll` and `radix-abi`. Exact error records and gate/log identities are
archived in this scenario's evidence. No allowances or budget changes were added.

The benchmark implementation and exploratory measurement path are delivered.
**The current branch is not certified fully green: normal Clippy remains red
outside the allowed write scope.** Final quiet-host measurements and a profile
that explains the representation/reduction gap remain future work. No language
change was made or proposed from these unprofiled timings, so no language-change
issue was needed. A later proposal must be filed for operator review before any
language change. Commits preserve the original bootstrap and all prior evidence.


### Profiling and optimized path — 2026-11-01

The profiling continuation uses Luna xhigh workers for bounded candidate and
build work, with parent reproduction, review and final correctness control.
[PROFILING.md](PROFILING.md) records stack evidence, the bounded candidate search,
build identities and the corrected measurement boundary. Existing typed host
and CPU kernel routes are blocked by named capability/proof policies; their
proposal is [issue #22](https://github.com/faberlang/radix/issues/22), filed for
review. No language, compiler, runtime or Cargo configuration changed.

The selected optimization uses Faber's existing release Rust backend, preserving
the original fused Faber source. Its generated hot loop uses native `Vec<i32>`
and `Vec<i64>` instead of the CLIF runtime's generic list access helpers. The
scalar rewrite was faster under CLIF but slower under Rust in the bounded
medium trials, so it remains a rejected candidate. Production release compiler
build took 126.9s across three bounded dependency/product commands. A reproducible
application build is `venv/bin/python bench-gpu/numba-integer-dot/build-rust`
(using the full pinned venv path from the commands above). The generator ignores
`-o` for manifest-backed package Cargo output, so the helper builds a copied
package under `target/` and records source, compiler, generated Rust and artifact
hashes. Generated Rust was not hand-edited. Existing generated build warnings
are retained in the build log.

The earlier multi-window CLIF first-output timestamp is invalid as startup
latency because stdout is flushed at program completion. Historical receipts
remain immutable; their warm timings remain valid. New schema-2 receipts record
separate validated zero-window startup processes and their AC/battery state.
Final same-source comparison measurements and current checks follow below.


### Profiling closeout and final evidence

[OPTIMIZED_RESULTS.md](OPTIMIZED_RESULTS.md) is the current performance report.
Same-source checkpoint `c0e622147e45259801cf00b6afd9a30206210017` integrates
`569b9ab67fbaa095af433147569dab876834342c`. Three-size selected Rust runs and
fresh debug CLIF controls each use three warm processes per competitor with
seven windows, plus three separate zero-window processes per competitor. Every
one of the 72 processes records AC before and after execution. All runs remain
exploratory, with no reserved quiet-host claim.

The selected warm medians are 1.417 µs, 178.125 µs and 11.350417 ms. They are
2.26×, 14.24× and 14.66× faster than the same-source debug CLIF controls, while
still taking 3.40×, 13.97× and 15.74× the paired Numba medians. This is a measured
execution-path improvement through an existing target/profile, not a language
change or a claim that Faber matches Numba. The original fused Faber source is
unchanged. The Rust path has a substantial startup/memory tradeoff: large-case
peak RSS reached 2.78 GB, higher than the control; the report retains that result.

The parent rechecked all six cases against full arbitrary-precision oracles:
324 complete vectors, 9,072 integer outputs, 252 warm timing samples, cold/warm
output hashes, memory evidence, all power endpoints and source/artifact identity.
The prepared application build's source hashes match the selected Faber package;
its compiler hash matches the freshly rebuilt production compiler. Nineteen
focused protocol/validity tests pass, and the new default `verify --size smoke`
builds the Rust artifact, returns four exact outputs and rejects all four
corruption variants. Full medium/large correctness also passes through the final
repeated benchmark calls; no sample-only correctness check is used.

| Current check | Result | Elapsed |
| --- | --- | ---: |
| `cargo build --release -p faber` after sync | PASS | 38.455s |
| `cargo build -p faber` after sync | PASS | 29.523s |
| `cargo fmt --all -- --check` | PASS | 7.395s |
| `./scripta/test --stage 1` | PASS | 53.788s |
| `./scripta/test --stage 2` | inherited FAIL: same clock doc spacing and sexp unreachable-pattern findings | 4.862s |
| `./scripta/test --pedantic` | inherited FAIL: same three documentation findings; outside-scope waiver applies | 5.517s |
| Focused unittest discovery | PASS, 19 tests | 0.001s |
| Six complete benchmark/control cases | PASS, all integer outputs and measurement records validated | per-process receipts |

Gate receipts, exact inherited error records, release/application build identities,
current optimized stack sample, raw cold/warm transcripts, all samples and reports
are in `evidence/2026-11-01-optimized/`. Large shared inputs and build caches remain
under ignored `target/`; the deterministic formula, source and input hashes
permit regeneration. No generated Rust was hand-edited. No compiler/runtime/grammar
or language changes were made by this work; extra touched-Rust strict Clippy is
not applicable. Full unit/release suites and device/GPU qualifications are unrun.

The normal upstream Clippy errors remain owned by the integration maintainers of
`faber-leaf` and `radix-mir-sexp`, outside this scenario's write scope. The branch
therefore remains known-red, not certified fully green. Further typed native and
bounded-kernel proposals are filed as [issue #22](https://github.com/faberlang/radix/issues/22)
for review; no proof or capability policy was weakened. A final quiet-host study,
remaining scalar/bounds optimization and the cold input-materialization cost are
future work. All admitted local profiling, bounded selection, application build,
correctness, measurement, report and branch-push work is delivered.

Final build-recipe inspection also found the CLI's embedded runtime cache defaults
to the user cache even when the generated package is under `target/`. `build-rust`
now sets `XDG_CACHE_HOME` to this scenario's ignored target cache and records the
Rust/Cargo toolchain. This containment-only recipe correction followed the
measurements: retained timing receipts still name their original prepared
artifact. A fresh owned-cache artifact was rebuilt and checked at all three
sizes (4/16/64 exact outputs), with all smoke corruption checks passing. The
Faber source and compiler are unchanged. The new build receipt and generated
dependency lock are retained separately, without rewriting earlier receipts.

Post-staging artifact checks passed: self-containment (64 workspace members),
tracked-file size, key-material scan and staged whitespace. The last two initially
hit the system Python 3.9 version guard; rerunning with the documented
`PATH=/opt/homebrew/bin:$PATH` interpreter passed. No gate was weakened. An early
single-process scalar diagnostic lacked dedicated power snapshots and is excluded
from retained comparisons; all retained selection/final trials record power.


### Operator pause checkpoint

Paused after the active large two-worker refresh completed. Ten clean current-source
CPU cells and the excluded whole build-contended batch are retained in
`evidence/2026-11-01-parallel/pause-e8b23ae/`. Older complete CPU/native passes
remain source-labelled and immutable. No further measurements were started.
The pending refresh and exact fresh artifact paths are recorded in
[parallel/PAUSED.md](parallel/PAUSED.md). Current-source report generation, full
receipt replay and quality gates are incomplete; no full phase-green claim is made.
