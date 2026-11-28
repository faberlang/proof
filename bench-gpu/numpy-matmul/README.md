# Dense matrix multiplication against NumPy

**Status:** active — native CPU implementation and four exploratory configurations delivered and verified; final quiet-host measurements remain open. Two inherited normal-lint errors keep the global branch gate red.
**Assigned branch:** `spike/perf-numpy-matmul`
**Integration ref:** `origin/main` (operator-requested switch on 2026-11-01)
**Start commit:** `1b0a2636ca5bf268acb6a56d9b3739bbc499e5cd`.

Read [the performance corpus contract](../README.md), the repository agent file
and the Faber skills before implementing this scenario.

## Current native CPU workflow

The operator extended the initial skeleton assignment on 2026-11-01: continue
implementation, ignore pedantic errors outside this scenario, record battery/AC
state while benchmarking, and commit/push coherent milestones. Language changes
require operator review and an issue; this implementation changes no compiler,
runtime, grammar or language semantics. Luna xhigh Hands implemented bounded
Python components; the parent retained review and correctness control.

```sh
bench-gpu/numpy-matmul/bench build
bench-gpu/numpy-matmul/bench verify --size smoke
bench-gpu/numpy-matmul/bench verify --size medium
bench-gpu/numpy-matmul/bench verify --size large
bench-gpu/numpy-matmul/bench benchmark --size medium
bench-gpu/numpy-matmul/bench benchmark --size large --threads 1
bench-gpu/numpy-matmul/bench report --receipt <receipt.json>
```

`bench` uses the same pinned Python/NumPy lock as the historical smoke. The
lockfile was regenerated with current uv so `--locked` accepts it; only obsolete
`exclude-newer` metadata was removed, with package versions and hashes unchanged.
Re-resolve with `uv lock --project bench-gpu/numpy-matmul/baseline` when intentionally
updating dependency metadata, then review that only approved pins changed.
Its separate wrapper preserves production NumPy thread defaults; `--threads 1` (or
another explicit budget) is a separately labelled dimension. Accelerate's
effective native thread count is not inferred from environment variables or an
empty threadpool list. Both programs may use the host's available resources;
this is a same-workload comparison, with no matched-effective-thread claim.

`faber/benchmark/` is a real English Faber package, compiled once through this
checkout's Rust backend in release mode. Matrix dimensions, repeats and windows
are runtime arguments, so one executable serves all declared sizes. The source
and generated package, runtime cache, executable, environments, outputs and
logs are contained under this checkout's ignored `target/` tree. The driver
refuses a binary whose recorded compiler or Faber source hashes have changed;
run `bench build` again after syncing upstream.

Native inputs use fixture **v2**, separate from the immutable v1 MIR smoke:
row-major Park–Miller streams, seeds 104729 (A) and 130363 (B), state update
`state = state * 48271 % 2147483647`, value `(state % 33 - 16) / 16` after each
update. Both sides generate the same contiguous float32 matrices outside the
warm timer; each receipt stores complete input-byte hashes. No large literals,
low-rank shortcut or special-case multiplication is generated.

The independent performance-size oracle scales inputs by 16 to exact int64,
contracts with `np.einsum("ik,kj->ij", ..., optimize=False, dtype=int64)`, then
scales the integer result by 1/256. It uses neither floating BLAS matmul nor dot.
A scalar rational oracle independently tests it at small shapes. The same
zero-error bound explained below applies for k<=2048. Every output element is
checked, including all 4,194,304 at large size. Native shortest float32 decimal
output is decoded as float32 before exact comparison. Tests reject corruption
beyond the first row, truncation, transpose, non-finite output and wrong dtype.

The warm boundary includes **fresh C allocation, prior-C release, the loop and
one scalar consumption per solve**. It excludes input generation/conversion,
one complete warmup, full output I/O, correctness checking and host metadata.
Both sides retain C and perform the same scalar token accumulation, including
a consumption of the first result outside warm timing. This is not a
resident-kernel-only timer. A **separate first-matmul timer** uses prepared
inputs and includes first-call initialization plus C allocation. It excludes
input generation, imports and process startup. Process elapsed time includes
setup and full I/O and is labelled separately. Protocol v3 records the first
call and warm windows independently.

Benchmark mode launches three fresh process pairs, reversing competitor order
on alternate pairs, with three warm windows per process. Fixed repeats/window
are smoke=1000, medium=5, large=1; overrides are explicit and recorded. No tuning
search was performed. Verify mode uses one pair and one solve/window. All raw
samples, failed outputs, token checks, full-output hashes, compiler/generated
source/executable identities, peak RSS, host CPU/GPU/OS/load/process metadata,
NumPy build/configuration and resource settings are retained in receipts.

**Power is sampled with `pmset -g batt` before and after every worker process**,
including failed workers. Raw text, source (AC/battery/unknown) and timestamps
are retained. Battery, unknown or changed power is exploratory. Every current
run is exploratory regardless of AC because no quiet reserved host window was
established. Endpoint snapshots do not prove uninterrupted AC between readings.
The report presents distributions and any ratio with that qualification.

Receipts are immutable by path. Default receipt/report/raw-output directories
are `target/performance/numpy-matmul/runs/<size>-<UTC timestamp>/`. A failed
worker produces a failed receipt, not a stale pass. Measurements with invalid
sample durations, incomplete work counts, power metadata or timing boundaries
are rejected. Missing host/thread/QoS facts remain explicitly unknown.

The historical sections and receipts below describe their recorded source
states. Their old native-size and phase-gate limitations do not supersede this
current implementation or the operator's out-of-scope pedantic ruling.

## Workload contract

Multiply row-major float32 matrices A [m,k] and B [k,n] and return the full matrix C [m,n]. Use deterministic bounded exactly representable inputs. NumPy uses its normal matmul path with the installed optimized BLAS; record the actual BLAS provider and effective thread budget. Faber supplies a real application using its current supported numerical path. Include result allocation consistently and report any layout conversion separately.

The initial sizes and dtype are in `scenario.toml`. A size is an execution
dimension of this one scenario. The manifest is a workload contract; no shared
manifest runner is implemented by this initialization.

## Baseline and correctness

Pin Python and NumPy; record numpy.show_config output and threadpool metadata. Treat CPU thread budgets as explicit measurement dimensions. No CPU-vs-GPU ratio under a same-device label.

Independent scalar float64 dot products at small size, plus a justified full-output numerical oracle at performance sizes. Derive and document error bounds from dtype, reduction length and input magnitudes. Reject transposed, truncated and deliberately corrupted outputs.

## Performance question

Blocked multiplication, vectorization, memory layout and the distance from a production BLAS. Do not replace NumPy's matmul with Python loops.

## Initial skeleton assignment

Implement only `bench-gpu/numpy-matmul/**` in the assigned isolated checkout.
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
| Initial skeleton | scoped proofs pass; inherited global lint tracked | Real baseline and Faber outputs, independent full-output smoke verification, corruption rejection, pinned environment, exact commands and clean quality gates |
| Measurement | CPU implementation and exploratory samples delivered; final quiet-host pass pending | Multiple-process interleaved samples, complete correctness checks, immutable receipts and report |
| Optimization | first exact-order CPU fix delivered; further work open | Profile-backed gaps, scoped improvements and fresh paired measurements after integration |

Record start/sync SHAs, actual commands and elapsed times, pass/fail/unrun gates,
blockers, artifact identity and commit hashes below as work proceeds. Update only
this scenario's status; the coordinator reconciles the top-level inventory.

## Historical MIR smoke slice

From this checkout's root:

```sh
cargo build -p faber --locked
bench-gpu/numpy-matmul/run
```

The first command builds this checkout's compiler. The second uses `uv` with
`baseline/uv.lock`, CPython **3.12.12**, NumPy **2.3.4** and threadpoolctl **3.6.0**.
It checks the English Faber package, copies its source into
`target/performance/numpy-matmul/package/`, builds an FMIR image, runs the real
package with the CPU MIR interpreter and runs NumPy `matmul`. Manifest-backed
Faber builds own a package-local target tree, so building the copy keeps every
artifact under this checkout's ignored root `target/`. No compiler/runtime
changes or alternate implementations are involved.

`inputs.json` is the shared row-major 7×11 and 11×5 fixture. Coordinate values
are `(little_endian_u32(SHA256("numpy-matmul-v1:<a|b>:<flat-index>")[:4]) % 33 - 16) / 16`.
The verifier reconstructs it and checks both Faber list literals against it.
The baseline reshapes those same values into contiguous float32 arrays, then
calls `np.matmul(a, b)` with normal result allocation. Faber uses typed float32
tensors and `a.matmul(b)`. Neither prints or returns only a checksum.

### Independent numerical rule

`check.py` imports neither competitor. It computes every dot product using
scalar float64 `math.fsum` and independently confirms that sum with rational
`Fraction` arithmetic. It validates shape, dtype, finite values and all 35
row-major elements. The expected absolute error for this fixture is **zero**.
Every input is an integer divided by 16, with magnitude at most 1. Products
are multiples of 1/256; every partial sum has magnitude at most k. At the
largest contracted k=2048, its integer numerator is at most 524288 (<2²⁴).
Every product and partial sum is therefore exactly representable in float32,
regardless of reduction order or use of fused multiply-add. This is a tight
fixture-specific bound, not a universal float tolerance. The checker refuses
inputs outside that proven domain. Medium/large full-output verification is
not implemented by this smoke entry point.

Faber widens the already computed float32 values to float64 **only at printing**.
This preserves their exact values through JSON decimal parsing. Its default
shortest float32 text (for example `-1.2070313`) round-trips as float32 but does
not equal the exact value `-1.20703125` when parsed directly as float64. No
arithmetic precision or acceptance tolerance was changed to handle text I/O.

Every verification run tests rejection of truncation, a transposed shape,
transposed bytes under a forged original shape, NaN and a one-element +1
corruption. Any accepted invalid result fails the command. Errors and command
timeouts propagate as failures; no fallback baseline or passing stub exists.

### Receipts and current limits

The default receipt is `target/performance/numpy-matmul/verification.json`;
`--receipt PATH` selects another output. It records commands and elapsed times,
compiler/version and integration identities, input/source/compiler/image/output
SHA-256 hashes, exact element counts, rejected corruptions, Python/NumPy
versions, `numpy.show_config()` and `threadpoolctl` metadata. Raw outputs stay
in the same target directory. Source dirt is recorded alongside source hashes.

This is correctness evidence, **not a performance measurement**. Setup, compiler
checks, compilation, tensor construction, float32-to-float64 display conversion
and full output I/O are not separated into comparable timing windows. There
are no warm/cold ratios, tuning claims or resident-kernel timings. For the
future warm workload boundary, include result allocation on both sides; move
input loading/conversion, validation and printing outside the window and report
layout conversion separately. Final measurements need interleaved fresh
processes, host/resource evidence and a reserved quiet window.

The wrapper requests one CPU thread through BLAS/OpenMP environment variables.
The installed arm64 NumPy wheel reports **Apple Accelerate**, and
`threadpoolctl` returns an empty pool list. Its effective native thread count
is **unknown**, not asserted to be one. This prevents any final matched-budget
performance claim until measured/controlled. Native compiled Faber execution,
medium/large size support, other thread budgets, Metal/CUDA, measurement and
cross-scenario reporting remain future work. The phase gate still applies to
the small slice independently of those later phases.

## Execution ledger — 2026-11-01

- Assigned checkout: `worktrees/perf-numpy-matmul`, branch
  `spike/perf-numpy-matmul`. The committed bootstrap remains an ancestor.
- Initial serialized fetch/merge of `upstream main` found
  `3ff80d5a91059c20f03d4e0dbb32e5c8860f1233`; already up to date, no merge commit.
  Git mutations use `performance-writes.lock` in the absolute common Git dir,
  with bounded nonblocking `fcntl.flock` acquisition. Builds never hold it.
- `cargo build -p faber --locked`: PASS, **204.674 s** under shared host load,
  compiler `faber 1.18.1`; 290 s cap. The build emitted the inherited `block
  v0.1.6` future-compatibility warning. No runtime/compiler limitation observed.
- NumPy standalone oracle/rejection checks: PASS. The first full verifier caught
  decimal display loss; widening only at output fixed the transport. Both
  competitors then passed all 35 elements and five invalid-output rejections.
- `bench-gpu/numpy-matmul/run` with isolated package artifacts: PASS,
  **0.898 s** (exploratory verification elapsed time, never a speed ratio).
- `target/debug/faber format bench-gpu/numpy-matmul/faber --check`: PASS.
- `cargo fmt --all -- --check`: PASS, **32.187 s**.
- First stage 1: FAIL, **23.165 s**, system Python 3.9 rejects union type
  annotations in `check-lock-resolution`. Homebrew Python rerun: FAIL,
  **84.040 s**, variant-cell gate defaults to unavailable `python3.11`.
  The gate explicitly supports `PYTHON`; the pinned 3.12 interpreter resolves
  that prerequisite without changing a gate or pretending to install 3.11.
  These are environment findings, not compiler defects.
- Implementation commit: `919277e4f8` — `feat(performance): add exact NumPy matmul smoke skeleton`.
  Immediately afterward, the serialized final fetch/merge again found the same
  `upstream main` SHA, already current. No upstream files changed, so the existing
  compiler build remains current. The full agent file and live ladder were reread.
- Post-sync required gates on that integrated source:

  | Command | Result | Elapsed |
  | --- | --- | --- |
  | `cargo fmt --all -- --check` | PASS | 12.036 s |
  | `./scripta/test --stage 1` | PASS; all 63 members formatted | 78.683 s |
  | `./scripta/test --stage 2` | PASS; 0 errors | 6.728 s |
  | `./scripta/test --pedantic` | FAIL; 3 errors in 2 packages | 7.563 s |

  The ladder commands ran with Homebrew first on `PATH`; stage 1 additionally
  used `PYTHON=target/performance/numpy-matmul/venv/bin/python`. They were capped
  at 100/220/120/120 seconds respectively. Exact commands and prior attempts
  are preserved in `receipts/gates-2026-11-01.json`.
- Strict pedantic inherited findings, all `clippy::doc_markdown`:
  `crates/handroll/src/entropy.rs:50` (`SplitMix64`, introduced by `028fa7f3668`),
  `crates/radix-abi/src/lib.rs:597` and `:612` (`ORed`, introduced by `babc8cd2f33`).
  `git diff upstream main -- <both files>` is empty; blame and matching blob hashes
  establish upstream provenance. Owner: upstream shared compiler documentation
  maintainer; coordinator routing is needed, and no live worker owner was verified.
  Fixes are outside this scenario-only write scope. No allowances were added.
  The phase remains **incomplete**, despite the working smoke and normal lint.
- Final scenario proof and immutable full outputs are in
  `receipts/smoke-2026-11-01.json`. Both competitors pass 35/35 exact elements;
  five invalid outputs are rejected. A planted checker failure also exits
  nonzero and writes `status: fail`, replacing any stale passing receipt.
  Faber formatting and `git diff --check` pass. Raw logs remain under target.
- No Rust files were touched, so additional strict Clippy outside the mandatory
  lanes is N/A. Full tests, release checks, native compiled execution,
  medium/large verification and performance measurements were not run; they
  are outside this small skeleton phase. No ratio or broad green claim is made.
- Remaining closeout work: upstream owners fix the three inherited pedantic
  errors; sync/rebuild if upstream changes; rerun the complete required gate set
  and smoke. Remaining later phases: native application measurement boundary,
  scalable full-output oracle, medium/large sizes, verified thread budgets,
  quiet-host interleaved sampling and reports. No release or integration merge.

## Origin synchronization — 2026-11-01

The operator explicitly requested fetching and integrating `origin main`.
This switches this scenario's integration source from `upstream main` to
`origin/main`; historical receipts retain their original provenance.

- Before sync: `a862e00671a16081e18abbfc421eeb3c97f4d073`.
- `git fetch origin main`, then `git merge --no-edit origin/main`:
  PASS, no conflicts. Both mutations used the shared common-dir advisory lock.
- Fetched source: `6cd3b4c3c2379738bed0b5eb8de6f70e39d556c9`.
- Merge commit: `ebd10af2ced8d35fb208a428e02892a2c9c676fb`.
  Bootstrap and both scenario commits remain ancestors. The worktree was clean
  before and after the merge. No integration branch was updated or pushed.
- Integrated changes include kernel clusters and runtime/native tensor work.
  `AGENTS.md`, the live `scripta/test`, performance instructions and skill diffs
  were reviewed after sync. No scenario files conflicted or changed upstream.
- The scenario manifest now records `origin/main`, and new verifier receipts
  resolve that manifest ref instead of retaining the former hard-coded hub ref.
- `cargo build -p faber --locked`: PASS, 45.976 s, 290 s cap. The inherited
  `block v0.1.6` future-compatibility warning remains.
- `bench-gpu/numpy-matmul/run --receipt
  target/performance/numpy-matmul/smoke-origin-6cd3b4c3c2.json`: PASS; all 35
  elements match exactly for both implementations, and all five deliberately
  invalid outputs are rejected. The immutable receipt is
  `receipts/smoke-origin-6cd3b4c3c2.json`; it records the rebuilt compiler hash,
  FMIR image, full outputs and the new origin integration identity.
- `git diff --check` and ancestor checks for the fetched origin tip, original
  bootstrap and pre-sync scenario tip: PASS. The previous quality-gate receipt
  applies only to its recorded source. This sync is not a phase-complete claim;
  the complete format/stage-1/stage-2/pedantic set was not rerun. No performance
  measurements were rerun because none existed in this small slice.

## Native implementation milestone — 2026-11-01

- Sync/push: merged origin tip `b32a6ff4fd` as `b73f3ec5d9`, then pushed
  `spike/perf-numpy-matmul` to origin without force. All Git mutation groups
  continue to use the common-dir advisory lock.
- Compiler rebuild: PASS, 3.622 s. Native release build: PASS, 14.672 s cold;
  subsequent incremental builds are recorded by `bench build`.
- Full independent oracle checks: smoke 35/35, medium 65,536/65,536, large
  4,194,304/4,194,304 for **each** competitor. Large end-to-end verification
  completed in 6.987 s, including the oracle, both fresh processes and full I/O;
  this elapsed time is not a performance ratio.
- Current source uses existing `matmul`, shape, process and monotonic-clock
  surfaces. No language change was necessary or proposed. Runtime BLAS/blocking
  opportunities belong to a separately scoped compiler/runtime follow-up.
- Generated Rust retains emitter-origin warnings and Norma import-interface
  WARN014 messages; no allowances or generated-source patching were introduced.
- Benchmark samples, final gate outcomes and pushed milestone identities follow
  after the measurement pass. Final quiet-host measurements remain outstanding.

- Warm/cold timing milestone: protocol v3 adds a separate first allocated-matmul
  sample with prepared inputs. Both implementations consume its result outside
  timing, then consume every timed warm solve. Focused suites pass 20 scenario
  tests plus 3 NumPy worker tests; the new native smoke passes exact checking.
- Integrated format: PASS (6.324 s); stage 1: PASS (44.273 s, all 64 members).
  Normal stage 2 is inherited-red (5.165 s):
  `faber-leaf/src/clock.rs:58` (`empty_line_after_doc_comments`, upstream blank
  line introduced by `dfdd437a4b2`) and
  `radix-mir-sexp/src/capability.rs:732` (`unreachable_patterns`, introduced by
  `eef75f68523`). Both files are byte-identical to `origin/main`; fix owners
  are their upstream compiler/runtime maintainers. No live worker was verified.
  Scoped implementation and measurement continue; the branch is not globally green.
- Strict pedantic remains inherited-red (7.579 s) on the same three historical
  documentation findings. These are ignored for this scenario under the latest
  explicit operator ruling; no lint allowance or shared source change was made.

## CPU measurement closeout — 2026-11-01

- Implementation milestones pushed: `a5285ea1b8` (native harness), `7aa74f1fdd`
  (separate first-call/warm timing), `ad4d42e6e4` (validated reports and samples).
  The latest serialized origin fetch before final checks was already current at
  `b32a6ff4fd`; no new upstream rebuild was necessary. No shared source was edited.
- [REPORT.md](REPORT.md) and `receipts/cpu-2026-11-01/` retain four configurations:
  all three sizes at production thread defaults, plus large with requested budget
  1. There are 24 fresh worker processes, 72 warm windows and 24 first-call samples.
  Every full final matrix passes the independent exact oracle. All 48 measured
  endpoint power snapshots are AC. No quiet host reservation or effective BLAS
  thread-count verification is claimed; every result stays exploratory.
- Default-resource large median warm solve: Faber **487.882 ms**, NumPy
  **6.916666 ms** (70.54× Faber/NumPy time). Slow results are preserved; this is
  one same-host workload observation, not an overall language score.
- Final checks on `ad4d42e6e4`: Cargo formatting PASS (5.662 s), stage 1 PASS
  (43.729 s, all 64 members), 21 scenario tests PASS, 3 worker tests PASS,
  native Faber formatting PASS, historical MIR smoke PASS, and native protocol-v3
  smoke PASS. Saved-report validation rejects nonpositive first/warm timings,
  unsupported boundaries and partial failures masquerading as a successful ratio.
- Final stage 2 remains inherited-red (3.822 s) on the same two upstream files
  listed above. Strict pedantic is inherited-red (4.810 s) on the same three
  documentation findings; ignored for this scope under the explicit operator
  ruling. Their blobs match `origin/main`; exact commands, findings and log
  hashes are in `receipts/cpu-2026-11-01/final-checks.json`. No findings were hidden,
  no lint allowances were introduced, and no compiler fix was attempted here.
- The scoped CPU implementation is delivered. The global phase gate is **not
  green** because normal lint still fails upstream. Full workspace/release
  suites and GPU execution were not run. Release is deferred; no tag or release.
  Final reserved-host sampling, effective thread verification and any separately
  admitted runtime optimization remain future work. No language change was
  needed or proposed, so no language-change issue was filed.

## First performance fix — 2026-11-01

[OPTIMIZATION.md](OPTIMIZATION.md) records the landed row-parallel runtime/backend
fix, exact-order regression tests, rejected candidates and the fresh integrated
before/after comparison. Large matmul fell from 485.997 ms to 47.067 ms (10.3x)
on the same laptop, with AC recorded and every matrix element checked. Raw
samples and final checks are in `receipts/row-parallel-2026-11-01/`.

The original generic method is unchanged. Concrete float tensors alone use the
new optimized backend entry; integers, generic/policy cells and one-thread
execution retain their existing semantics. No language change was implemented.
Potential library/conformance semantics are raised for operator review in issue
#23 rather than changed in this branch. Global inherited lint reds remain.
