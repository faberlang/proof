# Native host matmul optimization

The operator requested implementation of performance fixes on 2026-11-01,
expanding this branch's work to the necessary Rust runtime/backend paths.
Language semantics remain unchanged. Out-of-scope pedantic findings are ignored.

## First fix: independent output rows

Large standard-layout rank-2 float32/float64 tensor products now use scoped CPU
row workers. Every cell executes the original ascending-k multiply/add fold;
no FMA, reassociation, precision change or unsafe code is introduced. Scoped
threads finish before the result is returned. Allocation and thread creation/join
remain inside the measured workload. Small products (<128 million products),
views, batches, invalid shapes and one-worker requests keep the original path.

The original generic runtime `matmul` method and its bounds are unchanged.
Only concrete f32/f64 tensor calls and tensor glyph products in the Rust emitter
select the added runtime entry point. Generic/policy floats retain the original
method; bounded integers retain their exact carrier. Available CPU parallelism
is capped by a positive integer `OMP_NUM_THREADS`; the benchmark's explicit
`--threads 1` therefore forces the serial path. Actual worker count is not yet
instrumented in the measurement receipt; it is not inferred as an effective BLAS
thread count.

## Measured development evidence

Fresh saved-original executable: large median **485.996542 ms**.
Parallel candidate: large median **42.628833 ms**, about **11.4x faster**.
NumPy in that paired candidate run: **7.353791 ms**. Full 4,194,304-element
outputs pass the independent exact oracle in every fresh process. Endpoint
power readings are AC. Results remain exploratory without a reserved host.

Three bounded serial candidates were rejected, not landed: panel blocking
(~603 ms), indexed local accumulators (~597 ms), and explicit scalar microtiles
(~1200 ms). The final change restores the original serial kernel and parallelizes
independent rows. Raw candidate receipts/logs remain under the ignored
`target/performance/numpy-matmul/optimization/` directory.

## Verification frontier

- Runtime focused release tests: 27 pass, including arbitrary float32/float64
  bitwise references, two/three-worker tails, same-buffer locking, batching,
  views, empty contractions and generic non-Copy integer behavior.
- Rust emitter focused tests: 4 pass; concrete floats route to the new entry
  point while bounded integers, policies and generic element types retain
  their existing behavior.
- Strict Clippy --all-targets was run on runtime and emitter. Both remain
  inherited-red (117 and 15 diagnostic records respectively); no primary
  diagnostic span overlaps newly added/changed lines after fixing two scoped
  findings. No allowances were added. Logs remain under target.
- Smaller-size benchmarks and explicit one-thread verification pass. Final
  committed-state timings and quality-gate receipts will be retained alongside
  this document after closeout. No release or integration merge is authorized.

## Committed integrated result

Fix: `9f97190cec` — `perf(rust): parallelize large float tensor matmul by rows`.
Upstream `569b9ab67f` merged cleanly as `570b232be0`; compiler and executable
were rebuilt before the final measurement. The final large median is
**47.066792 ms**, versus **485.996542 ms** for the saved original executable:
**10.33x faster**. Paired NumPy median: **6.813292 ms**.
All full outputs pass, and every endpoint power reading in both comparison runs
is AC. Three fresh process pairs and nine warm samples per competitor are
retained in `receipts/row-parallel-2026-11-01/`. This remains exploratory data.

The medium case remained near 0.955 ms; the smoke case near 0.000507 ms.
An explicit one-thread large check measured 490.526 ms, confirming that its
serial resource dimension remains distinct from the default row-parallel path.
The rejected candidate measurements are retained, labelled by candidate; none
of those serial-kernel edits landed. The original executable is retained under
target, and its original build identity accompanies the before receipt.

Final runtime release tests: 27 pass. Emitter tests: 4 pass. Root formatting
and stage 1 pass on the integrated source. Normal lint retains two inherited
errors; strict pedantic remains inherited-red. All-target strict Clippy was
also run on the touched runtime/backend packages: no primary diagnostic span
intersects an introduced/changed line after fixing scoped findings. These
are not claimed as globally passing lint runs. Exact outcomes and diagnostics
are in the checked-in `checks.json`; no allowances or budget changes were made.

[Issue #23](https://github.com/faberlang/radix/issues/23) requests operator review
of a possible optimized-library floating-conformance path. It proposes no
approved syntax and authorizes no language change. The landed fix needs no
arithmetic-policy change, reassociation, FMA or weakened oracle. No release.

## Quiet-host follow-up — 2026-11-02

The uv lock-mode blocker is resolved. uv 0.13.4's `uv lock` removes the
obsolete global `exclude-newer` options from `baseline/uv.lock`; package versions,
artifact URLs and hashes are unchanged. The standard benchmark wrapper succeeds
with `--locked` after this metadata-only refresh.

The host was not quiet during this follow-up: it had 18 CPUs, load averages
around 12, and concurrent Rust compiler and other CPU-heavy processes. Profiling,
tuning, fresh medium/large full-oracle pairs and the one-thread regression check
were therefore deferred rather than measured under contaminated load. Earlier
receipts remain historical and do not prove these outstanding checks.

Resume profiling and worker/tile tuning on a quiet host, then collect three
fresh interleaved medium and large full-oracle pairs and a separate one-thread
regression check.

## Contended-host check — 2026-11-02

At approximately 04:44 local time, this 18-CPU AC-powered host reported load
averages of 31.74/23.14/18.09. Follow-up snapshots one and three minutes later
reported 86.00/41.75/25.61 and 117.23/70.85/39.82, with concurrent Rust compiler
and Faber build processes visible. To avoid treating contaminated timings as a
quiet-host profile, no build, profiler, tuning experiment or benchmark was
started. This follow-up adds no performance evidence and makes no tuning claim.
The quiet-host profile/tune, three fresh interleaved medium and large full-oracle
pairs, and the separate one-thread regression check remain open.

## Host availability check — 2026-11-02 06:17 EST

The host still did not meet the quiet-host condition: 18 CPUs, load averages
20.38/16.04/19.03, with active Rust compiler, formatter and Git processes; power
was AC. No profile, tuning build or benchmark was started, so this check adds no
performance result or tuning conclusion. The previous exploratory measurements
are not substitutes for the requested quiet-host evidence. Resume only when a
quiet window is available, then profile/tune the parallel path, run three fresh
interleaved medium and large pairs with the full exact oracle, and perform the
separate one-thread regression check.
