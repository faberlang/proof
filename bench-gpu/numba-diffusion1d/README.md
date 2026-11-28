# 1D diffusion solve against Numba

**Status:** implemented (three packages); correctness verified at all sizes; exploratory measurements complete (AC, interleaved, full-output-checked); final quiet-window pass open.
**Directory:** `bench-gpu/numba-diffusion1d` (Batch 1 of the 2026-11-04 dispatch).
**Baseline:** serial Numba `njit` (`fastmath=False`, `parallel=False`), the
numba-heat2d baseline pattern in one dimension.

Read [the performance corpus contract](../README.md) and
[PATTERNS.md](../PATTERNS.md) before changing anything here. This scenario is
heat2d's 1D sibling: does the flat-host lesson generalize, and what does the
checklist-compliant shift-view shape cost on each route?

## Workload contract

One complete 1D three-point Jacobi diffusion solve over an `i32` field of
`cells` elements for `steps` timesteps, ping-pong buffers, both end cells
permanently zero:

```
u_next[i] = (u[i-1] + u[i+1]) / 2        (integer floor division, interior cells)
```

Initial interior values are `u0[i] = (31·i + 7·i² + 19) mod 256` (deterministic,
no RNG). Values stay in [0, 255] by induction (two neighbors sum to ≤ 510), so
`i32` never overflows and every comparison is **exact integer equality — no
tolerance anywhere**. The deliverable is the exact whole-field sum after every
timestep plus the complete final field. Allocation, deterministic reset, all
timesteps/sums and complete int64 output materialization belong to one timed
solve; printing and independent checking happen after timing (the heat2d
boundary).

Sizes (`scenario.toml`): smoke 65×4; medium 4,097×64; large 65,537×64
(cells×steps).

## Timing boundary (identical on both competitors)

One timed solve = allocation + init + every timestep with its per-step sum +
complete final-field materialization. Sample zero per process is the cold
first call (Numba's includes JIT, reported separately, never in warm ratios).
A permitted, recorded schedule difference: the primary Faber package runs the
stencil pass and the per-step sum as two passes per step, while Numba fuses
update and sum; the flat variant fuses like Numba.

## Faber implementations

- `faber/` (primary, variant `views`): tensor `i32` ping-pong, per step the
  neighbor reads are **shift views** — `u.shift([-1]).edge<clamp>()` bound
  before the loop, read at the lane's own coordinate (P5, exactly as the
  dispatch directs, not bracket neighbor reads) — a host lane loop writes one
  writer per coordinate (P1/P11: branchy boundary lanes are legal), and the
  per-step total is the whole-tensor library fold `v.sum() ↦ i64` (P10; the
  sum's value bound 255·n ≤ 2^25 provably fits the i32 fold — P12/P13).
- `faber-flat/` (variant `flat`): the heat2d flat-list champion shape — two
  flat `list<i32>` buffers, fused update/sum, no tensor machinery on the hot
  path. Exists to answer whether heat2d's flat-host lessons generalize.
- `faber-kernel/` (device-route shape): launch-entry `@ kernel` functions —
  lane-per-cell with in-kernel shift views (P5 in the kernel), per-step total
  as `reduce via sum … thread lane` into a `tensor<i64, [1]>` (P8; widened in
  the ether before the single store — P12), default tier (integer kernels
  lose nothing at relaxed — P6). Runs on device routes; the reference device
  is its correctness oracle and the direct CPU device engine (interpreted
  device MIR) is measured only as a clearly-separated secondary row (A2: its
  seconds are never pooled with AOT milliseconds).

All host measurements are generated Rust release AOT
(`faber build --target rust --release`); the route is recorded with every
number. The primary's `+++ text stdout` section is the exact output of
`faber run . -- 9 4`, run-verified twice and formatter-canonical; the kernel
package's output on the reference device is byte-identical to the primary's.

## Baseline (`baseline/`)

Serial Numba, compiled fused update/sum, int32 field, int64 sums, allocation
and final copies present. Pinned CPython 3.12.8 / NumPy 2.2.6 / Numba 0.61.2 /
llvmlite 0.44.0, hashed lock (`uv pip sync --require-hashes`); NumPy
`show_config`, Numba/LLVM versions and thread counts recorded per receipt.

## Independent oracle (`checker.py`)

Coordinate dictionaries and a neighbor-displacement set — the heat2d checker
pattern — with zero-boundary enforcement and whole-dict sums per step. It
imports neither competitor and shares no code with either implementation.
Corruption at any position, wrong lengths and malformed lines are rejected.

## Exact commands (from the checkout root)

```sh
cargo build -p faber
bench-gpu/numba-diffusion1d/baseline/setup.sh
target/diffusion1d/venv/bin/python bench-gpu/numba-diffusion1d/verify.py --all-sizes
target/diffusion1d/venv/bin/python bench-gpu/numba-diffusion1d/verify.py --all-sizes --variant flat
target/diffusion1d/venv/bin/python bench-gpu/numba-diffusion1d/verify.py --all-sizes --variant kernel
faber perf bench-gpu/numba-diffusion1d --size smoke
# Select either release package with:
faber perf bench-gpu/numba-diffusion1d --size smoke --variant views
faber perf bench-gpu/numba-diffusion1d --size smoke --variant flat
cargo build -p faber --release
target/diffusion1d/venv/bin/python bench-gpu/numba-diffusion1d/device_probe.py --size medium --threads 1
PATH=/opt/homebrew/bin:$PATH python3 -m unittest discover -s bench-gpu/numba-diffusion1d -p 'test_*.py'
```

The shared `faber perf` runner now handles fresh-process release timing and
complete checks from `perf.toml`; the earlier `benchmark.py` entry point and its
runner-specific tests have been retired. Historical measurement tables/receipts
below remain as provenance and are not reproduced by the smoke manifest.

`verify.py --all-sizes` checks eight complete-output cases (smoke, smoke with
zero steps, 3×5, 5×1, 9×4, 33×7, medium, large) per host/flat variant on
Numba + MIR reference runner + native Rust debug; the kernel variant checks
the same cases on the reference device through medium size (large is
Numba-only there, recorded in the receipt). Corruption at four positions and
five invalid CLI invocations are rejected per variant.

## Exploratory results (2026-11-04/05, all AC power, not a quiet window)

| Variant | Size | Faber warm median | Numba warm median | Faber/Numba |
| --- | --- | ---: | ---: | ---: |
| views (primary) | smoke (65×4) | 0.044667 ms | 0.000916 ms | 48.763× |
| views | medium (4097×64) | 32.768125 ms | 0.071708 ms | 456.966× |
| views | large (65537×64) | 507.584625 ms | 0.920333 ms | 551.523× |
| flat | smoke | 0.002750 ms | 0.000750 ms | 3.667× |
| flat | medium | 0.204541 ms | 0.054042 ms | 3.785× |
| flat | large | 3.316042 ms | 0.861291 ms | 3.850× |

Headline finding: **the shift-view lane shape costs ~143× more than the flat
list shape on the host Rust route at large size** (551.5× vs 3.85× of
Numba). The P5 view form is written for device routes, where a view read
carries no bounds check; on the generated host path each lane's view read
pays per-element view/edge machinery instead of heat2d-lanes'
`TensorLoopAccess` bulk bracket path. The flat-list lesson from heat2d
(flat 5.15× there) generalizes to 1D almost unchanged (3.85× here) —
fused flat loops with bounded i32 values, no tensor hot path. Every cold and
warm output was checked completely (24 checks per run; exact integer
equality); every power snapshot was AC. Numba's cold first call is JIT
(~0.6–0.73 s everywhere) and stays out of the ratios. Receipts:
`receipts/2026-11-05-exploratory/`.

## Limitations and open items

- No quiet reserved host window: all numbers above are exploratory.
- The primary (views) package is the checklist-compliant shape and the honest
  worst-case row; the flat variant is the measured generalization of
  heat2d's lesson. Neither claims production parity (best honest ratio
  3.667×).
- The kernel package's CPU-device engine row is secondary (interpreted device
  MIR); a native CPU kernel route would be a compiler-side change (issue #22
  family), not scenario work.
- Single-thread dimension; worker/partition budgets are heat2d's secondary
  pass territory, not repeated here.

## Phase ledger

| Phase | Status | Evidence |
| --- | --- | --- |
| Contract initialization | this README, `scenario.toml`, checker, packages | Batch 1 dispatch 2026-11-04 |
| Implementation | done — three packages and perf.toml adapters | `faber/`, `faber-flat/`, `faber-kernel/`, `baseline/`, `checker.py`, `verify.py`, `perf.toml`, `perf_adapter.py` |
| Correctness | verified — 8 complete-output cases × {host, flat, kernel}, corruption + invalid CLI rejected, oracle attachment run-verified twice, kernel reference output byte-identical to primary | `receipts/2026-11-05-exploratory/verification-*.json` |
| Measurement (exploratory) | done — 2 AOT variants × 3 sizes interleaved pairs, AC, full-output checks; kernel device probe below | `receipts/2026-11-05-exploratory/benchmark-*/` |
| Measurement (final) | open — requires quiet reserved window per PLAN §4 | — |

Record start/sync SHAs, actual commands and elapsed times, blockers, artifact
identity and commit hashes below as work proceeds.

- Branch `peer/fix-perf-batch1`, start commit `95b7380c9c`; prior scenario
  commits `48cf97fa95` (array-add), `82dcbde148` (float-dot).
- Compiler: `cargo build -p faber` PASS (2m13s debug; release CLI built after).
- `verify.py --all-sizes` host: PASS 8 cases (~22 s); flat: PASS (~12 s);
  kernel: PASS 8 cases (reference device through medium, ~5 s).
- Benchmarks: views and flat × smoke/medium/large all `verified-exploratory`,
  6 runs/24 full checks each, power AC only. One worker argv bug was found by
  the first smoke run and fixed (len(sys.argv) count) before any valid
  receipt existed; the failed attempt's partial receipts were discarded.

### Kernel-package device probe (secondary, 2026-11-05)

Release CLI (`cargo build -p faber --release`, worktree-local) executing
`faber-kernel/` on the direct CPU device — today the interpreted device-MIR
engine (`CpuLaneEngine`). Every sample's complete output oracle-checked; AC
power recorded. These seconds-scale rows are **never pooled with the AOT
milliseconds above** (A2 boundary):

| Cells×steps | Workers | Median complete solve | Notes |
| --- | ---: | ---: | --- |
| 65×4 | 1 | ~0.6 ms | control row |
| 4097×64 | 1 | 424.6 ms | engine cost, not kernel cost |
| 4097×64 | 4 | 216.1 ms | 1.96× worker scaling on the lane shape (heat2d saw 2.57×) |

Receipts: `receipts/2026-11-05-exploratory/device-probe-*/` (status
`verified-secondary-exploratory`). A native CPU-kernel route would be a
compiler-side change (issue #22 family), not scenario work.

### Branch gate record (2026-11-05, worktree `fix-perf-batch1`)

No Rust source, Cargo or shared files were changed by this scenario (Python,
Faber, TOML and Markdown only). Gates run on the branch tip:

- `cargo fmt --all -- --check`: PASS, 7.0 s.
- `./scripta/test --stage 1`: FAIL, 30 s — two inherited tracked-file-size
  offenders (`grammar/EBNF.hi.md`, `grammar/EBNF.th-TH.md`, grown past their
  ceilings at upstream `4e5d02e80d`; both files unchanged by this branch).
- `./scripta/test --stage 2`: PASS, 17 s, 0 errors.
- `./scripta/test --pedantic`: FAIL — one inherited finding
  (`crates/radix-hir/src/nodes.rs:1384` `clippy::struct_excessive_bools`,
  upstream `04c60e7a46`; zero `crates/` changes on this branch).

Both reds are upstream-owned and predate this branch's base `95b7380c9c`;
per the corpus README the phase stays incomplete until they clear upstream.
