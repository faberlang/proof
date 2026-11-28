# Large contiguous array addition against NumPy

**Status:** implemented; correctness verified at all sizes; exploratory measurements complete (AC, interleaved, full-output-checked); final quiet-window pass open.
**Directory:** `bench-gpu/numpy-array-add` (Batch 1 of the 2026-11-04 dispatch).
**Baseline:** NumPy `a + b` (fresh output), the idiomatic vectorised elementwise add.

Read [the performance corpus contract](../README.md) and
[PATTERNS.md](../PATTERNS.md) before changing anything here. This scenario is
the P10 candidate: the whole add is one library-shaped tensor operation.

## Workload contract

One contiguous float32 elementwise addition `o[i] = a[i] + b[i]` over a
rank-one array of n elements. Shared deterministic inputs (no files, no RNG),
with zero-based i:

```
a[i] = ((1103515245·i + 12345) mod 8192) − 4096
b[i] = ((2654435761·i + 987654321) mod 8192) − 4096
```

Both operands and every sum are integers in [−8192, 8190]: each value is
exactly representable in float32 (≤ 14 significant bits), so both competitors
produce bit-identical outputs and the checker compares with **exact
equality — no float tolerance anywhere**. Inputs are constructed once per
process, untimed, by both competitors from the same formulas.

Sizes (execution dimensions of this one scenario, in `scenario.toml`):
smoke n=4,096; medium n=262,144; large n=2,097,152.

## Timing boundary (identical on both competitors)

One timed solve = fresh output allocation + the complete elementwise add + one
consuming middle read (`o[n/2]`, so no solve is dead code). Excluded from
timing: input construction (once per process), flatten, printing and checking.
Sample zero per process is the cold first call, reported separately and never
folded into warm ratios. NumPy cold includes no JIT (it is a first `a + b` on
touched pages); Faber cold is the first add in a fresh process.

## Faber implementation (`faber/`)

`let o ← a + b` on two `tensor<f32, [size n]>` values — the whole-tensor
library operation (P10). No per-element host loop exists in the program
(anti-pattern A1 avoided); the two `list → tensor` conversions and the
`flatten()` for printing are the only other data movement. Built with this
checkout's compiler as generated Rust, release (`faber build --target rust
--release`) — the route recorded with every number. The MIR runner
(`faber run --device interpreter`) is a correctness oracle only, never a
performance row (A2). The source carries its own reference oracle: the
`+++ text stdout` section is the exact output of `faber run . -- 32`,
verified twice and formatter-canonical.

## Baseline (`baseline/`)

Idiomatic NumPy: `a + b` (fresh C-contiguous float32 output), nothing
disabled, no BLAS involvement in an elementwise add. Pinned CPython 3.12.8 +
NumPy 2.2.6 with a hashed lock (`requirements.lock`, `uv pip sync
--require-hashes`); `np.show_config` recorded in every receipt. One thread
dimension (thread-env pinned to 1 for the elementwise op, which uses none).

## Independent oracle (`checker.py`)

Per-index pure-Python integer arithmetic (no NumPy import, no shared code with
either implementation): `expected[i] = value_a(i) + value_b(i)` as exact
integers, compared against every parsed output value with float equality.
Corruption at any position must be rejected; malformed lines, wrong counts,
non-finite values and a wrong consuming-token total are rejected.

## Exact commands (from the checkout root)

```sh
cargo build -p faber
bench-gpu/numpy-array-add/baseline/setup.sh
target/array-add/venv/bin/python bench-gpu/numpy-array-add/verify.py --all-sizes
faber perf bench-gpu/numpy-array-add --size smoke
PATH=/opt/homebrew/bin:$PATH python3 -m unittest discover -s bench-gpu/numpy-array-add -p 'test_*.py'
```

`verify.py --all-sizes` checks nine complete-output cases (smoke, 1, 2, 3, 17,
31, 32, medium, large) on NumPy + native Rust debug, with the MIR runner on
every case ≤ 65,536 elements; corruption at three positions and six invalid
CLI invocations are rejected. The historical `benchmark.py` entry point and
its runner-specific tests are retired; the current `faber perf` path uses the
manifest baseline adapter and the same complete exact-output checker. Its
external process timings do not regenerate the detailed archived receipts below.

## Exploratory results (2026-11-04/05, all AC power, not a quiet window)

Committed receipts (second full pass; the first pass measured 2.588×/2.643×/2.089×
before an input-hash fix triggered a rerun — both passes are honest
exploratory samples of shared-host noise, and the NumPy large median moved
0.49→0.76 ms between them):

| Size | Faber warm median | NumPy warm median | Faber/NumPy |
| --- | ---: | ---: | ---: |
| smoke (n=4,096) | 0.006375 ms | 0.002250 ms | 2.833× |
| medium (n=262,144) | 0.127000 ms | 0.051334 ms | 2.474× |
| large (n=2,097,152) | 0.884417 ms | 0.756709 ms | 1.169× |

Faber loses at every size in every pass. Every cold and warm call's complete
output was checked (24 full checks per run; exact equality, token verified);
every power snapshot was AC. These are exploratory same-host observations,
not final claims. Receipts: `receipts/2026-11-05-exploratory/`.

## Limitations and open items

- No quiet reserved host window: all numbers above are exploratory.
- Single-thread dimension only; the elementwise tensor-add path in the runtime
  is measured as it stands (the matmul row-parallelism precedent does not
  cover elementwise ops — the ~2× gap at large sizes is the honest record).
- Device routes (cpu workers/metal) are not measured here; this scenario's
  question is the host library-op route (P10) against NumPy's C loop.

## Phase ledger

| Phase | Status | Evidence |
| --- | --- | --- |
| Contract initialization | this README, `scenario.toml`, checker, packages | Batch 1 dispatch 2026-11-04 |
| Implementation | done — package, baseline, checker, manifest adapter | `faber/`, `baseline/`, `checker.py`, `verify.py`, `perf.toml`, `perf_adapter.py` |
| Correctness | verified — 9 complete-output cases, corruption + invalid CLI rejected, oracle attachment run-verified twice | `receipts/2026-11-05-exploratory/verification.json` |
| Measurement (exploratory) | done — 3 sizes × interleaved pairs, AC, full-output checks | `receipts/2026-11-05-exploratory/benchmark-*/` |
| Measurement (final) | open — requires quiet reserved window per PLAN §4 | — |

Record start/sync SHAs, actual commands and elapsed times, blockers, artifact
identity and commit hashes below as work proceeds.

- Branch `peer/fix-perf-batch1`, start commit `95b7380c9c` (dispatch base).
- Compiler: `cargo build -p faber` PASS (2m13s, worktree-local target).
- `verify.py --all-sizes`: PASS, 9 cases, ~5 s.
- Benchmarks: smoke 15.8 s / medium 5.5 s / large 44.8 s wall, all
  `verified-exploratory`, power AC only.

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
