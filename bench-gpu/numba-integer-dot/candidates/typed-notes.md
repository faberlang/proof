# Typed integer-dot candidate

The source candidate is in `candidates/typed/{smoke,medium,large}/`. Each entry
uses the current ASCII input file and `process.argv()` argument order. It checks
that the file dimensions match that package, parses the same int32 values, and
builds static-shape int32 tensors before the timed loop. `dot_rows` reads the
matrix and vector through typed tensor indexing, accumulates into int64, and
returns one int64 per row. Output lines and `SAMPLE,<nanoseconds>` follow the
current package protocol. The three entries exist because this path needs
literal tensor extents.

## Correctness proof

No timing samples were collected.

- `target/debug/faber check bench-gpu/numba-integer-dot/candidates/typed/smoke` — pass.
- Smoke runner execution, with `windows=0`, exited 0. The pinned Python oracle reported 4 exact outputs.
- Medium runner execution, with `windows=0`, exited 0. The pinned Python oracle reported 16 exact outputs.

The exact commands used from the checkout root were:

```sh
timeout 30 target/debug/faber run --target runner bench-gpu/numba-integer-dot/candidates/typed/smoke -- bench-gpu/numba-integer-dot/evidence/2026-11-01-smoke/input.txt 0 > target/performance/numba-integer-dot/typed-candidate/static-smoke-runner.stdout 2> target/performance/numba-integer-dot/typed-candidate/static-smoke-runner.stderr
PYTHONDONTWRITEBYTECODE=1 target/performance/numba-integer-dot/venv/bin/python -c 'import sys; sys.path.insert(0,"bench-gpu/numba-integer-dot"); from check import check; print(check("bench-gpu/numba-integer-dot/evidence/2026-11-01-smoke/input.txt", "target/performance/numba-integer-dot/typed-candidate/static-smoke-runner.stdout"))'
PYTHONDONTWRITEBYTECODE=1 target/performance/numba-integer-dot/venv/bin/python -c 'import sys; sys.path.insert(0,"bench-gpu/numba-integer-dot"); from common import fixture; from pathlib import Path; fixture(Path("target/performance/numba-integer-dot/typed-candidate/medium-input.txt"), 16, 8191)'
timeout 30 target/debug/faber run --target runner bench-gpu/numba-integer-dot/candidates/typed/medium -- /home/user/work/faberlang/worktrees/perf-numba-integer-dot/target/performance/numba-integer-dot/typed-candidate/medium-input.txt 0 > target/performance/numba-integer-dot/typed-candidate/static-medium-runner.stdout 2> target/performance/numba-integer-dot/typed-candidate/static-medium-runner.stderr
PYTHONDONTWRITEBYTECODE=1 target/performance/numba-integer-dot/venv/bin/python -c 'import sys; sys.path.insert(0,"bench-gpu/numba-integer-dot"); from check import check; print(check("target/performance/numba-integer-dot/typed-candidate/medium-input.txt", "target/performance/numba-integer-dot/typed-candidate/static-medium-runner.stdout"))'
```

The checks printed `4` and `16`. These verify runner behavior only; they do not establish native performance.

## Native JIT blocker

The static smoke candidate passes `faber check`, but `faber run --target
clif-jit` exits 65 with `PKG001:clif-policy`. The minimal repro is
`candidates/typed/clif-repro/src/main.fab`: it declares an empty `ti32[2]`
tensor and reads one scalar element. Its `faber check` passes. The exact commands were:

```sh
target/debug/faber check bench-gpu/numba-integer-dot/candidates/typed/clif-repro
timeout 30 target/debug/faber run --target clif-jit bench-gpu/numba-integer-dot/candidates/typed/clif-repro
```

The run exits 65 and reports:

```text
error[PKG001:clif-policy] tool /home/user/work/faberlang/worktrees/perf-numba-integer-dot/bench-gpu/numba-integer-dot/candidates/typed/clif-repro
phase: tool
file: /home/user/work/faberlang/worktrees/perf-numba-integer-dot/bench-gpu/numba-integer-dot/candidates/typed/clif-repro
span: <none>
explain: faber explain PKG001
compilation failed
```

This prevents using the typed-tensor candidate with the scenario's current
`clif-jit` measurement command. A future issue should explicitly consider
admitting fixed-shape host tensor construction and indexed scalar access on
Clif JIT, with exact integer tests, or define a separate native typed-buffer
surface. No compiler or language changes were made here.

## CPU-kernel attempt

`candidates/typed/cpu/{smoke,medium}/` records a one-thread CPU-kernel attempt.
`faber check` rejects it before execution with `SEM008:nucleum_wide_intermediate`
and `SEM008:nucleum_trapping_store`; the kernel checker cannot prove the
scenario's input-value bound from unrestricted int32 tensor elements. No CPU
device run or timing was made. Relaxing those checks or narrowing the arithmetic
would change the proof, so this attempt is not presented as a correct candidate.

The parent reproduced the minimal policy refusal on the release compiler and
filed the alternatives for review in https://github.com/faberlang/radix/issues/22.
No language, proof policy or compiler changes were made.
