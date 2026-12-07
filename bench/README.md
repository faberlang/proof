# Corpus benchmarks

Fixed-work Faber programs whose run time is the measurement. Each case does a
set amount of deterministic work and prints a checksum. The checksum is the
case's oracle: when a target passes, it ran the same Faber logic as every other
passing target, so their times are comparable.

The goal is breadth: many small programs, each exercising one language or
runtime feature, timed on every target. Finding the heaviest workload or the
fastest possible code is not the goal, though a slow cell points at where to
look. Every case is sized to run about 2 s on Python, the slowest target, on
AC power in high-power mode, so
the faster targets run in tens of milliseconds and the whole suite stays quick.
Where the `python` target cannot run a case (tensors, JSON, queues), the work
is sized so the independent Python oracle takes about 2 s instead.
`runtime-startup` does no work: it is the per-target startup baseline to
subtract from the other cells when reading small times.

The three workloads with an `origin` header are small versions of
`simulations/bio-align`, `bench-gpu/numba-heat2d` and the
`bench-gpu` dot-product projects; those projects compare Faber against
outside tools, while this suite compares targets.

Cases are grouped by feature: each names a `category`, and `corpus.toml`'s
`[domains]` table puts every category in one domain, so `--domain` or
`--category` runs a slice.

| Domain | Case | What it stresses | Work |
| --- | --- | --- | --- |
| numerics | [integer-collatz](integer-collatz/main.fab) | integer `/`, `%`, branches, a `while` loop | 8.4 M loop steps |
| numerics | [integer-inf](integer-inf/main.fab) | unbounded `inf` addition and multiplication | 470 K big additions, 14 K big multiplications |
| numerics | [int-depth-0](int-depth-0/main.fab) | integer assignment with no arithmetic: the expression-depth baseline | 9,006,001 iterations, 0 chained additions |
| numerics | [int-depth-1](int-depth-1/main.fab) | one chained integer addition per iteration | 9,006,001 iterations, 1 chained addition |
| numerics | [int-depth-2](int-depth-2/main.fab) | two chained integer additions per iteration | 9,006,001 iterations, 2 chained additions |
| numerics | [int-depth-3](int-depth-3/main.fab) | three chained integer additions per iteration | 9,006,001 iterations, 3 chained additions |
| numerics | [int-depth-4](int-depth-4/main.fab) | four chained integer additions per iteration | 9,006,001 iterations, 4 chained additions |
| numerics | [int-operand-mod](int-operand-mod/main.fab) | remainder-only operand ladder control | 20 M iterations |
| numerics | [int-operand-var](int-operand-var/main.fab) | addition of another int variable | 20 M iterations |
| numerics | [int-operand-const](int-operand-const/main.fab) | addition of a literal constant | 20 M iterations |
| numerics | [int-operand-counter](int-operand-counter/main.fab) | addition of the loop counter | 20 M iterations |
| numerics | [int-operand-times](int-operand-times/main.fab) | multiplication by a literal constant | 20 M iterations |
| numerics | [int-operand-u64](int-operand-u64/main.fab) | addition of a converted u64 variable; also updates u | 20 M iterations |
| numerics | [float-mandelbrot](float-mandelbrot/main.fab) | `f64` multiply-add and compare | 250 K points, up to 200 iterations each |
| numerics | [float-nbody](float-nbody/main.fab) | `f64` with `√` over lists | 116 K steps of 6 body pairs |
| numerics | [decimal-ledger](decimal-ledger/main.fab) | `d64` multiply, sums, compares | 450 K ledger lines |
| numerics | [bits-xorshift](bits-xorshift/main.fab) | `b64` `⊻ ⇐ ⇒` and `↦` | 3.4 M generator steps |
| numerics | [policy-wrapping-hash](policy-wrapping-hash/main.fab) | `wrapping<u32>` store reduction (FNV-1a) | 2.7 M bytes |
| numerics | [policy-saturating-blend](policy-saturating-blend/main.fab) | `saturating<u8>` list element stores | 4.1 M clamped stores |
| numerics | [policy-trapping-narrow](policy-trapping-narrow/main.fab) | range-checked stores into `u16`, `u8`, `i32` | 10.4 M checked stores |
| tensors | [tensor-elementwise](tensor-elementwise/main.fab) | host `tf64` `+`, `-`, scalar lift and `.sum()` | 4,400 rounds over 4,096 elements |
| tensors | [tensor-matmul](tensor-matmul/main.fab) | host matrix product `·` on `tf64[64, 64]` | 78.6 M multiply-adds |
| text | [text-concat-format](text-concat-format/main.fab) | `+` and `"§"(…)` templates | 2 M lines |
| text | [text-split-wordcount](text-split-wordcount/main.fab) | `split` and a `map<string, int>` | 3 M words |
| text | [text-char-scan](text-char-scan/main.fab) | `for from` over a string's chars | 10.3 M chars |
| text | [json-roundtrip](json-roundtrip/main.fab) | `norma:json` parse, decode to a class, encode, stringify | 20 K documents |
| text | [regex-record-scan](regex-record-scan/main.fab) | regex `find_all`, capture extraction, and match-span accounting | 128 generated records × 400 scans (154 K matches) |
| collections | [list-sieve](list-sieve/main.fab) | indexed `list<bool>` reads and stores | one sieve of 4 M flags |
| collections | [list-copy-share](list-copy-share/main.fab) | `copy` versus a shared bind | 64 K copies of 1,000 values |
| collections | [list-sort](list-sort/main.fab) | `list<int>` append and in-place sort | 4 M values |
| collections | [sort-keyed-records](sort-keyed-records/main.fab) | `sort via asc/desc` with a key body | 280 sorts of 20 K records |
| collections | [map-histogram](map-histogram/main.fab) | `map<int, int>` reads and stores | 5 M updates |
| collections | [set-membership](set-membership/main.fab) | `set<int>` add and `has` | 4 M inserts, 4 M tests |
| collections | [queue-fifo](queue-fifo/main.fab) | `queue<int>` append and `remove_first` | 6 M appends and removals |
| collections | [queue-priority](queue-priority/main.fab) | a binary min-heap over a pre-sized `list<int>`: sift-up insert, sift-down extract | 4,096 inserts, 1.5 M extract-and-insert rounds (34.2 M swap levels) |
| types | [genus-particles](genus-particles/main.fab) | class objects, `mut` fields, methods | 18 M method calls |
| types | [union-shapes](union-shapes/main.fab) | a union dispatched with `match` | 7 M dispatches |
| types | [optional-lookup](optional-lookup/main.fab) | `T ∪ none`, `get`, `coalesce`, `?.` | 2.6 M lookups |
| control | [call-fibonacci](call-fibonacci/main.fab) | function calls (recursive `fib(34)`) | 18.5 M calls |
| control | [recursion-tree](recursion-tree/main.fab) | recursive build and walk of class nodes | 100 trees of 32,767 nodes |
| control | [error-channel](error-channel/main.fab) | `⇥`, `throw`, `do`/`catch`, `⊥` | 4.8 M failable calls |
| control | [closure-variable-callback](closure-variable-callback/main.fab) | closure-valued callbacks passed to `map`, `filter`, and `reduce` | one four-element pass through each method |
| control | [closure-pipeline](closure-pipeline/main.fab) | closures as values; `map`, `filter`, `reduce` | 5 M calls, 350 pipeline passes |
| control | [async-await-chain](async-await-chain/main.fab) | async postures: `promise<int>` creation, `↢` await-bindings | 7 M rounds, 14 M awaited steps |
| parallel | [thread-host-map](thread-host-map/main.fab) | a host `for … thread` loop over independent lanes (runs sequentially on every target today) | 13.8 M steps over 512 lanes |
| parallel | [loop-host-map](loop-host-map/main.fab) | the same work as thread-host-map in a plain host loop: its baseline | 13.8 M steps |
| parallel | [lanes-compute](lanes-compute/main.fab) | a compute-bound lane kernel on the CPU device | 2 launches of 4,096 lanes × 20,000 steps |
| parallel | [lanes-memory](lanes-memory/main.fab) | a memory-bound lane kernel | 200 launches of 1 M lanes × 1 step |
| parallel | [lanes-small](lanes-small/main.fab) | launch overhead: tiny kernels where threads lose | 20,000 launches of 100 lanes |
| runtime | [runtime-startup](runtime-startup/main.fab) | process startup: `main { print 0 }` | none |
| workloads | [workload-smith-waterman](workload-smith-waterman/main.fab) | affine-gap local alignment (integer dynamic programming) | 2.7 M cells |
| workloads | [workload-heat2d](workload-heat2d/main.fab) | five-point heat stencil on a flat `list<f64>` | 1,200 sweeps of 64 × 64 |
| workloads | [workload-dot](workload-dot/main.fab) | integer and `f64` dot products | 6,800 × 2 × 1,000 |
| workloads | [workload-life](workload-life/main.fab) | Game of Life on a wrapped grid | 420 generations of 4,096 cells |
| workloads | [workload-bfs](workload-bfs/main.fab) | breadth-first shortest paths on a maze | 78 searches of about 7 K cells |
| workloads | [workload-nqueens](workload-nqueens/main.fab) | recursive backtracking (N-queens, N = 11) | 3 solves |
| workloads | [workload-bytecode](workload-bytecode/main.fab) | a stack-machine interpreter (`switch` dispatch) | 5.4 M instructions |
| workloads | [workload-raytrace](workload-raytrace/main.fab) | ray tracing with classes, `f64` and `√` | 72 frames of 160 × 120 |

The oracles were computed independently in Python, not taken from a Faber run.

## Running

Correctness on one target, like any corpus suite:

```bash
target/debug/faber corpus bench --target c
```

Timings across targets, with a release `faber` (the script's default binary).
The `python` target needs Python 3.10 or newer as `python3` on `PATH` (the
emitted code uses `match` and `X | Y` types); on macOS put Homebrew's first:

```bash
cargo build --release -p faber
PATH=/opt/homebrew/bin:$PATH target/release/faber perf bench
target/release/faber perf bench --targets clif-jit,c --reps 9 --json /tmp/bench.json
target/release/faber perf --compare /tmp/base.json /tmp/cand.json
```

The script lets `faber corpus` build and verify each target, then re-runs the
exact command the harness ran for each passing case, one case at a time, with
one warm-up and N timed runs. Every timed run must exit 0 with unchanged
stdout. It prints the median wall time in milliseconds and the ratio to the
fastest target for that case, plus a geometric-mean ratio per target.

A run whose 1-minute load average is above `--max-load` (default
`max(2.0, cpus/2)`) at the start or the end is refused and exits 2 without
recording anything: a contaminated measurement is refused, never recorded.
Both gates are read at idle
moments: the harness's own timed work raises the load average, so each gate
first waits, bounded, for the average to settle at or under the gate once
the harness is idle (a run started back-to-back after another settles the
start gate the same way); a load that never settles is real contention and
still refuses. A host that reports no load average at all runs only under an
explicit `--max-load`, which the receipt records as `null` loads. Raise
`--max-load` only knowing the receipt records it.

## What the numbers include

- **Optimized builds.** The harness default recipes are correctness builds
  for several targets, so `corpus.toml` overrides them: Rust sets
  `release = true` (`cargo build --release`), C builds with `-O2` and no sanitizers, Swift with `-O`.
  Go, CLIF (Cranelift `opt_level = speed`), TypeScript and Python use the
  harness defaults.
- **`clif-jit` is timed as `faber run`.** It is the default CPU engine for
  running a program without building it, so it is a key column. Its time is
  one `faber run --target clif-jit` process: compile, JIT-link and run. It
  therefore includes the compiler, which is why the script defaults to a
  release `faber` and warns about a debug one. The built targets' times
  exclude their build.
- **Process startup.** Times are whole-process wall time, so `node` and
  `python3` start-up is included, as a user would pay it. At tens of
  milliseconds on the fast targets, startup is a visible share; compare those
  columns with that in mind.
- **Host state.** The 1-minute load average is gated (`--max-load`, default
  `max(2.0, cpus/2)`): above it at the start or the end the run is refused
  and nothing is recorded. The receipt carries the git revision, the timed
  faber binary's hash, the host identity, the load at both ends, and a fixed
  compute probe timed at both ends. Comparing two receipts means reading
  their probes as the machine factor; a factor beyond a few percent means the
  two runs are not comparable and the answer is to re-measure, never to
  divide the case times by one global factor. A 2026-11-09 droplet
  comparison that applied a single 1.08 factor this way read list-copy-share,
  text-split-wordcount and integer-collatz as 1.2-1.3x slower; their
  artifacts were identical between the two revisions, and the drift was the
  host.
- **Power.** The script records the power source, battery charge and
  `powermode` (macOS `pmset`) at the start and the end, prints both under the
  table and in the JSON, and warns when they differ. Battery and low-power
  runs are slower; compare only runs on the same power state.
- **Thread axis.** For each `clif-jit` case that passes, the script also times
  `faber run --target clif-jit --device cpu --threads N` for each N in
  `--threads` (default `1,8`) and shows `clif-jit@N` columns; every run must
  print the verified output. Lane kernels split across the workers, so the
  `lanes-*` columns show the parallel gain, and `lanes-small` shows where
  threads cost more than they save. Host loops do not use the workers today,
  so `thread-host-map` and its plain twin `loop-host-map` read the same; they
  are the baseline for parallel host loops when those land. The other targets
  take no thread count at run time and are timed once.
- **One run at a time per checkout.** Case work directories under
  `target/corpus/` are numbered by position, so another `faber corpus` run on
  this suite and target overwrites the programs being timed.

Every target judges the same case-owned checksum and exit oracle. A target may
refuse a construct by its declared capability name; the report then says `refused`.
Output mismatches, wrong exits, and timeouts are failures, never expected failures.
Runtime observations stay in run logs outside git; compare a run with an ancestor
run rather than recording per-case target outcomes in source.

`runner` is not a default target: it is the reference engine, not a speed
claim. `faber perf --compare <base.json> <cand.json>` compares two benchmark
JSON receipts between revisions, with keep-or-discard verdicts.

## Adding a case

- One directory per case with a `main.fab`. Its header names `locale`, a
  `category` from the `[domains]` table, a `summary` naming the feature, and
  the amount of `work`.
- Exercise one feature in a hot loop. Generate the input inside the program:
  no files, stdin or arguments. For pseudo-random data use Park–Miller,
  `seed ← seed * 48271 % 2147483647`, whose intermediates stay below 2^53.
- Print a checksum of integers or short lines, never raw floats, and compute
  it in a separate plain Python program written from the algorithm, not from
  Faber's emitted Python.
- Size the work so the `python` target runs it in about 2 s.
- Run it on every target. Never change the program to avoid a target's bug,
  unless the failing construct is incidental to the feature under test. A
  target may refuse a construct by its declared capability name; the report
  says `refused`. Do not pin per-target outcomes in the header.

## 2026-11-29, Apple M5 Max, AC power (powermode 2): `faber shell` (`edge 9bf148f61c`) vs. `python` target (`Python 3.15.2`)

Cold-start script-vs-script comparison on `proof` `eace529` using `faber-edge`
(`faber 1.26.0`, commit `9bf148f61cf4bbd2cf234a955b33e66213813981`) and CPython
`3.15.2`: `faber shell <case>/main.fab` vs. `python3 <emitted>.py` (emitted via
`faber emit --target python`), 1 discarded warmup + 3 interleaved timed reps per
case, stdout oracle checked on every run. Power remained `AC Power, powermode 2`
at start and end.

> **Important methodological note:** The `python` column below times **Faber's
> own `python` compilation target**, not hand-written idiomatic Python. Because
> `radix-hir-python` preserves Faber's exact checked `i64` trapping semantics,
> it wraps arithmetic in `_faber_store(_faber_int(...))` / `_faber_div` /
> `_faber_mod`, allocates `lambda` closures in `_faber_conv_trap(lambda: ...)`,
> emits pure-Python `_FaberTensor.lift` loops for tensors, and calls
> `__import__("asyncio")` inside hot loops. On scalar loops this makes emitted
> Python ~1.4×–3.3× slower than idiomatic Python (see calibration table below).

**Summary:** 51/51 cases pass on `faber shell` (48 default `--device auto`, 3
`f64`-kernel `lanes-*` cases with `--device cpu`). Cold startup is at parity
(`runtime-startup`: **14.5 ms** `faber shell` vs. **13.8 ms** `python3`). Across
44 completed head-to-head pairs, `faber shell` median speedup over the `python`
target is **20.4×** (geomean **19.0×**), plus 2 `lanes-*` cases where emitted
Python timed out at >60 s.

| Case | `faber shell` (ms) | `python` target (ms) | Target / `faber shell` | Note |
| --- | ---: | ---: | ---: | --- |
| `lanes-memory` | 231.5 | >60,000 | >259× | `--device cpu` (`f64` kernel); Python timed out |
| `async-await-chain` | 132.9 | 14,903.4 | 112.1× | Emitted Python calls `__import__("asyncio")` per iter |
| `tensor-elementwise` | 368.4 | 37,091.4 | 100.7× | Emitted Python uses `_FaberTensor.lift` loops |
| `bits-xorshift` | 30.4 | 2,865.8 | 94.4× | Emitted Python allocates 2 `lambda`s/iter |
| `queue-priority` | 310.5 | 21,836.3 | 70.3× | |
| `lanes-small` | 867.2 | >60,000 | >69× | `--device cpu` (`f64` kernel); Python timed out |
| `policy-wrapping-hash` | 28.0 | 1,740.9 | 62.2× | |
| `error-channel` | 51.5 | 2,630.2 | 51.1× | |
| `policy-trapping-narrow` | 42.9 | 1,966.6 | 45.8× | |
| `float-nbody` | 41.7 | 1,800.5 | 43.2× | |
| `policy-saturating-blend` | 27.2 | 1,161.8 | 42.7× | |
| `workload-bytecode` | 51.0 | 2,092.1 | 41.0× | |
| `workload-heat2d` | 52.4 | 2,146.1 | 41.0× | |
| `workload-bfs` | 48.8 | 1,821.6 | 37.3× | |
| `workload-raytrace` | 60.2 | 2,095.7 | 34.8× | |
| `workload-dot` | 50.2 | 1,734.6 | 34.6× | |
| `integer-collatz` | 40.8 | 1,362.8 | 33.4× | |
| `workload-life` | 56.1 | 1,832.2 | 32.7× | |
| `float-mandelbrot` | 54.0 | 1,598.8 | 29.6× | |
| `workload-nqueens` | 58.4 | 1,597.4 | 27.4× | |
| `loop-host-map` | 77.2 | 1,859.9 | 24.1× | |
| `lanes-compute` | 46.5 | 1,102.3 | 23.7× | `--device cpu` (`f64` kernel) |
| `list-sieve` | 63.3 | 1,475.0 | 23.3× | |
| `call-fibonacci` | 83.2 | 1,757.2 | 21.1× | |
| `call-chain` | 41.1 | 806.7 | 19.6× | |
| `integer-loop` | 32.3 | 569.7 | 17.6× | |
| `optional-lookup` | 97.6 | 1,668.2 | 17.1× | |
| `union-shapes` | 94.4 | 1,575.3 | 16.7× | |
| `float-accum` | 33.3 | 552.5 | 16.6× | |
| `workload-smith-waterman` | 113.9 | 1,764.7 | 15.5× | |
| `map-histogram` | 107.6 | 1,641.6 | 15.3× | |
| `lista-fold` | 25.8 | 377.8 | 14.6× | |
| `decimal-ledger` | 114.4 | 1,638.4 | 14.3× | |
| `genus-particles` | 153.2 | 2,150.5 | 14.0× | |
| `list-sort` | 163.5 | 1,959.0 | 12.0× | |
| `closure-pipeline` | 225.1 | 2,580.4 | 11.5× | |
| `list-copy-share` | 192.2 | 2,203.3 | 11.5× | |
| `text-char-scan` | 166.8 | 1,913.6 | 11.5× | |
| `sort-keyed-records` | 190.3 | 1,849.1 | 9.7× | |
| `set-membership` | 255.5 | 2,288.6 | 9.0× | |
| `text-concat-format` | 164.6 | 1,431.7 | 8.7× | |
| `recursion-tree` | 250.1 | 2,082.6 | 8.3× | |
| `text-split-wordcount` | 373.9 | 1,856.4 | 5.0× | |
| `closure-variable-callback` | 24.3 | 24.3 | 1.0× | Startup-bound |
| `runtime-startup` | 14.5 | 13.8 | 0.95× | Cold startup floor |
| `integer-inf` | 2,622.3 | 2,154.3 | 0.82× | CPython `PyLong` faster than `handroll::Magnus` |
| `tensor-matmul` | 30.9 | — | — | `python` target unsupported |
| `regex-record-scan` | 52.5 | — | — | `python` target oracle mismatch |
| `thread-host-map` | 77.5 | — | — | `python` target unsupported |
| `queue-fifo` | 121.1 | — | — | `python` target unsupported |
| `json-roundtrip` | 373.7 | — | — | `python` target runtime `TypeError` |

### Idiomatic hand-written Python calibration (3 cases, `Python 3.15.2`, same session)

To separate `radix-hir-python` wrapper overhead from genuine JIT-vs-CPython
speedup, three cases were also timed against clean hand-written idiomatic Python
3.15.2 (same checksums; adding ~14 ms CPython startup for cold-start parity):

| Case | `faber shell` (ms) | Idiomatic Python 3.15 (ms) | Emitted `python` target (ms) | vs. Idiomatic Python |
| --- | ---: | ---: | ---: | ---: |
| `integer-collatz` | 40.8 | ~605 *(591 compute + 14 startup)* | 1,362.8 | **14.8× faster** |
| `bits-xorshift` | 30.4 | ~888 *(874 compute + 14 startup)* | 2,865.8 | **29.2× faster** |
| `list-sort` | 163.5 | ~1,422 *(1,408 compute + 14 startup)* | 1,959.0 | **8.7× faster** |

Compiler opportunities surfaced:
- **`handroll::Magnus` (`integer-inf`, 0.82×):** the only case slower than
  CPython (`PyLong` is 22% faster).
- **String/collection runtime overhead:** `text-split-wordcount` (5.0×),
  `recursion-tree` (8.3×), `text-concat-format` (8.7×), `set-membership` (9.0×).
- **`radix-hir-python` codegen:** hoists `import asyncio` instead of calling
  `__import__("asyncio")` per iteration; avoid per-iteration `lambda` allocation
  in `_faber_conv_trap`; fix `json-roundtrip` (`TypeError`) and
  `regex-record-scan` (oracle mismatch).

## 2026-12-02, Apple M5 Max, AC power (powermode 2): `faber 1.28.0` cross-target sweep

Commands run sequentially on `proof` `30df04c` (`macOS 27.2.1`, `Apple M5 Max`, `AC Power`, `powermode 2`, `faber 1.28.0`, `Homebrew clang 23.1.5`, `rustc 1.99.1`, `go 1.27.3`, `Apple Swift 6.4.2`, `Node.js v24.22.1` / `tsc 6.0.3`, `Python 3.15.2`):

```bash
./scripta/check-smoke --device cpu
"$FABER_BIN" perf bench
PATH="/opt/homebrew/bin:$PATH" "$FABER_BIN" perf bench \
  --targets c,rust,clif-jit,go,swift,ts,python \
  --json /tmp/proof-bench-v1.28.0-bench.json
```

- **CPU smoke gate:** `[bench/cpu] corpus clif-jit summary: 51 case(s): 51 passed, 0 refused, failed: 0 [pass]`.
- **Standalone `clif` AOT target diagnostic:** Bare `faber perf bench` fails on `clif` (`bench/corpus.toml`'s 4th default target) when using the published standalone binary outside a compiler source checkout: `standard target clif needs the build checkout (scripta/clif-link and runtime/clif are not embedded); pin [targets.clif] in corpus.toml` (`error: corpus clif: produced no case rows ()`).
- **7-target sweep (`warmup = 1`, `repetitions = 5`, `threads = [1, 8]`):** 1-minute load average `5.69` at start, `2.04` at end (`max_load = 9.0`); `AC Power, powermode 2` throughout.

| Target | Passed | Refused | Failed | Geomean ratio | Non-passing cells & diagnostics |
| --- | ---: | ---: | ---: | ---: | --- |
| `go` | 49 / 51 | 2 | 0 | **1.32×** | Refused: `json-roundtrip` (`CODEGEN001:go_type_assertion_concrete_source_unsupported_not_yet`), `thread-host-map` (`CODEGEN001:emitted_kernel_parallel_lowering_unavailable_not_yet`) |
| `clif-jit@1` | 51 / 51 | 0 | 0 | **1.93×** | — |
| `clif-jit@8` | 51 / 51 | 0 | 0 | **1.96×** | — |
| `clif-jit` | 51 / 51 | 0 | 0 | **2.00×** | — |
| `ts` | 50 / 51 | 0 | 1 | **6.33×** | Failed: `regex-record-scan` (`stdout mismatch`) |
| `rust` | 50 / 51 | 0 | 1 | **6.71×** | Failed: `set-membership` (`rustc E0308: mismatched types` on `&((...) as i64)`) |
| `c` | 48 / 51 | 3 | 0 | **7.56×** | Refused (`CODEGEN001:c_target_unsupported_not_yet`): `async-await-chain`, `integer-inf`, `json-roundtrip` |
| `swift` | 45 / 51 | 4 | 2 | **20.60×** | Refused: `async-await-chain` (`CODEGEN001:swift_promissum_unsupported_not_yet`), `json-roundtrip` (`CODEGEN001:swift_import_unsupported_not_yet`), `tensor-elementwise` & `tensor-matmul` (`CODEGEN001:swift_type_unsupported_not_yet`); Failed: `integer-inf` (`timeout >120s`), `regex-record-scan` (`stdout mismatch`) |
| `python` | 44 / 51 | 3 | 4 | **22.03×** | Refused (`CODEGEN001:python_target_unsupported_not_yet`): `queue-fifo`, `tensor-matmul`, `thread-host-map`; Failed: `json-roundtrip` (exit 1 runtime error), `lanes-memory` & `lanes-small` (`timeout >120s`), `regex-record-scan` (`stdout mismatch`) |
| `clif` | 0 / 51 | 0 | 51 | — | Standalone binary lacks embedded `scripta/clif-link` and `runtime/clif` |

Median wall time in milliseconds (with ratio to fastest target on each row):

| Case | `c` | `rust` | `clif-jit` | `clif-jit@1` | `clif-jit@8` | `go` | `swift` | `ts` | `python` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `async-await-chain` | refused | 1,372.1 (13.8×) | 101.4 (1.0×) | 100.8 (1.0×) | 99.1 (1.0×) | 111.1 (1.1×) | refused | 1,436.6 (14.5×) | 9,040.3 (91.2×) |
| `bits-xorshift` | 185.6 (12.0×) | 169.9 (10.9×) | 24.4 (1.6×) | 23.7 (1.5×) | 21.3 (1.4×) | 15.5 (1.0×) | 301.2 (19.4×) | 261.0 (16.8×) | 793.8 (51.1×) |
| `call-chain` | 159.0 (8.8×) | 96.4 (5.3×) | 30.3 (1.7×) | 30.3 (1.7×) | 30.3 (1.7×) | 18.0 (1.0×) | 393.9 (21.8×) | 105.7 (5.9×) | 443.1 (24.5×) |
| `call-fibonacci` | 367.3 (6.0×) | 312.8 (5.1×) | 63.4 (1.0×) | 63.3 (1.0×) | 61.6 (1.0×) | 88.3 (1.4×) | 1,859.3 (30.2×) | 160.4 (2.6×) | 1,308.4 (21.2×) |
| `closure-pipeline` | 508.7 (8.9×) | 370.8 (6.5×) | 167.5 (2.9×) | 167.2 (2.9×) | 167.2 (2.9×) | 57.3 (1.0×) | 1,702.8 (29.7×) | 180.8 (3.2×) | 1,649.0 (28.8×) |
| `closure-variable-callback` | 12.5 (4.6×) | 3.2 (1.2×) | 15.3 (5.6×) | 15.3 (5.6×) | 15.2 (5.6×) | 5.2 (1.9×) | 2.7 (1.0×) | 65.1 (23.8×) | 17.8 (6.5×) |
| `decimal-ledger` | 285.2 (3.4×) | 275.5 (3.3×) | 85.5 (1.0×) | 83.0 (1.0×) | 85.6 (1.0×) | 350.1 (4.2×) | 684.6 (8.2×) | 416.7 (5.0×) | 1,033.5 (12.4×) |
| `error-channel` | 200.2 (5.3×) | 89.9 (2.4×) | 43.2 (1.1×) | 37.9 (1.0×) | 37.9 (1.0×) | 40.5 (1.1×) | 1,071.8 (28.3×) | 194.5 (5.1×) | 1,046.0 (27.6×) |
| `float-accum` | 35.5 (2.9×) | 33.3 (2.8×) | 25.3 (2.1×) | 25.3 (2.1×) | 25.3 (2.1×) | 12.1 (1.0×) | 135.8 (11.2×) | 73.9 (6.1×) | 122.4 (10.1×) |
| `float-mandelbrot` | 89.7 (3.0×) | 63.4 (2.1×) | 40.4 (1.4×) | 40.4 (1.4×) | 40.4 (1.4×) | 29.8 (1.0×) | 127.7 (4.3×) | 119.2 (4.0×) | 871.7 (29.3×) |
| `float-nbody` | 192.4 (25.0×) | 107.0 (13.9×) | 30.3 (3.9×) | 30.4 (3.9×) | 30.4 (3.9×) | 7.7 (1.0×) | 323.4 (41.9×) | 101.3 (13.1×) | 527.8 (68.5×) |
| `genus-particles` | 367.9 (4.0×) | 113.9 (1.2×) | 143.3 (1.5×) | 148.2 (1.6×) | 146.7 (1.6×) | 93.0 (1.0×) | 987.1 (10.6×) | 212.0 (2.3×) | 1,652.5 (17.8×) |
| `integer-collatz` | 108.8 (2.7×) | 161.8 (4.0×) | 40.4 (1.0×) | 40.4 (1.0×) | 40.3 (1.0×) | 45.5 (1.1×) | 1,682.1 (41.8×) | 181.8 (4.5×) | 728.5 (18.1×) |
| `integer-inf` | refused | 42,826.5 (43.2×) | 2,494.3 (2.5×) | 2,432.8 (2.5×) | 2,703.5 (2.7×) | 992.2 (1.0×) | fail | 990.6 (1.0×) | 1,906.3 (1.9×) |
| `integer-loop` | 51.3 (3.3×) | 130.8 (8.5×) | 30.3 (2.0×) | 30.3 (2.0×) | 30.4 (2.0×) | 15.3 (1.0×) | 410.6 (26.8×) | 91.1 (5.9×) | 344.7 (22.5×) |
| `json-roundtrip` | refused | 2,257.6 (18.3×) | 378.9 (3.1×) | 409.1 (3.3×) | 372.6 (3.0×) | refused | refused | 123.2 (1.0×) | fail |
| `lanes-compute` | 44.8 (1.4×) | 144.8 (4.6×) | 47.9 (1.5×) | 258.2 (8.1×) | 54.3 (1.7×) | 31.7 (1.0×) | 430.6 (13.6×) | 153.3 (4.8×) | 853.1 (26.9×) |
| `lanes-memory` | 24,085.2 (91.5×) | 24,776.3 (94.2×) | 263.1 (1.0×) | 531.2 (2.0×) | 277.9 (1.1×) | 28,924.6 (109.9×) | 70,584.5 (268.3×) | 52,526.5 (199.7×) | fail |
| `lanes-small` | 2,622.2 (39.2×) | 3,160.0 (47.2×) | 2,387.5 (35.7×) | 66.9 (1.0×) | 1,594.2 (23.8×) | 445.3 (6.7×) | 3,500.3 (52.3×) | 2,038.6 (30.5×) | fail |
| `list-copy-share` | 87.1 (5.7×) | 15.2 (1.0×) | 187.4 (12.3×) | 188.9 (12.4×) | 190.1 (12.5×) | 58.3 (3.8×) | 57.8 (3.8×) | 303.7 (19.9×) | 1,999.5 (131.2×) |
| `list-sieve` | 235.6 (12.2×) | 119.0 (6.2×) | 68.1 (3.5×) | 65.5 (3.4×) | 63.0 (3.3×) | 19.3 (1.0×) | 443.7 (23.0×) | 236.7 (12.3×) | 1,284.4 (66.5×) |
| `list-sort` | 784.7 (5.1×) | 1,921.5 (12.4×) | 154.9 (1.0×) | 154.8 (1.0×) | 161.2 (1.0×) | 412.6 (2.7×) | 3,178.7 (20.5×) | 1,701.1 (11.0×) | 1,492.5 (9.6×) |
| `lista-fold` | 57.4 (4.5×) | 86.2 (6.7×) | 25.3 (2.0×) | 25.0 (1.9×) | 25.3 (2.0×) | 12.9 (1.0×) | 329.0 (25.6×) | 84.0 (6.5×) | 216.9 (16.9×) |
| `loop-host-map` | 171.1 (2.5×) | 471.5 (7.0×) | 75.4 (1.1×) | 80.5 (1.2×) | 74.3 (1.1×) | 67.8 (1.0×) | 1,771.1 (26.1×) | 441.1 (6.5×) | 1,113.3 (16.4×) |
| `map-histogram` | 594.0 (7.0×) | 816.2 (9.6×) | 105.4 (1.2×) | 105.7 (1.2×) | 105.7 (1.2×) | 85.2 (1.0×) | 2,047.3 (24.0×) | 606.3 (7.1×) | 981.4 (11.5×) |
| `optional-lookup` | 226.0 (3.6×) | 190.9 (3.0×) | 95.4 (1.5×) | 100.1 (1.6×) | 95.6 (1.5×) | 62.8 (1.0×) | 1,845.9 (29.4×) | 336.6 (5.4×) | 838.3 (13.3×) |
| `policy-saturating-blend` | 277.5 (18.6×) | 216.2 (14.5×) | 27.1 (1.8×) | 25.4 (1.7×) | 25.3 (1.7×) | 14.9 (1.0×) | 605.3 (40.6×) | 94.0 (6.3×) | 523.5 (35.1×) |
| `policy-trapping-narrow` | 328.4 (8.1×) | 329.6 (8.2×) | 40.4 (1.0×) | 40.3 (1.0×) | 42.5 (1.1×) | 60.1 (1.5×) | 2,131.0 (52.8×) | 416.7 (10.3×) | 742.5 (18.4×) |
| `policy-wrapping-hash` | 171.0 (8.5×) | 104.4 (5.2×) | 30.1 (1.5×) | 30.4 (1.5×) | 30.4 (1.5×) | 20.0 (1.0×) | 552.8 (27.6×) | 269.4 (13.4×) | 556.3 (27.8×) |
| `queue-fifo` | 418.0 (8.3×) | 386.5 (7.7×) | 120.6 (2.4×) | 120.5 (2.4×) | 120.5 (2.4×) | 50.1 (1.0×) | 2,927.9 (58.5×) | 551.5 (11.0×) | refused |
| `queue-priority` | 3,344.1 (23.4×) | 2,260.8 (15.8×) | 299.3 (2.1×) | 291.8 (2.0×) | 307.2 (2.2×) | 142.7 (1.0×) | 7,936.8 (55.6×) | 1,115.5 (7.8×) | 13,263.0 (93.0×) |
| `recursion-tree` | 428.6 (5.0×) | 522.7 (6.1×) | 240.9 (2.8×) | 228.3 (2.7×) | 229.9 (2.7×) | 85.6 (1.0×) | 1,984.7 (23.2×) | 196.1 (2.3×) | 1,845.5 (21.6×) |
| `regex-record-scan` | 2,303.3 (54.5×) | 398.1 (9.4×) | 60.2 (1.4×) | 60.6 (1.4×) | 57.5 (1.4×) | 42.2 (1.0×) | fail | fail | fail |
| `runtime-startup` | 12.5 (4.7×) | 3.2 (1.2×) | 17.8 (6.7×) | 15.3 (5.8×) | 15.3 (5.8×) | 2.7 (1.0×) | 2.7 (1.0×) | 63.3 (23.8×) | 12.8 (4.8×) |
| `set-membership` | 476.2 (2.6×) | fail | 350.7 (1.9×) | 461.4 (2.5×) | 293.3 (1.6×) | 183.3 (1.0×) | 2,207.7 (12.0×) | 677.0 (3.7×) | 1,070.2 (5.8×) |
| `sort-keyed-records` | 1,361.8 (4.8×) | 2,058.2 (7.3×) | 282.1 (1.0×) | 288.1 (1.0×) | 344.0 (1.2×) | 429.9 (1.5×) | 6,511.1 (23.1×) | 1,018.2 (3.6×) | 1,144.8 (4.1×) |
| `tensor-elementwise` | 1,397.2 (13.7×) | 1,082.5 (10.6×) | 478.6 (4.7×) | 406.4 (4.0×) | 438.5 (4.3×) | 101.8 (1.0×) | refused | 483.5 (4.8×) | 35,154.9 (345.4×) |
| `tensor-matmul` | 412.1 (11.6×) | 190.6 (5.4×) | 35.4 (1.0×) | 35.4 (1.0×) | 35.7 (1.0×) | 47.5 (1.3×) | refused | 124.1 (3.5×) | refused |
| `text-char-scan` | 180.0 (5.6×) | 180.9 (5.7×) | 175.7 (5.5×) | 181.2 (5.7×) | 172.5 (5.4×) | 31.9 (1.0×) | 176.7 (5.5×) | 211.4 (6.6×) | 755.9 (23.7×) |
| `text-concat-format` | 1,351.0 (7.6×) | 653.2 (3.7×) | 178.1 (1.0×) | 182.8 (1.0×) | 196.2 (1.1×) | 343.8 (1.9×) | 1,278.8 (7.2×) | 726.7 (4.1×) | 763.5 (4.3×) |
| `text-split-wordcount` | 1,750.9 (5.5×) | 1,788.2 (5.6×) | 485.5 (1.5×) | 401.2 (1.3×) | 417.3 (1.3×) | 321.0 (1.0×) | 4,943.6 (15.4×) | 495.0 (1.5×) | 871.9 (2.7×) |
| `thread-host-map` | 173.2 (2.3×) | 469.6 (6.3×) | 75.7 (1.0×) | 75.0 (1.0×) | 81.0 (1.1×) | refused | 1,764.2 (23.5×) | 441.1 (5.9×) | refused |
| `union-shapes` | 331.4 (8.9×) | 200.5 (5.4×) | 118.0 (3.2×) | 119.3 (3.2×) | 122.9 (3.3×) | 37.0 (1.0×) | 688.3 (18.6×) | 201.0 (5.4×) | 1,254.1 (33.9×) |
| `workload-bfs` | 285.8 (9.7×) | 204.8 (6.9×) | 62.6 (2.1×) | 64.9 (2.2×) | 62.8 (2.1×) | 29.5 (1.0×) | 660.7 (22.4×) | 208.4 (7.1×) | 943.6 (32.0×) |
| `workload-bytecode` | 404.8 (11.8×) | 246.3 (7.2×) | 65.9 (1.9×) | 68.0 (2.0×) | 69.9 (2.0×) | 34.4 (1.0×) | 1,177.4 (34.3×) | 294.0 (8.6×) | 1,454.5 (42.3×) |
| `workload-dot` | 538.1 (14.4×) | 362.0 (9.7×) | 65.8 (1.8×) | 65.7 (1.8×) | 65.7 (1.8×) | 37.5 (1.0×) | 1,415.6 (37.8×) | 199.4 (5.3×) | 1,340.2 (35.8×) |
| `workload-heat2d` | 821.8 (18.5×) | 374.1 (8.4×) | 63.3 (1.4×) | 62.9 (1.4×) | 63.2 (1.4×) | 44.5 (1.0×) | 1,711.1 (38.4×) | 151.7 (3.4×) | 1,747.4 (39.3×) |
| `workload-life` | 641.6 (14.3×) | 435.1 (9.7×) | 68.1 (1.5×) | 68.2 (1.5×) | 70.8 (1.6×) | 44.9 (1.0×) | 2,111.7 (47.0×) | 201.1 (4.5×) | 1,376.1 (30.7×) |
| `workload-nqueens` | 258.5 (4.9×) | 353.6 (6.7×) | 73.3 (1.4×) | 70.7 (1.3×) | 70.8 (1.3×) | 52.6 (1.0×) | 1,211.4 (23.0×) | 216.7 (4.1×) | 1,240.2 (23.6×) |
| `workload-raytrace` | 200.3 (8.8×) | 201.4 (8.9×) | 78.7 (3.5×) | 67.7 (3.0×) | 73.4 (3.2×) | 22.8 (1.0×) | 655.5 (28.8×) | 156.4 (6.9×) | 1,300.5 (57.2×) |
| `workload-smith-waterman` | 785.5 (13.6×) | 457.8 (7.9×) | 136.1 (2.4×) | 117.2 (2.0×) | 117.5 (2.0×) | 57.9 (1.0×) | 1,959.5 (33.8×) | 221.1 (3.8×) | 1,610.9 (27.8×) |
| **geomean ratio** | **7.56×** (48/51) | **6.71×** (50/51) | **2.00×** (51/51) | **1.93×** (51/51) | **1.96×** (51/51) | **1.32×** (49/51) | **20.60×** (45/51) | **6.33×** (50/51) | **22.03×** (44/51) |

Notable findings on `faber 1.28.0`:
- **`clif-jit` passes 51/51 cases cleanly** with a `2.00×` geomean ratio against the fastest AOT target per case (**11.0× faster** than the `python` target geomean across passing rows), even though `clif-jit` includes cold compilation + JIT linking inside each measurement.
- **Emitted `python` improved ~1.5×–3.3× on scalar/async loops vs. `1.26.0`:** `bits-xorshift` (`2,865.8 → 793.8 ms`, 3.61× faster), `error-channel` (`2,630.2 → 1,046.0 ms`, 2.51×), `policy-trapping-narrow` (`1,966.6 → 742.5 ms`, 2.65×), `integer-collatz` (`1,362.8 → 728.5 ms`, 1.87×), and `async-await-chain` (`14,903.4 → 9,040.3 ms`, 1.65×).
- **New / remaining target defects surfaced:** `rust` fails to compile `set-membership` (`rustc E0308` type mismatch on `&((...) as i64)`), `regex-record-scan` mismatches stdout on `swift`, `ts`, and `python`, and `json-roundtrip` still exits 1 at runtime on `python`.

## 2026-12-07, Apple M5 Max, AC power: `faber 1.32.0` integer expression-depth ladder (`clif-jit`)

Command: `faber perf bench --library-home "$RADIX_LIB" --targets clif-jit --threads 1 --case int-depth-0/main.fab,int-depth-1/main.fab,int-depth-2/main.fab,int-depth-3/main.fab,int-depth-4/main.fab --warmup 1 --reps 5 --max-load 20`, run on `proof` `7ed4356` with the full `faber 1.32.0` build (`ff552cbfca8937a4`), host Apple M5 Max (macOS 27.2.1, 18 CPUs), AC power (`lowpowermode 0`), 1-minute load average 15.70 at start and 15.96 at end.

Times are whole-process wall time in milliseconds, including compile, JIT-link and run, as the suite's `clif-jit` column measures it. Each cell is the median of five timed runs after one warm-up.

| Case | `clif-jit` (ms) |
| --- | ---: |
| `int-depth-0` | 142.2 |
| `int-depth-1` | 145.2 |
| `int-depth-2` | 149.1 |
| `int-depth-3` | 146.1 |
| `int-depth-4` | 148.9 |

The per-addition cost `(time at depth k − time at depth 0) / k` is 3.0, 3.5, 1.3 and 1.7 ms at depths 1 to 4.

## 2026-12-07, Apple M5 Max, AC power: `faber 1.32.0` integer operand ladder (`clif-jit`)

Command: `faber perf bench --library-home "$RADIX_LIB" --targets clif-jit --threads 1 --case int-operand-mod/main.fab,int-operand-var/main.fab,int-operand-const/main.fab,int-operand-counter/main.fab,int-operand-times/main.fab,int-operand-u64/main.fab --warmup 1 --reps 5 --max-load 30`, using the full prebuilt `faber 1.32.0` build (`a88e327b97a0e995`) on macOS 27.2.1, 18 CPUs, AC power (`lowpowermode 0`). The 1-minute load average was about 21.5 at the start and 20.2 at the end; the raised load limit and shared host make these measurements indicative rather than a controlled comparison.

Times are median whole-process wall time in milliseconds, including compile, JIT-link and run, over five runs after one warm-up.

| Case | `clif-jit` (ms) |
| --- | ---: |
| `int-operand-mod` | 192.1 |
| `int-operand-var` | 236.5 |
| `int-operand-const` | 195.1 |
| `int-operand-counter` | 200.0 |
| `int-operand-times` | 201.9 |
| `int-operand-u64` | 11158.1 |

Compare each case with the control within a target; the `u64` case also updates `u` with two extra statements. The tested operation is deliberately separate from the remainder: folding them into one expression measures a different probe.
