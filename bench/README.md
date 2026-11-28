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
- Run it on every target. Pin a target failure in the header with its reason;
  never change the program to avoid a target's bug, unless the failing
  construct is incidental to the feature under test.
