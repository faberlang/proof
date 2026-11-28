# Native integer dot benchmark results (historical debug CLIF baseline)

**Correction after profiling:** the first-result latency column below came from
a multi-window process whose CLIF runtime buffers stdout until completion. It
is not startup latency. Warm timings remain valid. The corrected separate-process
measurements and optimized backend results are documented in [PROFILING.md](PROFILING.md).

These are exploratory measurements for the exact row-wise integer dot workload. Each size used three fresh processes per competitor and seven timed windows per process, interleaved serially. All runs used source commit `0aa446946d6bd326aee53e6e9e058661388d55ce` and compiler SHA256 `898a8781bbaa6485d6f2ee9107314ad633edb2b6cf2c8e13de11b24bafa4ccc8`.

| Size (batch × length) | Faber warm min / median / max (ns) | Numba warm min / median / max (ns) | Faber / Numba median time | Classification |
| --- | ---: | ---: | ---: | --- |
| Smoke (4 × 33) | 3,042 / 3,166 / 3,708 | 333 / 458 / 1,875 | 6.91×; Faber slower | Exploratory |
| Medium (16 × 8,191) | 2,406,791 / 2,601,042 / 2,786,000 | 11,709 / 12,916 / 16,500 | 201.38×; Faber slower | Exploratory |
| Large (64 × 131,072) | 160,510,959 / 166,715,708 / 170,955,333 | 695,583 / 746,083 / 1,732,584 | 223.45×; Faber slower | Exploratory |

Each summary uses 21 timing samples per competitor, pooled across the three processes. Every warmup and timed output vector in all six processes per size matched the independent arbitrary-precision integer oracle exactly. All runs were marked valid; the ratios remain exploratory because the host had no reserved quiet window.

The host was an Apple M5 Max with macOS 27.0.1 (arm64), 18 logical CPUs and 128 GiB of physical memory. Power was AC before and after all 18 process runs. One-minute load averages ranged from 3.1298828125 to 3.5234375 across the runs. The absence of a reserved quiet-host window means these results do not support final performance claims.

The warm timing covers the complete row-dot call and allocation of its output. It excludes input parsing, compilation, warmup, printing and correctness checks; inputs remain resident in memory. Numba includes its Python dispatcher, while Faber calls the compiled Faber function. Both compute loops are serial with thread pools capped at one. The workload uses no device transfers.

First-result latency is a separate fresh-process measure from launch through the first complete serialized result. It includes compiler/JIT or imports, input parsing and output delivery. This is a cold process start, not a cold machine or cold cache: OS file caches were not flushed. Peak RSS includes startup and parsing, so it does not measure compute-only memory. The table gives median first-result latency and the largest observed peak RSS across the three processes:

| Size | Faber first result (ms) | Numba first result (ms) | Faber max peak RSS (bytes) | Numba max peak RSS (bytes) |
| --- | ---: | ---: | ---: | ---: |
| Smoke | 518.142625 | 186.005042 | 72,155,136 | 108,576,768 |
| Medium | 575.105709 | 184.205166 | 89,653,248 | 109,199,360 |
| Large | 3,617.648917 | 295.84475 | 1,280,163,840 | 146,178,048 |

No CPU profile was collected. These measurements identify an observed timing gap for this implementation and workload; they do not establish its cause or support a language or compiler change proposal.

## Reproduction

Run from the root of this checkout with the pinned baseline interpreter:

```sh
target/performance/numba-integer-dot/venv/bin/python bench-gpu/numba-integer-dot/benchmark.py --size smoke --processes 3 --windows 7
target/performance/numba-integer-dot/venv/bin/python bench-gpu/numba-integer-dot/benchmark.py --size medium --processes 3 --windows 7
target/performance/numba-integer-dot/venv/bin/python bench-gpu/numba-integer-dot/benchmark.py --size large --processes 3 --windows 7
```

Detailed reports and complete receipts:

- Smoke: [report](evidence/2026-11-01-native/benchmarks/smoke/report.md) · [receipt](evidence/2026-11-01-native/benchmarks/smoke/receipt.json)
- Medium: [report](evidence/2026-11-01-native/benchmarks/medium/report.md) · [receipt](evidence/2026-11-01-native/benchmarks/medium/receipt.json)
- Large: [report](evidence/2026-11-01-native/benchmarks/large/report.md) · [receipt](evidence/2026-11-01-native/benchmarks/large/receipt.json)
