# Counted inner loops in Metal lane kernels

This probe compares two implementations of the same 64-value, ordered
`f32` sum for each of 2,048 rows: a counted `for range` and explicit eight-load
batches followed by eight additions in source order. The counted range is
emitted as a hinted MSL `for`; the hand-unrolled variant has no loop to hint.
It uses one accumulator; no independent partial sums or reassociation are
used. The kernel is in the default/exact tier.

## Correctness and commands

The checked-in `BENCH = false` entry initializes the same deterministic,
order-sensitive values in every row: the first term is `16777216.0` and the
remaining 63 terms are `1.0`. These inputs make a reassociated sum distinguishable
from the source-ordered result, while remaining exactly representable as
individual `f32` values. It launches both kernels and prints all 2,048
outputs from each variant. The reference and Metal outputs match byte for byte
(4,096 lines):

```sh
faber run --device interpreter bench-gpu/metal-counted-lane-loops/probe.fab > reference.out
faber run --device metal bench-gpu/metal-counted-lane-loops/probe.fab > metal.out
cmp reference.out metal.out
```

`faber run` refuses to let the host half or a kernel fall back to the MIR
interpreter, so the Metal timing is always the native route. The inner `for range 0 ‥ 64`
binder is the bounded index witness for `parts[[i, k]]`; the probe checks
without `WARN033` or `SEM008`, and the checker is unchanged.

## Measurement

`time.sh` emits the same two kernel definitions with a minimal host entry,
then checks that the range loop has one hint immediately before a counted MSL
`for`. It makes a private copy of the probe with `BENCH = true`, then runs it
three times through the strict Metal route. Each process warms both pipelines,
then reports seven samples per variant. One sample is the average
monotonic-clock interval per dispatch across 24 repeated launches; allocation,
input initialization, pipeline creation and the initial warmup are outside the
timed intervals. These are route dispatch timings (including host dispatch and
device synchronization), not Metal GPU timestamp-counter measurements.

On the studio's **shared GPU** (M5 Max), 21 samples per variant gave these
medians and ratio:

| Variant | Median (ns/dispatch) |
| --- | ---: |
| Hinted counted range | 23,265 |
| Unhinted hand-unrolled | 20,557 |

The hinted/unhinted ratio is **1.132×** (hinted range / hand-unrolled), or
13.2% slower and within the requested 20% margin. Shared-GPU contention makes
this ratio noisy; it is the observed median from this run, not a general
throughput claim. Reproduce with
`FABER_BIN=/path/to/branch-built/faber bench-gpu/metal-counted-lane-loops/time.sh`.

## Emitted loop form

The source `for range` loop retains the visible trip count in Metal's counted
loop:

```metal
        #pragma clang loop unroll_count(8)
        for (l7 = 0; l7 < 64; ++l7) {
            // ordered scalar accumulation
        }
```

The hint does not alter the MIR iteration count or the order of scalar
accumulator updates. The benchmark's unhinted hand-unrolled variant also uses
one accumulator and performs no floating-point reassociation.
