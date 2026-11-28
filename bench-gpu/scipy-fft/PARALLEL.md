# Secondary CPU parallel benchmark

This pass uses existing native Rust Faber conversations to distribute independent
FFT rows. It is separate from the primary single-thread pass and uses the same
float64 inputs, full complex output and independent correctness oracle.

For a compute budget W, use min(W,batch) balanced contiguous chunks. Start W−1
`@call 'fft:chunk'` conversations, compute the last chunk on the main thread,
then materialize replies in original row order. Budget 1 follows the direct
transform path. The budget is a `trapping<i64,1…8>` value validated before timing;
benchmark grid values are 1,2,4,8. Counts use quotient/remainder and incremental
boundaries instead of multiplying batch by worker index.

The task runtime starts one OS thread per local handler. The compute budget
counts the main thread plus handler workers; idle/router/helper threads are not
included and their live counts are unmeasured. This is bounded per-workload task
execution, not a persistent pool or a claim that all requested workers stay busy.
Sampling confirmed FFT execution on main and handler threads. Full sampling
output remains under target/scipy-fft/check-review/parallel-proof/sample.txt.

All task creation, payload preparation, owned `Valor` frame copies, worker
execution, reply materialization, joining and complete output allocation are
inside the timed transform. The frame boundary supports nested lists, not shared
mutable buffers. No costs are moved into an untimed pool preparation phase.
This overhead can dominate an FFT; the grid will retain slower results.

SciPy uses its production `scipy.fft.fft(...,workers=W)` on the complete contiguous
batch, without a Python worker loop. The requested compute budgets match; Faber
caps work to available rows. Auxiliary OS thread counts are explicitly unknown,
so all results remain exploratory and cannot establish final resource equivalence.

Run one size/budget per bounded invocation after `prepare`:

```sh
bench-gpu/scipy-fft/benchmark --size large --workers 1 --rounds 3 --windows 3
bench-gpu/scipy-fft/benchmark --size large --workers 2 --rounds 3 --windows 3
bench-gpu/scipy-fft/benchmark --size large --workers 4 --rounds 3 --windows 3
bench-gpu/scipy-fft/benchmark --size large --workers 8 --rounds 3 --windows 3
```

Repeat for medium. Each report records pass class, requested workers, Faber
chunk count, SciPy workers, every window, full-output validation, power snapshots
before/after every process, memory, source/build identities and limitations.
Do not pool worker budgets, powers, hosts, precisions or backend results.

## Why lanes/slabs/clusters are not substituted here

The checkout rejects f64 in `@kernel` with **SEM008/nucleum_f64**, even on CPU;
`issues/check-elision/f64-kernel.fab` is a minimal reproduction. d64 is a fixed-scale
decimal, not float64; f32 would change the admitted numerical contract.

CPU `--device cpu --threads W` has a persistent worker pool; partitions/slabs
share that budget, and clusters add explicit worker processes. Their current
CpuLaneEngine runs device-form MIR, while Rust-target lane loops emit ordinary
serial loops. These are distinct backend paths, not native parallel execution
of this list program. We neither label host tasks as slabs/clusters nor change
the input precision to make an unsupported path look implemented. Float64 kernel
admission/native execution requires a separately reviewed compiler change.


## Collected results

The full secondary W=1/2/4/8 grid for medium and large completed with all 48
processes valid and all 96 power snapshots AC, on the final controller source
`5dfc19723e`. Results and exact commands are in REPORT.md and
`evidence/2026-11-01-parallel-review/`. It does not produce a useful scaling gain
for this host-task design; this negative result is retained. The earlier worker-
controller version is also preserved separately rather than pooled.

The float64/native-kernel execution gap is filed for operator review as
https://github.com/faberlang/radix/issues/24. Neither kernel precision nor
execution semantics were changed in this branch.
