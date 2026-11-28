# DB0 bounded CPU scheduling probe

Uses the current `radix-device-cpu::WorkerPool` directly over a bounded window
of owned Rust records with nullable Unicode text and scaled integers. This is
scheduler feasibility, not compiled Faber execution or a measured database
memory bound.

```text
cargo test --manifest-path workloads/db-hardening/probes/parallel-window/Cargo.toml
```

Observed at source `5c8600b2e6`: 2 tests passed, initial build/test 1.91 s.
Worker counts 1/2/4 produce ordered identical rows/errors. A two-worker barrier
proves concurrent execution; the first result is forced to finish second and
outputs are still ordered. Only the admitted window is submitted. The test
stores its tiny fixture/result for comparison, not an unknown database stream.
The pool's unbounded channel types are not independently a backpressure proof:
the producer must bound each call's input before scheduling it.
