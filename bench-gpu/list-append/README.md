# Counted list-append microbenchmark

This scenario compares the complete counted append output of a release Faber
package with a pinned-shape native Rust baseline adapter. Both create and emit
the same exact sequence `0..count`; the independent checker verifies every
value. The existing `benchmark.rs` remains as the baseline/reference program
for the historical allocation-probe study.

Run a one-command smoke from the repository root:

```sh
faber perf bench-gpu/list-append --size smoke
```

`case.toml` (`[perf]`) defines smoke=256, medium=1,000,000 and large=8,000,000 elements.
The baseline's `rustc` setup and executable are in the runner's temporary
scratch directory. The earlier `benchmark.py` driver is retired; its historical
allocation-counter report and existing compiler-emission tests remain separate
from the new per-directory result table.
