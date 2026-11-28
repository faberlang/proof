# CPU device-kernel heat2d candidate

This package is the true CPU-device variant. `initialize`, `advance`, and
`total` are `@kernel` functions. Their rank-two lane loops and reduction run
through the CPU device session selected by the caller; they are not host lane
functions. Use explicit placement so the package cannot silently fall back:

```sh
XDG_CACHE_HOME=target/heat2d/cache target/debug/faber run \
  --device cpu --threads 4 --partitions 2 \
  bench-gpu/numba-heat2d/faber-parallel -- 9 13 3
```

The CLI is `rows cols steps [samples]`. With no samples, output is the per-step
interior sums followed by every final cell in row-major order. A positive
sample count prints one elapsed-time value and the complete numeric result for
the cold solve plus each warm solve. The timed solve includes tensor/output
allocation, deterministic initialization, all kernel calls and reductions,
device completion/readback, and full result materialization. Printing happens
after the timer stops.

The explicit CPU device session runs these kernels through `faber run`'s MIR
runner route. The solve timer excludes package preparation and device-image
setup, and the route does not execute a compiled native Rust artifact. This
package proves CPU-device correctness and worker scheduling; it makes no
native Rust release-performance claim.

The field is `i32`; each sum is reduced directly into `i64` storage and the
returned numeric output is also `i64`. The initial field uses
`(17*r + 31*c + 7*r*c + 19) % 256` at interior coordinates and zero edges.
Every update is `floor((north + south + west + east) / 4)`, and every edge
remains zero.
