# Static 9×13 flat CPU-device admission proof

This is a fixed-shape admission experiment, not a general heat2d candidate. It
uses a rank-one `i32` field of 117 cells and literal width 13 in lane geometry,
including row/column calculation, boundaries, and neighbor offsets. The CLI
keeps the scenario argument shape `rows cols steps [samples]` but explicitly
accepts only `9 13`; `steps` may be zero or greater.

The initial field uses `(17*r + 31*c + 7*r*c + 19) % 256` with zero edges.
The kernel updates each interior cell with
`floor((north + south + west + east) / 4)` and writes zero edges. After each
update, the host reads the full field and accumulates its exact sum in `i64`.
Output is all step sums followed by the complete final field in row-major
order. `i64` also holds the output list.

Use the release CLI for the direct CPU route:

```sh
XDG_CACHE_HOME=target/heat2d/cache target/release/faber run \
  --device cpu --threads 4 --partitions 2 \
  bench-gpu/numba-heat2d/faber-parallel-flat -- 9 13 3
```

This proves only the literal 9×13 shape and its fixed halo. It is not a
benchmark candidate, and no native Rust release-performance claim is made.

The earlier generic-width and dynamic-`u32` attempts are preserved, clearly
marked as rejected, under [`rejected/`](rejected/).

## Bounded proof result

The release `faber check --device cpu --partitions 2` passes with four
`WARN033:unproven_kernel_index` warnings; neighbor bounds remain checked. The
direct CPU route matches the full oracle at 9×13 for 0, 3, and 4 steps. The
private local topology matches the full oracle for 0 steps and its stats confirm
two endpoints, two partitions, and four threads. At 3 steps, the private route
returns `PKG001:E_DEVICE_UNSUPPORTED` with “logical buffer is reused with
incompatible private layout facts.” The 4-step cluster case was not run after
that refusal. Thus this demonstrates one correct private initialization call,
not a complete multi-step private-cluster solve. The bounded receipt and logs
are under `target/heat2d/parallel-flat-package/`.
