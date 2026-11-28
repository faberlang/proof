# Private-local cluster diagnosis

## Canonical cluster smoke

The authorized run opened the configured local CPU cluster: two worker endpoints, two logical partitions, four CPU workers, and a declared 2 GiB memory budget. It then exited 70 with `E_DEVICE_UNSUPPORTED: kernel has no verified private-partition execution plan`. The topology and worker admission therefore succeeded; the canonical dot workload itself is not fully admitted by the current private-kernel planner.

Exact command:

```sh
timeout 20 target/release/faber run corpus-product/kernel-dot-product --device cpu --cluster target/performance/numba-integer-dot/parallel/runs/1793577062048916000-smoke-t4-p2-private-local/0-faber/cluster.json -- 33 2 0 > target/performance/numba-integer-dot/parallel/canonical-cluster.stdout 2> target/performance/numba-integer-dot/parallel/canonical-cluster.stderr
```

The CLI's message omits the internal `entry` argument. The live source points to canonical `dot` as the failing entry: its `GridReduce` reads and writes i64 tensors, while `partition_dispatch.rs` only admits the ungrouped `SumI32` case with an i32 `[N]` source and i32 `[1]` destination. The preceding initialization and multiply kernels use rank-one same-shaped lane buffers and fit the lane plan's shape checks.

## Matrix package exclusion

In `parallel/faber/{smoke,medium,large}`, the first private plan refusal should be `multiply`. Its lane source is a rank-two `[B,N]` tensor and its product is rank two `[B,P]`. The private `LaneGrid` path currently requires a rank-one lane domain and rank-one bindings whose extent equals that domain. The later `sum_rows` call is also outside the plan: it is a grouped `GridReduce` with `group_shape: Some`, i64 input, and a `[B]` output. The private reducer only handles an ungrouped i32 reduction to `[1]`.

## Existing-surface reshape possibility

A source-only reshape could make the product kernel fit the private lane proof: flatten A to a rank-one `[B*N]` tensor, build a same-length rank-one `b_tiled` tensor by repeating the supplied b values by row, then use the accepted lane multiply form over three matching rank-one tensors: i32 A, i32 `b_tiled`, and i64 products. The current lane plan accepts rank-one same-domain reads and full lane-local writes, with an element width supplied by the buffer type.

The row sums could then run on the coordinator after gathering the i64 product vector, using ordinary Faber host loops over each contiguous row segment and an i64 accumulator. The scenario's complete sums fit signed i64. This avoids the unsupported private grouped reduction without changing the numerical result. It adds a full product gather and serial host summation, so it is only a possible compatibility reshape, not a performance claim. It has not been implemented or run.

Keeping grouped i64 row reduction inside the cluster has no current private-partition operation. That route needs a runtime/compiler extension. The separate private `SumI32` operation cannot cover the full permitted input contract (up to 131,072,000,000 in absolute row sum). The current deterministic large fixture's observed extrema, -412,420,262 and 287,270,510, happen to fit i32; that does not authorize narrowing the accumulator or changing the contract. The separate wide correctness fixture exercises valid sums beyond i32.

## Slab refusal

There is no Faber source-language slab construct. The typed behavior is pinned in `crates/radix-device-core/src/span_slab_test.rs::a_launch_that_binds_a_slab_is_refused_before_any_child_runs`: the test asserts `E_DEVICE_UNSUPPORTED` with `refusal=slab_buffer_in_launch`, the buffer id and argument index before any child call.

No code or Git changes were made. This diagnosis used one canonical cluster smoke only; no timing or benchmark was run.
