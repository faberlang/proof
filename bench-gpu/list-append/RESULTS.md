# Counted list-append microbenchmark results

- Host: macOS-27.0.1-arm64-arm-64bit-Mach-O (arm64)
- Rust compiler: rustc 1.99.1 (58cf8f9c3 2026-10-13) (Homebrew)
- Timing samples per mode: 9; one warmup per mode; alternating order
- Correctness: every element of every timed and allocation-probe output was checked against an independent formula.
- Timing includes vector creation, reservation (when selected) and all pushes; validation, process startup, and destruction are outside each timed interval.
- Allocation counters are gathered in a separate instrumented executable to avoid adding counter overhead to timings.

The reserved variant performs the same `Vec::new()` followed by `reserve(count)` immediately before the counted append loop, matching the Rust capacity reservation emitted for the admitted Faber pattern. The control performs the same pushes without reservation.

### medium (1,000,000 elements per result)

| Variant | Median build time (ns) | Samples (ns) | Alloc calls | Realloc calls | Requested bytes | Final capacity |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| No reservation | 1,404,750 | 1,519,791, 1,389,958, 1,586,458, 1,404,750, 1,051,208, 1,424,375, 933,084, 1,457,000, 1,023,792 | 1 | 18 | 16,777,184 | 1,048,576 |
| Counted reservation | 1,373,208 | 1,326,917, 1,614,167, 1,204,916, 1,252,625, 1,393,167, 1,373,208, 1,390,875, 1,582,959, 918,291 | 1 | 0 | 8,000,000 | 1,000,000 |

No-reservation / reserved median time: **1.023×**. Total allocation events: 19 vs 1 (19.0×); reallocations: 18 vs 0; requested allocation bytes: 16,777,184 vs 8,000,000.

### large (8,000,000 elements per result)

| Variant | Median build time (ns) | Samples (ns) | Alloc calls | Realloc calls | Requested bytes | Final capacity |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| No reservation | 7,360,292 | 7,108,917, 9,057,375, 9,128,250, 7,360,292, 8,413,042, 7,198,916, 8,886,375, 6,403,083, 6,341,250 | 1 | 21 | 134,217,696 | 8,388,608 |
| Counted reservation | 11,166,166 | 11,062,417, 9,712,583, 11,166,166, 10,415,083, 11,203,167, 10,859,042, 11,995,958, 12,938,958, 11,381,917 | 1 | 0 | 64,000,000 | 8,000,000 |

No-reservation / reserved median time: **0.659×**. Total allocation events: 22 vs 1 (22.0×); reallocations: 21 vs 0; requested allocation bytes: 134,217,696 vs 64,000,000.

Allocation bytes are the sum of requested sizes on successful `alloc` and `realloc` calls, not peak live bytes. Results are a local microbenchmark, not an end-to-end Faber application speed claim.

The measured no-reservation/reserved time ratios were 1.023× (medium) and 0.659× (large). Timing varied substantially between samples and does not establish a consistent elapsed-time improvement on this host. The allocation evidence was consistent: events fell from 19 to 1 and 22 to 1, and requested allocation bytes roughly halved. These observations are an exploratory microbenchmark, not an end-to-end Faber performance claim.
