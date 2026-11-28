# cad-slicer results

Receipts for the spike. Stage times are medians of 5 repetitions of the
compiled Rust binary (`faber build --target rust --release`), parsed from the
slicer's monotonic stage timers; wall is process wall. Full JSON in
`results/perf-*.json`.

## Pins

| Pin | Value |
| --- | --- |
| BambuStudio | `02.08.02.61` mac arm64, dmg sha256 `cf648a95858fb630e1353c498703d63d6caab693f18411fb95fb809f2d6926`, installed at `~/opt/bambustudio/02.08.02.61/` |
| Reference profile | flattened X1C 0.4 nozzle / `0.20mm Standard @BBL X1C` / PLA Basic + `OVERRIDES` in `oracle/reference.py` (1 wall, `line` infill 10%, no shells, 0.42 widths, uniform 0.2 layers, arc fitting off) |
| Reference self-diff | byte-identical across runs for all four correctness fixtures |
| Slicer settings | `src/settings.fab` (µm grid 1000/mm, layer 0.2, width 0.42, rectilinear 10% at 4.2 mm spacing, filament area π·(1.75/2)²) |
| Binary | `target/release/cad-slicer`, byte-identical output to the MIR runner on every fixture checked |

## Tier 1 — analytic (exact)

| Fixture | Checks | Failures | Contract |
| --- | --- | --- | --- |
| cube-20 | 406 | 0 | pure closed-form values, exact |
| cylinder-o20h20 | 401 | 0 | independent grid-quantized re-derivation, 1e-6 |
| washer-o40i16h10 | 201 | 0 | same, both loops + even-odd infill |

Known non-green: `tilt-cylinder-30` drops 4–7 of ~17.5k segments as open
chains at grazing cap cuts (tangent handling is unit-9 work).

## Tier 2 — BambuStudio cross-check

| Fixture | Filament ours / ref | Result |
| --- | --- | --- |
| cube-20 | 547.0 / 607.4 mm | green (0 failures) |
| cylinder-o20h20 | 451.7 / 446.7 mm (1.1%) | green |
| washer-o40i16h10 | 722.2 / 703.0 mm (2.7%) | green |
| tilt-cylinder-30 | 443.8 / 503.9 mm | documented divergence: Bambu first-layer footprint semantics and overhang handling vs plain cross-sections |

Cross-engine findings (also in GAPS.md): slab-top vs midpoint layer labels;
Bambu flow ~0.031 E/mm vs analytic 0.0349 on identical geometry; `--arrange`
drops to bed (now matched); `enable_arc_fitting` disabled for move-level
comparison.

## Performance baseline — serial native (unit 6)

Fixtures are parametric (`fixtures/make_perf_fixtures.py`); hashes in
`results/perf-fixture-hashes.txt`; files generated on demand, not committed.

| Fixture | Triangles | Layers | Wall (med) | Dominance | decode | slice | chain | path | emit | write |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sphere-50k | 49,612 | 300 | 0.884 s | 0.941 | 0.002 | 0.144 | 0.641 | 0.012 | 0.035 | ~0 |
| torus-50k | 49,928 | 280 | 1.200 s | 0.945 | 0.002 | 0.166 | 0.909 | 0.013 | 0.042 | ~0 |
| sphere-500k | 499,000 | 300 | 2.730 s | 0.968 | 0.019 | 1.044 | 1.512 | 0.017 | 0.051 | ~0 |
| torus-500k | 500,000 | 280 | 3.120 s | 0.972 | 0.019 | 1.075 | 1.901 | 0.012 | 0.037 | ~0 |
| sphere-1m | 998,284 | 300 | 4.131 s | 0.976 | 0.038 | 2.015 | 1.940 | 0.016 | 0.046 | ~0 |
| torus-1m | 999,698 | 280 | 4.696 s | 0.979 | 0.037 | 1.991 | 2.531 | 0.012 | 0.033 | ~0 |

Every run is compute-dominated (≥ 0.94): the harness never dominates.
Scaling is linear: 20× the triangles costs ~5× wall (per-layer contour counts
grow slowly). Torus drops 704–2538 open segments (inner-ring tangencies, the
same grazing class as the tilt fixture); sphere loses pole-tip contours on
2 of 300 layers (sub-3-vertex polygons after collinear filtering).

### Optimization arc already run (part of unit 10, delivered early)

The first native baseline was 35.3 s on the 50k sphere and quadratic. Each
step below was found by sampling (`sample(1)`), named, fixed, and re-measured,
with byte-identical G-code before and after:

| Defect (all one root cause: container arguments clone per call on Rust; the runner shares) | Stage before | after |
| --- | --- | --- |
| decode: byte-list clone per float (45×/triangle) | 29.0 s | 0.002 s |
| slice: mesh clone per layer + per-triangle earlier | 4.2 s (then 7.9 s exposed) | 0.14 s |
| chain: sorted-index clone per lookup | 2.1 s | 0.65 s |
| emit: quadratic `text.join` over all lines | 3.5 s write | ~0 (incremental appends) |

50k sphere wall: 35.3 s → 0.89 s (40×); 1M triangles now complete in ~4.1 s.
