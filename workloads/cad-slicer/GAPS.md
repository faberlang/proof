# cad-slicer language and runtime findings (GAPS)

The spike's primary product alongside the G-code. Each entry names the
surface, the reproducer, and the workaround taken. Ordered by impact.

## Runtime divergences between the MIR runner and the Rust target

These are the expensive ones: every one of them made a correct program
quadratic (or uncompilable) on the compiled target while checking and running
clean on the interpreter.

1. **A container argument clones the whole container per call.** The runner
   shares; the Rust target deep-copies the argument at every call site. Four
   instances in this spike, each confirmed by matching sampled `memmove`
   volume to stage time: `list<b8>` into a byte-word helper (29 s decode on
   50k triangles), the mesh `list<i64>` into a per-triangle helper and a
   per-layer call, the sorted junction index into a per-lookup bisect, and
   `list<string>` accumulators. Workaround: hot paths pass scalars only and
   container work is inlined where the container lives. This cost the spike
   the single largest optimization arc (35.3 s → 0.89 s); a borrowing story
   for read-only container parameters would remove the whole class.
   Reproducer: any helper called in a loop with a list argument.

2. **Native list append has no amortized growth.** `append` copies the live
   storage per element (O(n²) total for n appends). Capacity annotations
   (`list<i64, size N>`) bound growth but do not preallocate, and turn
   `append` into a failable call needing a handler. Workaround: the mesh list
   is capacity-bounded at 9M values (explicit refusal beyond) and appends are
   otherwise kept to small per-layer lists. Reproducer: append 100k values to
   an unsized list and time it on both targets.

3. **`text.join` over many segments is quadratic** (string concatenation
   without a builder). Workaround: incremental per-layer `fs.append` writes.
   A string builder or rope in Norma would fix the class.

## Rust backend defects (source-level workarounds in place)

4. **Genus mutation through a `let` binding does not compile.** The checker's
   own WARN013 recommends `let` for never-reassigned bindings, but
   `SortedMap.put` on a let-bound map lowers to by-value moves (E0596/E0382).
   The spike moved to a sorted-list junction index with a hand-rolled bisect
   (also faster); the map path is reproducible with any `let m ← … ; m.put`
   program on `--target rust`.

5. **Spurious `.clone().unwrap()` on i64 helper parameters.** A function whose
   parameters receive certain argument shapes is emitted with parameters
   typed `i64` in the signature but unwrapped as `Option` in the body (E0599).
   Reshaping call sites did not clear it; `near_line` was inlined away. The
   generated `main.rs` in a failed `faber build --target rust` of this package
   at commit `b98b62dd90` shows it directly.

## Language surface frictions (worked around, none blocking)

6. `b8` converts only to same-width `u8`: byte assembly is `b8 ↦ u8 ↦ u32`
   rather than a direct widening or a `u32 via le` on a byte slice at runtime
   (the literal form `|…|[0 ‥ 4] ↦ u32 via le` exists but not for runtime
   lists).
7. `f64 → i64` is a failable conversion (NaN/out-of-range) and needs a
   handler, `⊥`, or `⇥` context — right for safety, noisy for a grid snap
   that provably cannot fail; a `via`-with-static-bound escape would help.
8. Union narrowing does not flow out of `guard` blocks for loop sources
   (`for from x` on a narrowed `T ∪ none` refuses), and a method call on a
   union value in a condition behaved as absent on the runner (`length()` on
   `list ∪ none`); binding the narrowed value to a fixed name first works.
9. Probes cannot import from a parent package directory (`import_parent_
   traversal`), so debug surfaces live behind a `dump-chain` subcommand of
   the main binary instead of a probe package.
10. An import used only for an error type in a `⇥` signature warns unused
    (removing it then fails with unknown-namespace — the warning and the
    requirement contradict).
11. The complexity-budget warning fires on legitimately dense geometry code
    (the chain function before splitting).
12. STL is triangle soup with duplicated vertices, so mesh-edge identity is
    coordinate-based (quantized endpoint pair strings); a welded/indexed mesh
    format would make provenance exact and cheaper.

## Slicer-domain findings (cross-engine, from tier 2)

13. Bambu labels layers by slab top; we sample slab midpoints (constant
    half-layer offset; the harness compares after alignment).
14. Bambu's flow on identical geometry measures ~0.031 E/mm vs the analytic
    width·height/filament-area 0.0349 — an engine flow model difference.
15. Bambu's first layer covers the projected footprint and its overhang
    handling reshapes low-z layers (the tilt fixture diverges by design).
16. `enable_arc_fitting` rewrites curved walls/infill into G2/G3; disabled in
    the pinned profile so move-level comparison is meaningful.
