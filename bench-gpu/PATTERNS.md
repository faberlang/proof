# Faber performance patterns and anti-patterns

**Status:** research deliverable, 2026-11-04 (operator-commissioned deep pass);
since 2026-11-26 the evidence ledger behind the canonical reference.
**Canonical reference:** `skills/faber/references/performance.md` is the single
canonical, verified performance guide; this file carries the excerpts,
receipts and honest gaps behind its rules. Teach a shape from a receipt here;
teach the rule from the reference.
**Audience:** authors of `bench-gpu/` scenario implementations — the shape to
write first, the shape to never write, and the measured distance between them.
**Companion:** `bench-gpu/README.md` (scope, measurement rules). This file
adds the code-shape layer those rules assume.

**Addendum (2026-11-04, second pass):** the number-constraints family
(P13-P14, A11) and the Scalability section extend this file from the
operator's constraints ruling ("declared boundaries are compiler facts").
Their evidence adds three source families to the ones named in Method below:
the `docs/factory/kernel-clusters/` records (the native-optimization-2
ledger and goal, the 2026-10-31 CPU baseline), the `bench-gpu/`
check-census reports (scipy-fft `CHECKS.md`, integer-dot `parallel/`), and
the canonical `corpus/reference/` exempla for the policy and range types.

**Addendum (2026-11-08, `inference`):** P16-P20, the launch facts,
A12-A14, a correction to P2, checklist item 14 and section 5 items 12-14 come
from the inference ladder in `inference/` (clean-room decode steps at
SmolLM2-360M shapes, timed by `scripta/corpus-ramp`) and the radix changes
made alongside it.

**Addendum (2026-11-25, live `radix` & `gradus` sync):** Updated kernel and
loop syntax (`kernel name(...)` / `relaxed`, `for exclusive N`), corrected
claims on `coalesce`, `f64`, ranged integers, `i32` kernel coordinates,
`WARN038 batch_host_sync`, CLIF-JIT/libm, and `faber perf` / `case.toml [perf]`
naming, and added modern `gradus` patterns (P24-P28), single `⇇`
into-operator (`⇜` retired), and the CUDA `sm_80` floor.

**Addendum (2026-11-26, canonical-reference sync):** A1 and section 5 item 1
are updated for the rank-three plain-slice lowering (`#1959`: the bio-md Rust
host path fell 9.6-31.3x in the 2026-11-24 paired run, beating serial Numba
on RMSD); the Oct-28 "12-42x slower than Numba" rows are framed as
pre-lowering receipts. Ruling 51 cross-policy stores are landed
(`#2493`/`#2671`); ranged integer types are admitted in kernels with their
policies enforced in device lowering (`#2460`), ranged float cells remain
refused; `via le` run-time extents are supported (Rust still declines a
`size`-parameter extent); the retired `@ call` annotation is cited by its
current name `@ answer`; and P14's applicability no longer contradicts its
own `#2460` note.

**Path note (consolidation in flight).** Citations below use the *post-move*
paths: `archive/X` for today's `acceptance/X` and
`simulations/X` for today's `corpus-simulations/X`. `bench-gpu/X`
paths do not move. Where a commit hash is cited it is the `radix` hash.

**Method.** Every pattern here carries a verified excerpt or receipt from real
simulations in this repository (bio-md, the a2-flood family, fusion
containment, drone-mission, chemical diffusion) or from the measured
`bench-gpu/` scenario reports, plus the language rule that makes it work.
Numbers are quoted from retained receipts/ledgers; none were re-measured for
this document. One read-only compiler check was re-run to confirm the
`WARN033 unproven_kernel_index` behavior on `simulations/a2-flood`
today. Where evidence is thin, the entry says so.

---

## 1. The claim, and what made it possible

Faber can beat expert tooling by wide margins — but only through the device
lane form, on the right backend, with the host out of the inner loop.

The anchor is bio-md (molecular-dynamics trajectory analysis; 2,000 frames x
5,000 atoms, 125k contact pairs; Apple M5 Max, 2026-10-28, medians of 5;
`workloads/bio-md/README.md`, tables in
`workloads/bio-md/results/table-2026-10-28.md`, tree `28a6d8e073`):

| Analysis | Faber Metal | vs best expert (MDAnalysis/MDTraj) | vs NumPy | Numba par (18 threads) |
| --- | ---: | ---: | ---: | ---: |
| RMSD (QCP) | 2.52 ms | **7.0x faster** | 57x | 10.6 ms |
| Radius of gyration | 2.40 ms | **68x faster** | 46x | 9.0 ms |
| Contact map (250M pair-frames) | 3.89 ms | **96x faster** | 1780x | 104 ms |

What made it possible (all visible in `workloads/bio-md/src/`):

- the whole analysis runs as **device kernels** — one lane per frame or one
  lane per pair (`src/kernels.fab`), pure f32 math, inner `for exclusive N`
  loops over size-generic extents;
- the host does **no per-element work**: it bulk-converts the file once
  (`list<b8> ↦ tensor<f32, [2000, 5000, 3]> via le`, 30 ms for 120 MB) and
  reads results back after the launch;
- precision is managed at the store (f32 kernels, f32 counter exact to 2^24
  frames) rather than by widening every value.

The same algorithm written as **host loops over tensor indexes**
(`src/host.fab`, `faber build -t rust --release`) was, at this tree
(`28a6d8e073`, 2026-10-28), *slower than every Python variant*: 12-42x
slower than Numba on the identical QCP code (RMSD 0.967 s, Rg 0.674 s,
contacts 8.77 s; ~30 ns per pair-evaluation vs Numba's 1-3 ns). The gap was
per-element runtime `Tensor` cost in the generated Rust (mutex, dynamic
strides, per-access index validation, i128 arithmetic, `iter::from_fn` loop
bodies) — a compiler-side item, since fixed for the plain-slice shape
(below and section 5).

**Update (2026-11-24, `#1959`).** The rank-three plain-slice lowering admits
a chain of proven `for range` clauses over one dense statically-shaped
source/destination pair and lowers the body to plain slices with one
row-major linear binding — no per-element index check; any unproven access
declines to the checked fallback. In one paired session on Apple M5 Max the
bio-md Rust host path fell from 0.809 s to 0.0258 s on RMSD (31.3x), 0.570 s
to 0.0236 s on Rg (24.1x) and 7.28 s to 0.756 s on contacts (9.6x), beating
serial Numba on RMSD (0.0258 s against 0.032 s); the table is in
`workloads/bio-md/README.md` (`results/2026-11-24-ranklink.json`).
Host tensor loops remain the wrong first shape for device-scale work (A1),
but they are no longer that receipt's orders-of-magnitude floor.

So the operator's hypothesis is confirmed with one refinement: the pattern
family is real (lane kernels over known ranges, pure kernels, device-managed
execution), but the *route* is as decisive as the shape — the same source
family spans 1780x-faster-than-NumPy (Metal lanes) and 0.15x-of-NumPy (host
loops on the Rust backend) purely by where the loop executes.

---

## 2. Good patterns

Each entry: statement, verified excerpt (file + commit where known), measured
effect, applicability, and the language rule behind it.

### P1. One lane per element, one writer per coordinate

**Statement.** Every per-element pass is a lane loop
`for from t at [i, j] thread lane let v { … }` whose body writes **only its
own coordinate** of the output tensor(s).

**Excerpt** (`simulations/a2-flood/src/kernels.fab`, also
`simulations/chemical-diffusion/src/kernels.fab`):

```fab
@ public
kernel init_state<size H, size W>(params.Params p, tensor<f32, [H, W]> elev,
        tensor<u8, [H, W]> kinds, mut tensor<vector<f32, size 4>, [H, W]> state) relaxed → void {
    for from state at [i, j] thread lane let c {
        let f32 z ← elev[[i, j]]
        let u8 kind ← kinds[[i, j]]
        state[[i, j]] ← cell(rest_depth(p, z, kind), 0.0, 0.0, z_static(p, z, kind))
    }
}
```

**Measured effect.** bio-md contacts: one lane per pair, 250M pair-frames in
3.89 ms, exact — 96x the best expert (`workloads/bio-md/src/kernels.fab`
`contacts_lanes`, receipt table cited above). The whole a2-flood solver
(109,185 steps over 1.39M cells) is this shape end to end.

**Applicability.** Any device route (metal, cuda, cpu workers); the reference
runner executes it sequentially as an oracle.

**Rule.** The `filum` (thread) clause demands proven iteration independence:
each lane must write only storage the checker can attribute to its own
coordinate (`SEM010 filum_independence_unproven` otherwise). A rank-matched
multidimensional lane may also write at a permutation of its own bare
coordinates (`out[[p, i]]` for domain `[N, P]` and output `[P, N]`): each
coordinate appears once, output extents match by identical size terms, and
all accesses to that storage use the same physical permutation. This is a
bijective one-writer proof, not arbitrary scatter; it applies only at lane
depth one. The span planner does not treat a transposed write as a contiguous
lane slice, so multi-partition execution safely keeps it on the first
partition. Writing several columns of one rank-2 output from a rank-1 lane loop is rejected as
`inconsistent_written_coordinate` (fusion containment spike, `GAPS.md` S1) —
which forces the correct shape: one rank-1 output tensor per column (P8).

### P2. Inner loops over known ranges (`for exclusive N` on size-generic extents)

**Statement.** Inside a lane, sequential work walks a declared range with a
compile-time-visible bound; the loop head names the extent, never a checked
container index.

**Excerpt** (`workloads/bio-md/src/kernels.fab`, `rmsd_lanes`):

```fab
for from frames at [t] thread lane let fr {
    …
    for exclusive N let i {
        cx ← cx + x[[t, i, 0]]
        …
    }
```

**Measured effect.** These inner loops run at the device's arithmetic rate in
every measured kernel (bio-md metal rows; fusion orbit integrator's 1,000-step
inner loop per particle lane: 12.69 billion particle-steps in 211-213 GPU s,
~60.1M steps/GPU s — `simulations/fusion-containment/benchmarks/sparc-metal-2026-10-31/README.md`).

**Applicability.** Kernels on any route; also the right host shape (bio-md
`host.fab` uses the same `for exclusive F` — the loop *form* is not the host
path's problem; the per-access tensor cost is).

**Rule.** A `size` generic in the signature (`<size F, size N>`) makes the
extent a type-level fact, so the loop bound is known and kernel index proofs
have something to prove. Indexes the checker cannot prove stay checked —
`WARN033 unproven_kernel_index`, "one compare per lane" (re-confirmed by
`faber check --device metal` on a2-flood today: the clock helper's
`clock[base + 1]` reads keep their compare). Bounding the index value itself
(`x ↦ 0 ‥ N`, or a bounded search loop as in fusion's `cella()`) removes the
compare where it matters.

**Correction (2026-11-08, Metal).** The type-level fact helps the index
proofs, and since the monotone-range change it reaches the loop too: a range
whose literal start is at or below its end's floor (a `size` generic, an
integer type, or a floor an enclosing `if` proves for an immutable binding,
as in `if count ≥ 1 { for exclusive count … }`) walks one direction with no
step-sign test, an exclusive unit-step one has no overflow guard, and Metal
gets a counted, unrolled loop for it. Measured on the same 32-step loop in a
960-lane kernel (`inference/launch-cost` forms 7, 17, 18): literal
bound 1.2 us per launch; guarded `i32` parameter bound 1.5 us (was 2.3);
`size` generic bound 1.5 us (was 2.8), and 1.2 us since an instance at a
literal shape reads its size as the literal (no extent buffer, a literal
trip count). An instance at a run-time size reads its extent buffer once per
lane and keeps the 1.5 us form. A bound the compiler cannot place still takes the
general walk: an unguarded parameter, or a mutable copy of a guarded one
(A13). An immutable same-typed copy keeps the guard's floor.

### P3. Device-resident state; the host reads on a schedule, not per step

**Statement.** State, parameters and the time-step bookkeeping live in
tensors on the device for the whole run; the host reads back only at sample
points (a clock after a batch, a plane at a 15-minute mark, a checksum at the
end).

**Excerpt** (`simulations/a2-flood/src/main.fab`):

```fab
while steps ≺ params.STEPS {
    …
    do device {
        for range steps‥batch_end let k {
            kernels.advance(p, mut clock)
            if k % params.POTENTIAL_EVERY ≡ 0 then kernels.potential(…, mut a)
            kernels.stage1(…, a, mut b)
            kernels.stage2(…, b, mut a)
            kernels.wave_speed(p, a, mut clock)
        }
    }
    catch err { … }
    steps ← batch_end
    clock_values ← clock.flatten()          # one small readback per batch
    if updated_seconds ≥ next_readback_seconds or … { sample_due ← true }
}
```

and, when a sample is due, the outputs are made on the device and only they
are read (`src/sample.fab`):

```fab
do device {
    sample.gauges(a, rows, cols, gamma, mut gauge_depth, mut gauge_speed, mut gauge_heading)
    for exclusive basin_count let k {
        sample.basin_depth(a, basins, basin_masks.get(k) coalesce 0, mut part)
        sample.total(part, basin_slots.get(k) coalesce 0, mut water)
    }
    …
}
… gauge_depth.flatten() … water.flatten() …   # a few dozen numbers
```

**Measured effect.** The a2-flood ledger (`ledger/wall-clock.jsonl`) is the
journey: 298.5 s (2026-10-08, first full Metal run) → 186.4 s (cluster
baseline) → 142.3 s (after `4147b71b35`, fault delivery moved to the block) →
**59.6 s, accepted at 1.42x of the 42 s TypeScript/WebGPU donor**
(2026-10-30, in-flight Metal command windows — the host "waits only at read,
sync and fault observation points"). Final stats: GPU utilization 0.9572,
332 command submits, **6** blocking waits, 338,479 launches. The host is out
of the loop; the GPU is busy 56 of 59.5 s. That run had one `do device`
region and no samples; the step groups and clock reads above came on
2026-11-02.

The 15-minute samples are the second half of the journey. Copying the donor,
which reads its whole state back each time, the program read the 22 MB state
with `a.flatten()` at every mark: 338 reads, 7.5 GB. On the clif-jit host each
read became one boxed value per cell, and the GPU sat idle meanwhile. Solve
86.2 s; 35 s of host CPU; 43% of the main thread inside `tensor_flatten`
(2026-11-12, M5 Max, AC). The donor's gauges, basin volumes and land water
made on the device instead (a lane per gauge, a `reduce via sum` per volume
whose body reads the basin or kind byte) and read as a few dozen numbers: **57.5 s solve, 2.8 s host CPU,
GPU utilization 0.952** (ledger row 2026-11-12T20:05:57Z), same depth output
byte for byte, series equal to a binary64 host recomputation after the donor's
rounding (`simulations/a2-flood/probes/series/`). The solve is now
GPU-bound: in that row stage1 plus stage2 are 462 us of 503 us of GPU time per
step, and the sampling kernels add 0.1 s to the whole run.

**Applicability.** Every long-running device simulation. bio-md is the
degenerate case (one launch per analysis) and needs nothing more.

**Rule.** `do device { … } catch err { … }` is a checked device-resident
region: host tensor reads occur only between groups, and a kernel error is
reported at the group's `catch` boundary (grammar/EBNF.md, Fac Block). Kernel
results stay on the device by default — residency is the natural state, not
something the author builds. Inside `do batch` / `do all`, reading a tensor
on the host after an earlier launch in the same block wrote it triggers
`WARN038 batch_host_sync` because it forces an early synchronization before
the block exit.

### P4. Produce and consume the time step on the device

**Statement.** Reductions that feed control (CFL max, dt) are `reduce via …`
lanes writing into a device tensor; a small `advance` kernel turns them into
the next dt. Nothing about the step decision crosses to the host.

**Excerpt** (`simulations/a2-flood/src/kernels.fab`; call-site
`coalesce` on `reduce via max/min` is canonical per
`corpus/behavior/reduction/coalesce-after-a-maximum-fills-only-an-empty-source/main.fab`):

```fab
@ public
kernel wave_speed<size H, size W>(params.Params p, tensor<vector<f32, size 4>, [H, W]> state,
        mut tensor<f32, [24]> clock) relaxed → void {
    clock[params.CLK_SPEED] ← reduce via max from state at [i, j] thread lane let s
        { return speed_of(p, s) } coalesce 0.0
}
```

followed by the single-lane `advance` kernel that computes the new dt from
`clock[CLK_SPEED]` (no lane loop — one sequential lane).

**Measured effect.** Part of the 142→60 s window above: with dt on the
device, the host batches up to 400 adaptive steps inside one `do device`
region (it estimates the batch from the clock it read, `main.fab:89-91`)
instead of synchronizing per step for a dt value.

**Applicability.** Any adaptive simulation on a device route.

**Rule.** `reduce via max …` is a whole-grid lane reduction
(`reducta_expr` in grammar/EBNF.md). A plain `max`/`min` over a possibly-empty
source yields `T ∪ none`; call-site `coalesce` after the reduction
(`reduce via max from xs at [i] let v { return v } coalesce (-7.0)`) is legal
and canonical, filling only an empty source without seeding the fold. Only
`coalesce` on non-optional reductions (such as `sum`) or inside the reduction
clause is refused.
The reduce body may call inlinable private
`kernel` helpers (rule 12.7 — landed after fusion's S6 fight; no hand
inlining needed). Long time bases survive f32 by splitting into whole-second
and fraction cells (`CLK_T_WHOLE`/`CLK_T_FRAC`, `advance`) — a numeric
pattern, not decoration: 109,185 steps accumulate without losing the step.

### P5. Stencil reads through `shift(...).edge<clamp>()` views at the lane's own coordinate

**Statement.** Neighbor reads are view reads *at the lane's own [i, j]* —
`src.shift([0, -1]).edge<clamp>()` bound before the loop — so the stencil
radius is a constant the compiler sees and a view read carries no bounds
check. Computed boundary ghosts (open-edge characteristics) are guard code on
the lane coordinate, not a materialized halo.

**Excerpt** (`simulations/a2-flood/src/kernels.fab`, `line_x`):

```fab
let tensor<vector<f32, size 4>, [H, W]> s_w1 ← src.shift([0, -1]).edge<clamp>()
…
mut vector<f32, size 4> m1 ← s_w1[[i, j]]
if j ≺ 2 {
    m1 ← open_ghost(p, geo, clock, m1, …, vec2(-1.0, 0.0), 1.0)   # guard, not halo
}
```

**Measured effect.** This form is the surorchestratorng tuned shape of the whole
solver rewrite (commit `d359140725`, "stencil through shifted views, extents
from size, no halo guard"); it carries the 59.6 s accepted run. The
alternative shape — host-materialized neighbor planes
(`t.shift([1,0]).edge<wrap>().materialize()` between kernels, as
`simulations/chemical-diffusion/src/main.fab` phase-1 did) — works
and checks, but pays host round trips per stage.

chemical-diffusion A/B (2026-11-05, merge `ba907ad857`; release rust
artifact, `coupled 1000 0.1 medium`, 33×35 grid, median of 9, laptop on AC;
output byte-identical throughout):

| Build | Median |
| --- | ---: |
| Host-materialized planes, old runtime | 604 ms |
| Host-materialized planes, runtime fixes (table-driven shift views, lock-once lane loops) | 19.4 ms |
| In-kernel views at the lane coordinate, runtime fixes | 18.4 ms |
| Serial Numba f64, same algorithm (bar) | 1.67 ms |

Before the runtime fixes, materializing the eight planes was 79% of the step
loop (three heap allocations, a software i128 `rem_euclid` and one lock per
element). After them, the shape swap itself is worth about 5% on the rust
route. On Metal it is worth much more: whole-process wall 1.7 s → 0.4 s
(n=2, compile included, host code still on the interpreter). Write the view
form: it is the faster shape on every route and the only one that keeps the
stencil on the device.

**Applicability.** Every route. On the rust host route, a view made only of
built-in `shift` + `edge` layers now reads through per-axis offset tables;
other layer kinds (reshape, slice, transpose, expand, custom edges) keep the
slower per-element path.

**Rule.** Edge policy is a property of the view (`edge<clamp>` / `edge<wrap>`
/ guard code), and the lane's own-coordinate read is the certified access
form (K8/K12 of the gpu-reset rules; the a2-flood file header documents the
contract: "a view read carries no bounds check").

**Emission (2026-11-12).** Before this date a view read was rebuilt from its
flat index with a signed division and remainder per axis (each guarded for
`INT_MIN / -1`), and the moved base read kept a bounds check that could not
fire. a2-flood's stage kernels carried about 340 guarded division and
remainder expressions each. The shift-view pass (`radix-mir`
`kernel_shift_view.rs`) now takes the coordinates the lane proof already
holds, and marks the clamped base read proven. A read at the lane's own
coordinate is two clamps and an unchecked load. The a2 stage kernels drop to
54 guarded expressions; their measured time did not move outside run-to-run
noise, so the division was not what bounds them.

### P6. `kernel … relaxed` where the tolerance admits it

**Statement.** Simulation launch kernels that already verify within the
repository f32 tolerance run at the `relaxed` tier: approximate `/` and
`sqrt`, fast transcendentals, denormal flush, reassociation.

**Excerpt** (`simulations/a2-flood/src/kernels.fab` header + entries;
landed by commit `c409f1b102`, "mark the launch-entry kernels relaxed so the
solve keeps its fast-division speed under the default-precise tier"):

```fab
# Math tier (kernel-math-tiers ruling, 2026-10-28): the launch entries are
# `kernel … relaxed`, so their `/` and `sqrt` use the fast forms … (default
# tier: correctly rounded division, about twice the solve time).
@ public
kernel stage1<size H, size W, …>(…) relaxed → void { … }
```

**Measured effect.** Default-vs-relaxed is worth ~2x on a
division-heavy solver: a2-flood's own note ("about twice the solve time"),
corroborated independently by drone-mission — the 2026-10-30 default-tier
Metal refresh ran 1.88-1.91x its 2026-10-28 (pre-ruling fast-math-default)
timings at two different load levels
(`simulations/drone-mission/receipts/bench-2026-10-30/metal/receipt.md`).

**Reassociation on Metal (2026-11-12).** Until this date the Metal emitter
applied only the approximate `/` and `sqrt` of the tier; the library compiles
with safe math, so the reassociation and contraction the tier grants were never
used. A relaxed lane kernel's body now opens with `#pragma clang fp
reassociate(on)` and `#pragma clang fp contract(fast)`; default-tier bodies are
unchanged. a2-flood, M5 Max: on the first 20,000 steps, stage1 167-180 ->
134-143 us and stage2 240-248 -> 200-213 us a step. Over the full 109,185
steps, interleaved against an otherwise identical binary, stage1 200-206 ->
186-192 us and stage2 unchanged (273-276 vs 276-288 us). Laptop GPU
throttling under sustained load moves these numbers 10-15% between runs. The
reduced-grid oracle passes (8 x 8: 8.1e-4 m; 64 x 64: 1.1e-3 m) and the series
matches its binary64 oracle after rounding.

**Applicability.** Device routes; the tier is per kernel. Integer/decimal
results stay bitwise exact at every tier, so integer kernels lose nothing by
staying default.

**Rule** (kernel-math-tiers ruling 2026-10-28; tier checks in
`crates/radix-semantic/src/passes/kernel_tier_test.rs`):
three ordered tiers (`kernel …`, `kernel … relaxed`, `kernel … unsafe`);
explicit checks always run; verification tolerance `atol/rtol 1e-6` applies at
both default and relaxed; `faber run --safe` lowers every kernel to default
for the verification pass. Author-written bounds/finiteness tests survive all
tiers.

### P7. Bulk byte reinterpretation for I/O (`↦ tensor<…> via le`)

**Statement.** Files enter and leave as bulk conversions
(`fs.read_bytes(...) ↦ tensor<f32, [H, W]> via le`; `list<f32> ↦ list<b8> via
le`), never as per-element decode loops.

**Excerpt** (`simulations/a2-flood/src/main.fab`):

```fab
let tensor<f32, [H, W]> elev ← fs.read_bytes(dir + "/elev.f32") ↦ tensor<f32, [H, W]> via le
```

bio-md device host: `raw ↦ tensor<f32, [2000, 5000, 3]> via le`.

**Measured effect.** a2-flood GAPS.md G21: the per-element decode loop
measured **120.7 s** on the debug runner; the bulk-`le` load sits inside the
~18 s wall of a 20-step debug run. bio-md: 30 ms for 120 MB on the Rust
backend — the fastest load of any variant in the comparison, including the
Python ones. Fusion SPARC: the 256-particle case's *host input path* cost
19.185 s wall before the bulk-input rewrite and 4.296 s after, with identical
GPU time (0.702 vs 0.707 s) — a 4.5x wall win from I/O shape alone
(`simulations/fusion-containment/benchmarks/sparc-metal-2026-10-31/README.md`).

**Applicability.** Every route. Run-time extents are supported — each
target extent is a literal or a run-time size read from an in-scope
binding; the Rust emitter still declines a `size` *parameter* or an
expression extent (`rust_list_b8_to_tensor_runtime_extent_unsupported`), so
read a local binding there. The old caveat that `via le` needs literal
extents (bio-md failure L2) is superseded.

**Rule.** The conversion is one typed pass over the buffer
(`corpus/conversio/octeti-tensor.fab`); lengths must match the extents
exactly.

### P8. Scalar kernel results through one-element tensors; one rank-1 output per column

**Statement.** A public kernel hands a scalar (a reduction, a diagnostic) to
the host by writing `out[0]` of a `tensor<T, [1]>`; a lane pass with K
per-element outputs writes K rank-1 tensors, not one rank-2 `[N, K]`.

**Excerpt** (`simulations/fusion-containment/src/magna.fab`):

```fab
@ publica
nucleum census<magnitudo N>(tensor<f32, [N]> muri, f32 inferior, f32 superior,
        varia tensor<f32, [1]> summa) → vacuum {
    summa[0] ← reducta via summa ex muri apud [i] filum lane sit m { redde numerat(m, inferior, superior) }
}
```

and `orbita.integra`'s signature: nine separate `varia tensor<f32, [N]>`
outputs (`muri`, `gradus_ultimi`, `loca_x/y/z`, `velocitates_x/y/z`, …).

**Measured effect.** These are the supported-source shapes the scale runs
(1,048,576-particle batches; 16 physical launches per batch;
`simulations/fusion-containment/receipts/scale-2026-10-30-final/`)
were built on after both direct forms were refused: a second top-level
reduction in one kernel needs a launch split not supported on that path, and
returning a scalar reduction from an entry kernel fails ABI synthesis
("elementwise subchain signature requires at least one output local",
GAPS.md S6).

**Applicability.** Device routes today; a compiler-side convenience, not a
law of nature (see section 5).

**Rule.** A kernel entry needs at least one output local (mut tensor
parameter); the lane-independence proof (P1) is per output coordinate, which
rank-1-per-column satisfies trivially.

### P9. Same source, many routes — pick the route per workload, and never quote the runner

**Statement.** One kernel source runs on `--device interpreter` (sequential
oracle), `--device cpu --threads N` (CPU workers), `--device metal`/`cuda`.
Host-only programs build `-t rust --release`. The MIR runner (plain
`faber run` of device code without a device) is a correctness oracle, never a
performance row.

**Excerpt** (`simulations/fusion-containment/README.md` route table,
released Faber 1.17.0, 256 particles, process wall):

| Route | Wall (s) |
| --- | ---: |
| reference (sequential) | 2.960 |
| cpu, 4 threads | 1.218 |
| metal | 0.271 |

At 1,024 particles: CPU ~5.8 s across 1/2/4 logical partitions (partitioning
does not multiply hardware) vs Metal 0.211 s.

**Measured effect.** Route choice spans orders of magnitude (see A1/A2 for
the wrong ends): integer-dot on debug CLIF 201-223x vs Numba, the same source
on release Rust 14-16x (`bench-gpu/numba-integer-dot/RESULTS.md`,
`OPTIMIZED_RESULTS.md`); bio-md contacts 8.77 s (host Rust) vs 3.89 ms
(Metal) — 2,253x from route and shape together.

**CPU device against Numba at matched threads** (2026-11-05, merge
`15cd893169`, laptop on AC, medians; all lanes native, f32 kernels computed
in binary32):

| Workload | Faber `--device cpu` | Numba, same threads |
| --- | ---: | ---: |
| fusion, 65,536 particles, 1 thread | **0.82 s** | 1.00 s (serial `@njit`) |
| fusion, 1M particles, 8 threads | 2.62 s | 1.95 s (`prange`) |
| drone grid, 1 / 8 / 18 threads | 255 / 42.6 / 43.6 ms | 188 / 31.5 / 24.2 ms |

Before the fix, the same rows were 2.77 s, 13.43 s and 1,161 / 193 / 215 ms.
Narrow floats were computed through f64 (fusion `integra` spent 1,045 of
~1,990 instructions on conversions), and some kernels ran interpreted.

After CPU chunking (merge `4a4e1cdc9f`; interleaved medians, Numba is kernel
time only): drone grid 1 / 8 / 18 threads **270 / 37.6 / 18.6 ms** against
187 / 31.9 / 21.3 ms, so Faber now beats Numba at 18 threads. Fusion 1M at
8 threads is 2.8–3.1 s against 1.29 s. The remaining CPU gap is
single-thread kernel code (fusion 1.34x, drone 1.45x Numba), not scaling.

**Rule.** Device routes are configuration, not source (`--device NAME` or a
`[device]` table in `faber.toml`; suite rule 16). GPU numbers only come
from real device paths (`README.md`, Measurement rules).

### P10. Whole-tensor library operations carry runtime parallelism

**Statement.** When the math is a library-shaped operation (`a * b` on
tensors, `t.sum(axis …)`), write it as the tensor operation; the runtime
owns the parallelization and the blocking.

**Excerpt** (`bench-gpu/numpy-matmul/`, runtime change `9f97190cec`
"perf(rust): parallelize large float tensor matmul by rows" — zero Faber
source changes):

| Large 2048^3 f32 matmul | Median |
| --- | ---: |
| Saved original executable | 486.0 ms |
| Row-parallel runtime (`9f97190cec`) | **47.1 ms (10.33x)** |
| NumPy (Accelerate BLAS) | 6.8 ms |

**Measured effect.** Above. Contrast heat2d, where the *hand-written*
update loop in generated Rust has no vector registers and stays ~5.2x off
Numba despite four application-level rewrites (A6) — the parallelism/vector
win came from the runtime path behind a tensor op, not from source heroics.

**Applicability.** Host Rust backend today (and any backend's library ops);
kernels remain the tool for anything the library does not have.

### P11. Divergent, branchy lanes are legal and fast

**Statement.** A lane body may be a whole irregular computation — nested
branches, inner while loops, early lane exit — not just a uniform arithmetic
expression.

**Excerpt.** drone-mission: "one GPU lane evaluates one scenario, including
its nominal and motor-out missions. The kernel's per-lane mission loop is
branchy and divergent" (`simulations/drone-mission/README.md`,
`src/sweep_kernel.fab`). Measured: 972-scenario grid 7.364 ms / 12-bisection
batch 49.645 ms on Metal (M5 Max), 5.361/36.657 ms on CUDA (RTX 4090),
verified against the scalar f64 model to ~1.4e-6 rel
(`simulations/drone-mission/receipts/bench-2026-10-30/metal/receipt.md`).
swarm-decimal runs its per-entity decision phase the same way; fusion's orbit
kernel is a 1,000-iteration physics integrator per lane.

**Rule.** The independence proof is about *writes*, not about uniformity
(P1); `return thread` ends a lane (check-only in 1.17). One caveat from the
tree: a lane body's *tail* serial inner loop was once miscompiled
(`1169f096b7`, fixed) — keep kernels on a current compiler.

### P12. Respect the store when you count: kernel counters and accumulators

**Statement.** Integer coordinates, lane binders, size reads, reductions, and
scans in kernels are `i32` (`#2448`; `SEM008: nucleum_int_not_allowed` refuses
unsized `int`/`numerus` in kernels); host `apud` coordinate binders are
`trapping<int, 0..E>` (`#2500`). Integer counters that live in lanes are
`wrapping` (or `i32`/`i64` where the range fits, or f32); long f32 sums use
compensated accumulation; `f64` is legal on `--device cpu` and `--device cuda`
but refused on Metal, WGSL, and AMD.

**Excerpt.** bio-md `contacts_lanes` historically counted in f32 ("exact to
2^24 frames") when `mut i32 cnt` was refused (`SEM008 nucleum_trapping_store`)
and `wrapping<i32>` could not be stored back into an i32 tensor on Metal
(failures D1; `workloads/bio-md/src/kernels.fab` header); `gradus`
`topm_chunks` now stores indices directly as `tensor<i32, [P, M]>` instead of
an `f32` scratch workaround. Fusion SPARC: "compensated f32 position
accumulation" in the production orbit kernel
(`benchmarks/sparc-metal-2026-10-31/README.md`). a2-flood splits its clock into
whole+fraction f32 cells (P4).

**Measured effect.** These are load-bearing patterns with receipts: `f64` runs
natively on `--device cpu` and `--device cuda`
(`corpus/reference/kernel/f64-cpu/f64-cpu.fab`), while Metal, WGSL, and AMD
refuse it by name (bio-md D2; scipy-fft's f64 FFT on Metal,
`bench-gpu/scipy-fft/REPORT.md`), and implicit `f64` widening requires
explicit conversion (`SEM011 kernel_float_widening_requires_conversion`). The
contacts kernel meets exactness through its f32 counter.

**Rule.** Math happens in the ether and policies apply at the store
(numeric-model.md rows 2-3; AGENTS.md "math in the ether" ruling). In the
device profile, a trapping store the range rule cannot prove is checked at
run time and traps through the kernel's fault record (ruling 18, option F,
built 2026-11-09 on Metal and the CPU device); a proof removes the check. `i64`,
`u64`, `wrapping<u64>`, `saturating<u64>`, `d64`, and `f64` (on CPU/CUDA) are
legal kernel values with per-target support.

### P13. Declared numeric boundaries are compiler facts — pick the policy that makes the check free

**Statement.** Every numeric cell declares its boundary — a width plus a
policy (`trapping` the default, `wrapping`/`modulus`, `saturating`), with
`trapping<f>` the only float cell that ever errors — and the compiler treats
the declaration as a fact. Where the fact settles the question the check is
not emitted (proven-fitting stores, native-width arithmetic trees); where
the policy itself is mechanical the store is one instruction family
(`trunc`/mask, `smax`/`smin`, clamp); where neither applies the compiler
fails closed (a guarded store, a build error, a target refusal) rather than
guessing. This is the operator's constraints ruling (2026-11-04):
"performance is significantly improved when the compiler knows the exact
boundary of everything involved. Because then it knows facts, and facts can
be used to either fail the build or optimize the path." The principle
states itself once and covers every declared boundary: P12 lives inside it
(lane counters), P2 applies it to extents (`size` generics), P14 tightens
it to sub-width ranges and lengths, and §5 item 1 is the same claim for
shapes (statically-shaped tensors should lower to plain slices — bio-md's
opportunity #1). A11 is its failure mode.

**Excerpt (mechanisms, verified in code).**

- *Rust emitter.* The range prover `exact_int_range` (landed `c023a199c5`)
  computes the inclusive interval of an integer expression from literals,
  declared slot types, tensor-element types (`c9c7a3d197`) and literal
  power-of-two masks — its own doc: "A proof is the licence the exact
  emitter needs to compute a whole expression in a native integer width
  (no `faber::exact` helpers, no `i128` intermediate) and a narrow-store
  emitter needs to skip a checked store whose value is proven to fit its
  slot". `proven_fitting_store`
  (`crates/radix-hir-rust/src/expr/exact_int.rs:1254`) elides a trapping
  store's check when the proven interval fits the cell; with contained
  intermediates the whole `+ − ×` tree emits natively in the cell's own
  width (`400d55c40c`). A `wrapping<u64>` store tree lowers to
  `u64::wrapping_add/sub/mul` with no cap-checked intermediate
  (exact_int.rs:1213-1231); a ranged store is a single `clamp` /
  `rem_euclid` expression at the store site (P14).
- *CLIF.* `int_to_int` opens with the principle verbatim — "A source
  interval contained by the target needs no check, clamp, or mask"
  (`crates/radix-mir-clif/src/lower/convert.rs:1770`) — and `int_store`
  applies trap/clamp/wrap at declared width
  (`crates/radix-mir-clif/src/lower.rs:5609`): trapping is two compares
  plus a guarded trap (an `i64` store of a non-wide value: no check at
  all), wrapping a mask or sign-reduction, saturating `smax`+`smin`.
- *LLVM.* Implicit stores apply the slot policy
  (`crates/radix-mir-llvm/src/emit/exact_int.rs:21-27`): a wrapping store
  is one `trunc` (exact_int.rs:2590), a trapping store is a narrowing
  check into the overflow helper, and a single operation whose result type
  is `saturating<W>` computes the exact value and clamps natively
  (`ExactBinary::Saturating`). Word leaves are exact inside a chain —
  "a word leaf is exact inside a chain; only a ring-marked store reduces"
  (exact_int.rs:281-294) — and listas of modular/saturating words cross
  the array ABI as the plain unsigned carrier of their width
  (`crates/radix-mir-llvm/src/array.rs:699-711`): the policy never costs a
  per-operation instruction.
- *Kernels.* The `kernel_requirements` pass records each width as a policy
  fact (`KernelNumericPolicy::{Exact, Wrapping, Saturating, PolicyFloat}`,
  `crates/radix-semantic/src/passes/kernel_requirements.rs:3740-3775`) and
  every integer value as a symbolic interval (`KernelValueRange` /
  `KernelRangeExpr` over constants, shape extents and parameters,
  kernel_requirements.rs:224-259, serialized in the module artifact). An
  unproven trapping store becomes an explicit requirement
  (`KernelTrappingStore`), and the device lowers it guarded: a value
  outside the slot writes the store's fault-record site and the host raises
  the trap after the launch (`radix_mir::checked_sites`). Only a store no
  value of which can fit is a build error (`SEM008 nucleum_trapping_store`):
  proofs first, per ruling 18.
  A wrapping word reduces once at the store while the exact intermediate
  lives in the host's 64-bit envelope (`modular_carrier_bounds`,
  kernel_requirements.rs:4114-4128). `saturating<W>` kernel stores are not
  lowered on any device row yet (`SaturatingLoweringDeferred`,
  kernel_requirements.rs:353-361).

**Measured effect.** The receipts are the native optimization work on
the diffusion shape (paired windows, complete solves/10 s; goal
`docs/factory/kernel-clusters/native-optimization-2.md`, ledger
`native2-ledger.md`):

| Change | N=1031/T=24 | N=8191/T=12 |
| --- | ---: | ---: |
| Validated baseline | 9,600.8 /s | 2,483.4 /s |
| Phase 2 — range/index proofs (tensor-load intervals, store-check elision, carrier narrowing, unchecked admitted-lane access; head `727c85a009`) | 25,700.6 /s (**2.68x**, +67% vs phase 1) | 5,805.1 /s (**2.37x**, +59%) |
| Phase 3 — adds power-of-two literal div/rem peepholes ("masked stores elide their trap checks", `54d65946b0`), param borrowing, dense stride admission | 34,133.4 /s (**3.57x**, +31.2%) | 7,373.0 /s (**3.00x**, +25.7%) |

Context rows from the same ledger: phase 3 is 1.35x/2.06x *tuned serial
Numba* at the two sizes. The symbol-resolved readouts name the mechanism:
after phase 2 "the i128 `exact::add/mul` chain is GONE: the stencil sum is
two native i64 instructions", branches 13 → 9 per interior iteration, one
fit check fully elided ("the loop range proves `i-1`"). Second receipt:
scipy-fft's check census (`bench-gpu/scipy-fft/CHECKS.md`) — moving the
bit-reversal permutation to `b64`, counting in bounded words and declaring
the seed "a trapping i64 seed whose store is proved to fit" removed whole
check families; the controlled release trial improved **10.562 → 9.933 ms
(~6%)** (`bench-gpu/scipy-fft/REPORT.md`), and the `seed-width` probe
shows the implicit store dropping the `TryFrom` check an explicit `↦`
retained. Boundary, honestly stated: the suite's own three-workload
side study (`e27b22896f`) measured 0.10x-0.005x vs tuned Numba where
per-step reductions dominate — the diffusion row does not generalize.

**Applicability.** Host paths on every backend with a policy-keyed emitter
(Rust, CLIF, LLVM) and the kernel admission machinery on device routes.
For the failure mode — constraints that *add* guards — see A11; for lane
counters specifically, P12.

**Rule.** "Math happens in the ether, and only at the store do we apply any
of the boundary conditions" (operator ruling, F9 26(h); numeric-model.md
rows 2-3). The range rule types a trapping expression by interval
arithmetic over the operands' declared types, "so a store either cannot
fail or is a checked narrowing" (ruling 12); a constant that cannot fit is
a *build* error, not a runtime trap (row 14 — "facts can be used to either
fail the build or optimize the path", exactly); and "a check is still
omitted where the range rule proves the value fits" (ruling 51, §8 — built:
stores key on the destination policy, so a value of any integer policy
stores into a cell and the destination applies to the exact value,
`#2493`/`#2671`; `↦` stays legal). Kernel profile:
proofs first, option F for unproven trapping stores (ruling 18, row 12).
Slot-policy table: `grammar/EBNF.md` "Slot policies" — `modulus<W>`
"reduces modulo 2^W" (hashes, checksums), `saturatus<W>` "clamps to W's
bounds, once, at the store" (pixels, audio, levels).

### P14. Range variants and sized containers — a declared bound narrows the check or enriches the type

**Statement.** The same fact-principle one level tighter. A ranged cell
(`trapping<i32, -2 ‥ 3>`, `saturating<u32, 0 ‥ 8>`,
`wrapping<u32, 0 ‥ 8>`, `list<T, size 1 … ∞>`) declares a sub-width or
length boundary; a `size`-generic extent or literal tensor shape declares
an extent boundary (P2). The declared bound is carried at the plain width
or container and applied once at the store — and it buys whatever a proof
can name: an elided range check (same `proven_fitting_store` path as P13,
now checked against the cell's `[lo, hi]`), an unguarded store, or a
richer static type — a never-empty list whose `first()` returns `T`, not
`T ∪ none`.

**Excerpt.** Canonical exempla:
`corpus/reference/operator-group/saturating-w-lo-dot-dot-hi/ranged-saturating.fab`
— `let saturating<u32, 0 ‥ 8> a ← 20` stores 7 ("the range applies once,
at the store");
`corpus/reference/operator-group/list-t-size-lo-dot-dot-hi/ranged-length.fab`
— "a range whose minimum is one or more is never empty", so `first()` and
`last()` return the element itself. Lowering: "A ranged store policy is
carried by the plain integer of its width; the range is applied at the
store site" (`crates/radix-hir-rust/src/types.rs:85-87`, landed
`c00080035a`); the store text is one `clamp` (saturating), `rem_euclid`
offset by the low end (wrapping) or a check-then-trap (trapping) closure
(`crates/radix-hir-rust/src/expr/exact_int.rs:967-999`), and the elision
proof is `proven_fitting_store` against `[lo, hi]` (exact_int.rs:1254-1266,
1316-1321: "A fitting trapping cell's range check is provably never
taken").

**Measured effect.** Thin — flagged, not claimed. The elision mechanism is
verified in code and its width-level form is measured (P13's suite), but
no receipt isolates a ranged cell against its unranged twin. Ranged integer
types are now admitted in kernels (`#2460`); only ranged *float* types remain
refused (`ISSUE_RANGED_FLOAT_NOT_BUILT`, i.e.,
`SEM008 nucleum_ranged_policy_not_built`). See §6.

**Applicability.** Kernels admit ranged integer cells and enforce their
policies in device lowering (`#2460`; ranged *float* cells remain refused
there — `SEM008 nucleum_ranged_policy_not_built`). On host targets the
ranged stores run on the MIR runner and Rust only (every other target:
`SEM010 ranged_policy_target_unsupported`); list size
ranges are likewise per-target (`SEM010 ranged_list_target_unsupported`).
Caveat for sized *lists*: on the LLVM backend a bounded lista's capacity is
a guard the emitted append enforces (`crates/radix-mir-llvm/src/array.rs:744-766`), and scipy-fft's census found finite list ranges "add shape
guards" — sized lists are correctness and ergonomics there, not speed
(A11). Extent facts (`size` generics) are the always-on form — see P2.

**Rule.** Ranged store policies and list size ranges are landed
(`grammar/EBNF.md`): the width stays explicit
("The representation, the ABI and the kernel index envelope are the
width's; the range refines inside it"), the policy word is mandatory, and
"saturating<u8>" is sugar for "saturating<u8, 0 … 255>" — the range
narrows an existing fact, it never replaces the width.

### P15. Reduction order is an algorithm choice — judge it against exact math, not the previous order

**Statement (operator ruling, 2026-11-05).** A library may choose how it
orders a floating-point reduction, for example a split GEMV that sums P
strided partials and then combines them. That choice is a different, equally
valid algorithm, not drift. Accept it when:
1. greedy outputs (tokens, classes, decisions) are unchanged;
2. an f64 (or exact) oracle at real shapes puts its error inside a bound
   that scales with the reduction length n and the terms' magnitudes
   (about √n · 2⁻²⁴ · Σ|xᵢ| for f32), not a flat 1e-6.
Bit-equality with the old order is not the reference. This matches the
2026-10-28 kernel tiers, which already list reduction reordering as a
default-tier deviation, and the grammar's "device reassociation and its
numeric tolerance belong to the device contract".

**Route agreement is a separate check.** The same program on two routes
(Metal vs CPU device vs CUDA vs the reference host) must agree within the
repository's ~1e-6 tolerance. For a reduction that tolerance is relative to
Σ|xᵢ|, the sum of the terms' magnitudes, not to the result. Otherwise any
honest long f32 reduction "fails".

**Measured case.** Gradus decode's split GEMV (merge `6f841f8`, P=64 over
960/2560-term rows) moved the top logit from 16.363338 to 16.363405 (~5e-6
relative) after 32 layers. Greedy ids are unchanged, and at P=1 the code is
bit-identical to the old path. √960 · 2⁻²⁴ ≈ 1.9e-6 per dot before
cancellation and layer compounding, so this is the expected size.

**Rule.** Don't use `kernel … relaxed` to cover a reduction order:
`relaxed` means approximate `/`, `sqrt` and transcendentals, a different
kind of inexactness.

### P16. Write a reduction as `reduce via`, not as hand-split partial sums

**Statement.** A sum, max or argmax over a tensor is a language reduction.
The compiler turns `reduce via` into a parallel tree across the workgroup;
a hand-split form (a few lanes each walking every P-th element, then a
second kernel adding the partials) leaves each lane a long chain of
dependent loads.

**Excerpt** (RMSNorm statistic, as in `inference` measurements):

```fab
@ public
kernel sum_squares<size D>(tensor<f32, [D]> ssx, mut tensor<f32, [1]> sso) → void {
    sso[0] ← reduce via sum from ssx at [i] thread lane let v {
        return v * v
    }
}
```

**Measured effect (2026-11-08, M5 Max, Metal, no interpreter fallback).** An
RMSNorm over 960 values: `reduce via sum` plus a 960-lane apply runs in
4.1 us; Gradus's hand-split `rms_part` (32 lanes striding 30 loads) plus
`rms_apply_part` (every lane re-adding the 32 partials) runs in 7.7 us.

**Rule.** Reach for `reduce via sum/max/min/argmax` first; a hand split is
only for a reduction the language form cannot express. Call-site `coalesce`
after possibly-empty reductions (`reduce via max from xs at [i] let v { return v } coalesce (-7.0)`)
is legal and canonical per
`corpus/behavior/reduction/coalesce-after-a-maximum-fills-only-an-empty-source/main.fab`;
only `coalesce` on non-optional reductions (e.g. `sum`) or inside the
reduction clause is refused. Grouped `sum` and `count` use `per [key[i]]`
and need no `thread lane let … { … }` term when the term is the element
itself. A kernel may `return` the grouped result, bind it with `let`, or
copy it into a `mut` output with `⇇` (the single into-operator; `⇜` is
retired); Metal and the CPU device run these natively (no interpreter
fallback), a float sum bucket being the exact sum of its terms rounded once.

### P17. GEMV as the `⇇ ·` glyph; the compiler owns its parallel form

**Statement.** A matrix × vector product is `y ⇇ w · x` (a rank-1 `x`).
The Metal body shares each row tile across all 64 invocations of its
workgroup (four rows for short literal projections, eight otherwise): since radix `3a852636b0` with one accumulator per row, and since
2026-11-09 with four-wide loads and a `simd_sum` reduction (one barrier)
instead of a threadgroup tree. It beats the hand-written split-K GEMV.

**Measured effect (2026-11-08, M5 Max, Metal; `inference` rungs).**
The [49152, 960] output head 0.33 ms (572 GB/s); one layer's seven
projections 0.080 ms; every GEMV of a 32-layer token 3.2-3.5 ms. Gradus's
split-K `gemv_part` + partial sum: 0.40 ms, 0.106 ms and 4.3 ms. With the
2026-11-09 body: one layer 0.0515 ms, the token's GEMVs 2.75 ms (527 GB/s),
the head 0.34-0.35 ms. In a standalone harness the reduction was worth about
0.6 ms a token and the four-wide loads about 0.3 ms: on small matrices, the
cost of meeting the partials matters as much as the loads. The glyph is
also closer to exact math (worst 3.6e-8 of sum |a b| against 3.2e-7 for the
old ascending-k body).

**Rule.** Write the glyph; do not hand-split a GEMV. An imported generic
glyph kernel needs radix `07ba6afd0f` (device-form `⇇` in generic
templates).

#### Short direct GEMV fill receipt (2026-11-11; throughput acceptance open)

**Rule for KIR's `Target.fill.gemv_rows_per_workgroup`.** A literal direct
GEMV with `1 < M < 1024`, `K > 1`, `N = 1` uses **four rows and 64 lanes**
(workgroup **16x4**, grid `1 x ceil(M/4)`). At/above 1024 rows it retains
8x8 and `ceil(M/8)`. A shared-input launch uses four rows when **every**
product is below 1024 rows; each product rounds its tiles separately, never
crossing buffers. Thus a 320-row projection has 80 rather than 40 groups;
qkv-glyph has 400 rather than 200. Runtime-extent, static vector-grid,
batched, and non-GEMV launches retain their existing contracts. The target
specializes the carried launch, not the portable canonical matmul recipe.

The 64 K-split slots, packed-four stride 256, scalar stride 64, two
`simd_sum` groups and ordered two-part final addition are unchanged. Merely
shrinking to **8x4** would change the reduction order; **16x4** does not.
Every output byte agrees with the eight-row body over 32 physical-Metal
shape/layout pairs: 2x3, 7x7, 17x259, 320x960, 960x960, 960x2560, 1023x37,
and the unchanged 1024x960 control, each with F32/F32, BF16/F32, F32/BF16
and BF16/BF16 operands. Inputs have signed, varied exponents and nontrivial
significands, not the rungs' exact dyadic sums. The shared-input partial-tile
fixture also agrees **exactly** with separate products, with one product
launch rather than two.

**Environment and validity.** Apple M5 Max, 32 GPU cores, 36 GiB unified
memory; macOS 27.0.1 (26A434). AC power, `lowpowermode 0`, no `powermode`
key, and no recorded thermal/performance warnings at both boundaries.
This was a shared host, **not a reserved idle-GPU window**: the ramp window
11:43:10–11:44:57 EST started at 6% GPU utilization and ended at 0% in
three one-second samples; host load fell from 42.41 to 19.50. The later GPU
clock window 11:47:20–11:47:30 started with utilization samples 0%, 15%, 0%
and ended 0%, 0%, 0%; load at start was 12.12. These are exploratory
measurements, **not proof of the requested ~527 GB/s or a 1.2x F32 gain**.
Do not substitute the cache-resident qkv bandwidth for streaming bandwidth.

**Named rungs, every sample retained.** Existing debug Faber copied before
edits vs the single post-change debug build; strict Metal, fresh processes,
`--limit 2 --start 4096`. Order: before/after, after/before, before/after.
Each cell is before -> after **us/unit**; `*` means the harness flagged
that sample NOT STRAIGHT. All stdout matched the independent corpus oracles.
qkv-stacked is an **unchanged** 1600-row control; its large spread is further
evidence against claiming a speedup from this window.

| Round | gemv-layer | qkv-glyph | qkv-stacked control |
| --- | --- | --- | --- |
| 1 | 69.3* -> 80.2 | 8.2 -> 9.8 | 10.4 -> 6.9 |
| 2 | 179.7* -> 161.4 | 8.6 -> 7.3 | 6.2* -> 4.4* |
| 3 | 170.1* -> 98.9 | 9.1 -> 7.6 | 10.1 -> 4.4 |

The post-change gemv-layer rows are **491.2, 244.0, 398.3 GB/s**;
qkv-glyph is **625.1, 840.3, 804.5 GB/s** (cache-resident). An earlier
`--limit 1` pre-change exploratory ramp was gemv-layer 68.2 us (flagged
NOT STRAIGHT), qkv-glyph 6.8 us and qkv-stacked 4.3 us; it is not used as a
quiet baseline. No samples are excluded to manufacture the target.

**Resident kernel differential.** Three alternating pairs per row below,
1024 dispatches per command buffer over up to 128 MiB of rotating weights;
GPU command-buffer start/end timestamps exclude CPU encoding, allocation,
compilation, transfer and readback. Both variants warm up before measurement;
all output bytes are checked before and after timing. These are ordinary
strict (`fast_math = false`) emitted direct bodies, not the MIR interpreter.
All numbers are **us/GEMV**, in sample order. 1024/2560-row cases are
unchanged eight-row controls.

| Shape | left/right | Before (8 rows), three samples | After, three samples |
| --- | --- | --- | --- |
| 320x960 | F32/F32 | 5.855, 4.553, 4.474 | 4.460, 4.363, 4.323 |
| 320x960 | Bf16/F32 | 31.098, 30.813, 30.850 | 16.360, 16.423, 16.459 |
| 320x960 | F32/Bf16 | 7.116, 6.986, 7.024 | 6.545, 6.517, 6.650 |
| 320x960 | Bf16/Bf16 | 6.816, 6.597, 6.659 | 6.128, 6.098, 6.227 |
| 960x960 | F32/F32 | 11.198, 11.674, 11.122 | 11.878, 11.197, 11.428 |
| 960x960 | Bf16/F32 | 32.243, 31.666, 31.923 | 17.502, 17.506, 17.467 |
| 960x960 | F32/Bf16 | 10.514, 10.388, 10.658 | 10.151, 10.378, 10.522 |
| 960x960 | Bf16/Bf16 | 7.965, 8.064, 8.145 | 7.602, 7.678, 7.663 |
| 960x2560 | F32/F32 | 29.986, 28.603, 28.634 | 28.850, 28.681, 29.158 |
| 960x2560 | Bf16/F32 | 81.886, 81.587, 81.457 | 43.884, 43.948, 43.818 |
| 960x2560 | F32/Bf16 | 27.436, 27.304, 27.958 | 27.440, 26.733, 27.258 |
| 960x2560 | Bf16/Bf16 | 19.609, 19.800, 19.653 | 18.485, 18.388, 18.715 |
| 1024x960 | F32/F32 | 11.853, 11.794, 12.088 | 12.128, 11.567, 11.604 |
| 1024x960 | Bf16/F32 | 32.251, 31.959, 31.884 | 31.852, 31.875, 31.957 |
| 1024x960 | F32/Bf16 | 11.480, 11.282, 11.321 | 11.293, 11.222, 11.164 |
| 1024x960 | Bf16/Bf16 | 8.640, 8.205, 8.252 | 8.183, 8.315, 8.357 |
| 2560x960 | F32/F32 | 28.855, 28.521, 29.271 | 28.274, 29.680, 29.162 |
| 2560x960 | Bf16/F32 | 34.911, 35.040, 34.739 | 34.641, 34.964, 34.796 |
| 2560x960 | F32/Bf16 | 28.304, 28.233, 28.484 | 28.128, 28.365, 28.503 |
| 2560x960 | Bf16/Bf16 | 13.742, 13.911, 13.926 | 13.677, 13.574, 14.328 |

For F32 320x960 the median is 4.553 -> 4.363 us, **269.9 -> 281.6 GB/s**
(weights only); the larger unchanged F32 2560x960 control is about 340 GB/s
in this harness. This does not reproduce the review host's 470/527 GB/s.
A bounded additional two-row candidate sweep was also tried; its F32
320x960 pairs were 9.312/9.346, 10.070/9.122, 9.870/9.203 us, while
960x960 was 17.388/17.799, 16.914/17.953, 17.101/18.108 us. The changed
absolute floor indicates renewed contention; it gives no basis to replace
the conservative four-row rule with two. The timing helper allows only
2, 4 or 8 for that ignored sweep; ordinary correctness tests always use
the production rule.

**Reproduce** (reuse the one Faber build for all named rungs). The direct
fill policy and its Metal tests were deleted with the MIR emitter, so only the
ramp replays the recorded rungs:

```bash
cargo build -p faber
scripta/corpus-ramp --case gemv-layer --case qkv-glyph --case qkv-stacked \
  --limit 2 --start 4096 --faber "$CARGO_TARGET_DIR/debug/faber" --json target/gemv-fill/ramp.json
```

**Launch-policy boundary (historical).** The product prepared the launch
through the feature-gated Metal adapter, forwarding the backend's fill policy
without a wrapper or another kernel; the adapter and the policy were deleted
with the MIR emitter. The open-core gate then observed Faber at **104/104**
private crate references and the module adapter at **76/76**, and no budget
was raised. The measurements above are unchanged records.

Base source: `d903e3512a`, including the prefill changes. Faber executable
SHA-256 before: `c6939c768bcc7dca2aa84cff4339f45aaa8d9f13d1243cdcebf84c08cf2db698`;
after: `ce12b96a33c2853a32a85be090944560c040bfafcb331b7ab97e237177823e06`.
The before executable was already present at session start (not rebuilt for
this receipt). Full MIR, Metal and Faber crate tests pass. The named CPU
corpus checks pass for gemv-layer and qkv-stacked; qkv-glyph's strict CPU
route refuses with ENGINE002 on **both** before and after binaries. Metal
qkv-glyph passes its oracle in every ramp. Remaining acceptance work: reserve
a quiet GPU, rebuild/take a matched release baseline and variant, and
establish the short-projection streaming and named-rung bandwidth target.

#### Public-adapter recheck (2026-11-11)

The boundary-only correction above was rebuilt once and checked after
merging the current runtime and route-agreement changes. No Metal kernel
or launch-policy source changed in this recheck. All four changed crates'
lib/integration tests pass: **8,290 passed, 710 explicitly ignored**. The
32-case physical-Metal bitwise differential and the exact shared-input
partial-tile test pass again. Stage 2, grammar tags, formatting, and the
open-core boundary gate pass. The requested strict all-target Clippy run
still encounters existing findings (first, `missing_errors_doc` on the
unchanged `validate_regions_for_caller` API); the non-pedantic all-target
probe also finds nine existing Metal test-helper lints. These are not
stage-2 failures. The named CLIF/CPU corpus checks pass for gemv-layer and
qkv-stacked; qkv-glyph retains its previously documented ENGINE002 refusal.
All three named **Metal** rungs pass every stdout oracle.

**Named-rung rechecks.** Same M5 Max and macOS as above; the one new debug
Faber has SHA-256
`ff07568443a95fd9fda842e962de31624b8875f9f084abf39d68895023443292`.
Both ramps used `--start 4096 --repeat 3`, with every point the median of
three fresh processes. AC power, `lowpowermode 0`, no `powermode` key,
and no thermal/performance warnings at both boundaries of each ramp.
The first window, 12:17:55–12:18:49 EST, sampled GPU utilization
**0/0/0%** before and **8/0/0%** after; load was 15.70 -> 16.01.
The second, 12:20:06–12:21:37 EST, sampled **0/0/0%** before and
**7/0/0%** after; load was 15.66 -> 13.98. The first ending sample includes
the just-completed work; the following two show an idle GPU. This is still
a shared host, not a reserved GPU or a matched release before/after pair.

| Rung | `--limit 2`, us/unit; GB/s | Straight? | `--limit 3`, us/unit; GB/s | Straight? |
| --- | --- | --- | --- | --- |
| gemv-layer | 75.1; 524.2 | yes | 71.7; 549.5 | yes |
| qkv-glyph | 8.0; 767.1 | **no** | 7.7; 798.5 | yes |
| qkv-stacked (unchanged control) | 4.7; 1320.3 | yes | 4.4; 1384.0 | yes |

These named-rung observations reach/exceed the requested bandwidth range,
but qkv is cache-resident, and aggregate layer bandwidth is not isolated
320-row streaming bandwidth. The original before/after observations above
are retained, not relabeled as a matched baseline for this binary. A causal
1.2x F32 short-projection gain and the isolated 470 -> 527 GB/s result
remain unproved.

**Resident-kernel recheck.** The same ignored differential benchmark and
128 MiB rotating-weight method, three alternating samples per variant,
with every output byte checked again. The 12:17:00–12:17:54 EST boundary
samples were **65/0/0%** before and **93/0/0%** after; AC, low-power mode
off and no thermal/performance warnings at both ends, load 18.51 -> 15.70.
Compilation is inside this observed window but outside the device timings.
All samples below are retained, including the large first F32 sample.
Numbers are us/GEMV; 1024/2560 rows remain unchanged eight-row controls.

| Shape | left/right | Before (8 rows), three samples | After, three samples |
| --- | --- | --- | --- |
| 320x960 | F32/F32 | 9.975, 4.696, 4.684 | 5.062, 4.720, 4.523 |
| 320x960 | Bf16/F32 | 31.202, 30.977, 31.084 | 16.591, 16.618, 16.672 |
| 320x960 | F32/Bf16 | 7.731, 7.252, 7.302 | 6.738, 6.796, 6.850 |
| 320x960 | Bf16/Bf16 | 6.960, 6.707, 6.704 | 6.241, 6.233, 6.238 |
| 960x960 | F32/F32 | 11.222, 11.024, 11.395 | 11.615, 11.489, 11.454 |
| 960x960 | Bf16/F32 | 31.949, 31.808, 31.828 | 17.509, 17.512, 17.538 |
| 960x960 | F32/Bf16 | 11.134, 10.931, 11.074 | 10.692, 10.756, 10.771 |
| 960x960 | Bf16/Bf16 | 8.430, 8.079, 8.103 | 7.735, 7.600, 7.677 |
| 960x2560 | F32/F32 | 30.120, 29.744, 29.936 | 29.837, 29.912, 30.477 |
| 960x2560 | Bf16/F32 | 88.955, 82.325, 81.620 | 44.507, 44.564, 44.188 |
| 960x2560 | F32/Bf16 | 27.549, 27.093, 30.766 | 26.913, 26.920, 27.023 |
| 960x2560 | Bf16/Bf16 | 25.561, 19.848, 20.205 | 18.824, 18.365, 19.279 |
| 1024x960 | F32/F32 | 12.239, 12.383, 12.220 | 12.385, 12.523, 12.043 |
| 1024x960 | Bf16/F32 | 32.729, 32.356, 32.268 | 32.405, 32.134, 32.184 |
| 1024x960 | F32/Bf16 | 12.143, 11.885, 11.704 | 11.771, 11.682, 11.656 |
| 1024x960 | Bf16/Bf16 | 8.745, 8.411, 8.381 | 8.374, 8.425, 8.410 |
| 2560x960 | F32/F32 | 30.126, 29.731, 30.623 | 30.283, 30.353, 31.402 |
| 2560x960 | Bf16/F32 | 41.032, 34.686, 34.761 | 34.709, 34.665, 34.427 |
| 2560x960 | F32/Bf16 | 29.641, 29.088, 29.624 | 29.380, 29.309, 28.912 |
| 2560x960 | Bf16/Bf16 | 13.702, 13.987, 13.933 | 13.605, 13.740, 13.955 |

In this recheck, F32 320x960's median is 4.696 -> 4.720 us, while
960x960 is 11.222 -> 11.489 us and 960x2560 is 29.936 -> 29.912 us.
The earlier 320-row improvement is therefore not reliably reproduced;
the 960-row F32 result is slightly slower. Do not claim a uniform F32
speedup or replace this evidence with BF16's much larger gains. The public
adapter itself is a re-export of the same policy, not a changed device path.

### P18. Spread serial work across lanes: split attention

**Statement.** A reduction over the context should give many lanes a short
walk each, not give one lane per head the whole context. The split decode
attention (`inference/attention-decode-split`): partial softmax
statistics over 64 lanes per head merged per head, one exp per score in its
own lane, and a split-K context sum whose neighboring lanes read neighboring
V elements.

**Measured effect (per layer, M5 Max, Metal).** Context 64 / 512 / 2048:
32 / 37 / 59 us split, against 26 / 139 / 545 us for Gradus's
`softmax_wide` (15 lanes) + `attn_wide` (every lane recomputing its head's
exponentials). At context 2048 that is about 1.9 ms per token instead of
17.4 ms.

**Rule.** Count the lanes a kernel launches against the work each walks. A
kernel with fewer lanes than a GPU has cores, each walking hundreds of
dependent loads, is latency-bound however few bytes it moves (A12).

### P21. Attention's softmax is `.softmax()` over masked scores

**Statement.** Write decode attention's softmax as one row operation: the
scores kernel writes -3.0e38 past the query position, and `.softmax()` over
the `[heads, context]` scores gives those columns 0. Since radix
`368c36ee53`/`12157a5d85` a run-time-sized `.softmax()` runs on Metal, and
its body reduces each row per SIMD group when the width is a multiple of 32.
Since 2026-11-09, when the width is a multiple of the 128-lane workgroup, the
workgroup's four SIMD groups share one row's maximum and sum through
threadgroup memory, so a row is scanned once per workgroup, not once per SIMD
group.

**Measured effect (2026-11-09, M5 Max, Metal, idle GPU; `inference/softmax-decode`).**
15 heads at context 64: 1.5 us per softmax copied into a reused buffer, 2.0
us returning a fresh output, against 12.4 us for the three split kernels
(softmax_part, softmax_fin, probabilities). At context 2048: 4.6-5.0 us
(13.0-13.4 us before the workgroup-shared statistics) against 19.0 us split;
at 512, 2.0-2.1 us (3.9 us before). decode-layer at context 2048 went from
134.9-140.1 to 125.7-128.8 us per layer. Larger run-time shapes gained 2.3-3.7x
(64 x 4096: 0.11 to 0.034 ms; 2048 x 4096: 2.9-4.0 to 0.83-0.92 ms). (The
2026-11-08 figures that had the split ahead at 2048 were taken on a shared
GPU.)

**Literal shapes are never slower (since 2026-11-09).** A literal-shape
softmax used to take older bodies that rescanned the row per element: 13.0 us
at `[15, 512]` and 89.8 us at `[15, 2048]`. It now takes the same body as a
run-time width, 1.9 and 4.2 us, slightly under the run-time form's 2.0 and
4.6 us. The one-thread-per-row body is kept only where it wins, from 1024 rows
and 1024 wide. Write the shape you know; a literal must never cost speed, and
if it does, that is a compiler defect.

**Norms too (2026-11-09).** `x.rms_norm(...)` and `x.layer_norm(...)` now take
the same shared-statistics body and the same 128-lane launch; they launched
one thread per workgroup and rescanned the row per element, so a run-time
RMSNorm went from 0.091 to 0.0036 ms at `[15, 2048]` and from 46 to 0.76 ms
at `[2048, 4096]`, and a LayerNorm by 13-87x. Use the norm glyphs; do not
hand-roll a norm kernel to get speed.

**Many wide rows (2026-11-09).** With many wide rows, or a width SIMD groups
cannot divide, a row operation whose result the kernel only returns or copies
out (`return x.softmax()`, `out ⇇ x.layer_norm(...)`) takes one SIMD group
per row: softmax at `[2048, 4096]` 1.06 to 0.18 ms, at `[16, 2049]` 0.134 to
0.016 ms. A result the same kernel reads again keeps the per-element body, so
keep a row operation as its kernel's last step when the shape is large.

**Few, very wide rows (2026-11-10, `training/softmax-wide`).** A row
of 1024 or more is now owned by one workgroup whatever the row count, and its
statistics fold in a fixed order (128 interleaved partials, then a halving
tree) that a workgroup, a SIMD group or a single lane computes identically.
`.softmax()` at `[256, 49152]` went from 14.37 to 0.415 ms on AC (35x), 1.62
times the three hand-split kernels and about 2 times MLX. The lesson is
general: to make a reduction independent of the launch width, fix its fold
order, never fold it on one lane. The serial version that preceded this fix
was bit-identical across launches and cost about 800 ms per call (battery).

**Rule.** Write the row operation; never hand-split a softmax. In a loop that
runs it every token or layer, copy it into a buffer allocated once
(`out ⇇ x.softmax()` in the kernel, a `mut` output at the call): a fresh
result costs a fixed ~0.5 us per call, which shows on short rows.

### P19. A strided loop is `for range a ‥ b step <literal>`, not `while`

**Statement.** Since radix `c454ab94da` a kernel accepts a range with a
positive literal step: the checker bounds its binder by the unit-step range,
and lowering needs no run-time step check. It is faster than the `while`
stride kernels used to need.

**Excerpt.**

```fab
for from o at [p] thread lane let e {
    mut f32 acc ← 0.0
    for range p ‥ 960 step 32 let k {
        acc ← acc + x[[k]] * x[[k]]
    }
    o[[p]] ← acc
}
```

**Measured effect.** 3.8 us per launch against 4.6-5.1 us for
`while k ≺ D { ...; k ← k + Q }` (32 lanes, 960 values, M5 Max, Metal).

**Rule.** Write the step you mean. A literal step needs no run-time check.
A run-time step (`step s`) is admitted since 2026-11-09: the binder keeps
the unit-step bounds, and a step that is not positive traps through the
kernel's fault record before any iteration, as on the host. The Metal
counted-loop path still unrolls only unit steps.

### P20. Several GEMVs over one shared input: plain statements are the fast form

**Statement.** Write independent projections of one input as ordinary glyph
statements in one kernel (`q ⇇ wq · x`, `k ⇇ wk · x`, `v ⇇ wv · x`; likewise
gate/up). On Metal, direct statically shaped F32 products into distinct mutable
outputs share one launch. The weights keep their original separate buffers:
no load-time stacking copy or library layout change is needed.

**Measured effect (`inference/qkv-*`, M5 Max, AC, 2026-11-10).**
Three straight alternating pairs: plain statements **4.478 us**, stacked
**4.285 us** (medians, a **4.5%** gap); before: plain **13.0 us**, stacked
**4.23 us**. The plain form is now one launch, **2.9x faster** than its old
three-launch form, without changing weight layout. A non-straight noisy pair
is recorded separately in the inference README, not hidden in the median.
The original 2026-11-08 figures were 14.9 us (three glyph launches), 13.5 us
(hand-fused split-K, two launches), and 5.5 us (stacked weights, one launch).

**Rule.** Prefer the plain statements. The compiler routes each row tile to
its matrix and output, keeping the existing parallel GEMV body and reduction.
Different inputs, dependent products, views, run-time extents and unsupported
layouts retain the unfused route. The detailed admission, alternating-run
measurements and correctness receipts are in `inference/README.md`.

### P22. Matrix × matrix as the `⇇ ·` glyph; size the tile to the launch

**Statement.** A matrix product is `y ⇇ x · w`. On Metal the f32 body
(K a multiple of 8) gives each 64-invocation workgroup a 32 × 16 output
tile: A and B are staged through threadgroup memory with `float4` loads
per K slice of 16, and each simdgroup multiplies 2 × 2 SIMD-group matrices
of 8 × 8 from the staged tiles. The earlier body also used SIMD-group
matrices, but one 8 × 8 output per workgroup: every multiply-accumulate
needed two fresh loads from device memory, so it ran at about 4 TFLOP/s.

**Measured effect (2026-11-09, M5 Max, AC, `training`).** One layer's
seven forward products at T = 256: 1.21 ms before, 0.625 ms after (8.0
TFLOP/s, 1.17 times MLX). Their fourteen backward products: 2.79 ms before,
1.26 ms after (1.23 times MLX).

**What made it fast, and what set the tile.** Reuse per workgroup: each
staged slice now feeds 32 × 16 outputs instead of 8 × 8. The tile size came
from how Faber launches: one launch at a time, so a product must fill the
GPU by itself. At T = 256 a 64 × 32 tile leaves 40 to 320 workgroups per
product, and a forward layer took 1.13 ms (prototype, serial launches)
against 0.68 ms with 32 × 16; with launches free to overlap, as MLX runs
them, the 64 × 32 tile did the same layer in 0.38 ms. The larger tile is
about 15% faster on a 4096 square. Keeping the recipe's own launch grid
and letting surplus workgroups return cost 0-4% against a dedicated grid
and kept the launch shared with CUDA.

**Rule.** Write the glyph. Before choosing a GPU tile, count the
workgroups one launch gives at the shapes that matter, and time it with
launches serialized the way Faber runs them: a benchmark that lets
independent launches overlap (MLX, or a harness that batches them) favors
large tiles that lose under Faber's dispatch.

### P23. Prefill attention as batched `⇇ ·` over the key/value groups

**Statement.** Attention over T prompt rows is two batched products over
the KV groups, the group's query heads stacked as rows (GQA:
`[KG, group·T, DH] · [KG, DH, T]`, then `P · V` with `[KG, T, DH]`), with
the scale, causal mask and row softmax between them. Not per-lane
kernels that compute one score or one context element each with a serial
64-term or T-term loop, and not scores against the whole cache capacity
when the prompt starts at position 0. Example: `gradus:prefill`
(`q_heads`, `k_heads_t`, `v_heads`, `batched_matmul`, `mask_scores`,
`unflat_scores`, `merge_heads`).

**Measured effect (2026-11-10, M5 Max, battery, SmolLM2-360M, T = 1032).**
Attention for 32 layers: ~237 ms of GPU time as per-lane kernels, ~67 ms
as batched products (scores 19, context 17, softmax 13, mask 10, the
rank-2 round trip 8). Whole prefill with the two host fixes below: 920-990
ms to 190-194 ms; llama.cpp pp1032 on the same battery state: 61 ms.

**What made it fast.** Batched products on Metal now take the simdgroup
body (radix 8e65e530fa; before it they ran the 8 × 8 cooperative body at
~0.8 TFLOP/s, and the batched form was 5.3 ms per layer against ~2 ms
after). The GQA share needs no copy of K or V per head.

**Softmax.** `.softmax()` on the rank-3 `[KG, group·T, T]` scores with
run-time sizes runs over the last axis, the leading axes folded into rows
(radix, 2026-11-10; before it, the mask wrote rank-2 rows and a pass copied
them back). Prefill of 1032 tokens on battery: 172-176 ms to 131-158 ms.

**Still open.** A fused attention kernel (scores, mask, softmax and context
without the `T × T` scores in memory); see section 5.

**Host side, also measured here.** A large `tf32[...] {}` on the clif host
cost ~12 ns per element (a vector of boxed values; ~540 ms for prefill's
scratch) until radix 40dcc24d80, and its first launch streamed every zero
byte to the device until 24b6ff9eeb (~55 ms). Both are fixed: a zero fill
is deferred and cleared on the device. Allocate scratch once per request
anyway; it is still device memory.

### P24. Avoid materialized scale/mask tensors in attention (`gradus` `#74`)

**Statement.** Pass a scalar `f32 scale` on the score GEMM and use
`scores.softmax_causal()` directly, instead of materializing `[T, T]` scale
or causal-mask tensors in device memory.

**Excerpt** (`gradus/src/kernel.fab`, `score_gemm` / `causal_softmax`):

```fab
@ public
kernel score_gemm<size T, size d>(tensor<f32, [T, d]> query, tensor<f32, [d, T]> key_transposed, f32 scale, mut tensor<f32, [T, T]> output) → void {
    output ⇇ (query · key_transposed) * scale
}

@ public
kernel causal_softmax<size T>(tensor<f32, [T, T]> scores, mut tensor<f32, [T, T]> output) → void {
    output ⇇ scores.softmax_causal()
}
```

**Rule.** Keep attention scaling as a scalar parameter and let `.softmax_causal()`
own the causal guard and row-wise max-subtract/exp/sum recipe. Eliminating
the `[T, T]` scale and mask buffers removes quadratic allocation and host
upload traffic.

### P25. Direct coordinate-sliced KV writes (`gradus` `#74`)

**Statement.** Update KV cache slots `pos ‥ pos + T` with a direct `thread lane`
slice loop instead of an indicator-tensor GEMM (`history + block · rows`).

**Rule.** An indicator-tensor GEMM allocates a `[C, T]` 0/1 matrix and touches
every element of the capacity buffer on every append. A direct `thread lane`
loop over the incoming `[T, K]` rows writes only the target slice `[pos ‥ pos + T]`
in place.

### P26. Pre-allocated KV & hybrid state arenas (`gradus` `#49`, `#51`, `#51-hybrid`)

**Statement.** Pre-allocate sequence state once in typed arenas —
`FullKvArena`, `RingKvArena`, `ConvStateArena`, and `RecurrentStateArena` —
with in-place circular writes (`kwpos % kwwin`) and zero-copy transactional
`branch` / `commit_prefix` / `rollback`.

**Rule.** Avoid per-token cache reallocation or copying during speculative
decoding and hybrid (attention + conv/recurrent) decode loops: ring buffers
advance modulo the window (`kwpos % kwwin`), and speculative branches track
prefix cursors without duplicating backing tensors.

### P27. Compact host-side sampling & flat slicing (`gradus` `#76`)

**Statement.** When sampling on the host, compact candidates immediately after
`top_k` (`top_k_compact`) before running `softmax_dense`, `top_p`, or `min_p`;
short-circuit no-op filters (`eog_ids.length() ≡ 0`,
`repetition_penalty ≅ 1.0`); and slice `logits.data[base ‥ base + vocab]`
directly.

**Rule.** Running `softmax_dense` / `top_p` / `min_p` over `top_k` survivors
instead of the full vocabulary turns O(V) per-token host work into O(K), and
direct flat slicing avoids copying whole-prompt logit tensors.

### P28. In-place quantized bit unpacking & packed device GEMV (`gradus` `29b39eb`, `0729b4d`)

**Statement.** Unpack quantized high bits in place (e.g., `Q5_0` in
`gradus/src/quant/q5_0.fab`) and run device GEMV directly over packed weight
representations (`GroupAffine` in `gradus/src/quant/group_affine.fab`) rather
than dequantizing whole weight matrices to `f32`.

**Rule.** Keep weights in their packed representation on the device so
memory-bandwidth-bound GEMVs read quantized bytes directly.

### Launch facts (2026-11-08, M5 Max, Metal; CUDA `sm_80` floor)

From `inference/launch-cost` and ablations of `decode-layer`:

- A dependent launch costs 1.1-1.7 us whatever its lane count (1 to
  49152), dimensionality, scalars or math; each extra buffer adds about
  0.1 us; rotating kernels or buffers adds almost nothing.
- Composition is free: a decoder layer costs the sum of its kernels (GEMVs
  79.0 + attention 39.2 + small kernels 32.8 = 151 us against 148.5 us).
- So a small kernel that costs 3-12 us is spending that time on the GPU
  in its own serial loops (A12), not on launching.
- **CUDA `sm_80` floor (`#2504`):** CUDA devices below `sm_80` are refused
  with a capability error.

### Serial compute windows (2026-11-11, M5 Max, Metal)

**Change.** Untimed dispatches now retain one **serial** compute encoder per
64-launch window, including `launch_same_entry` shares. A commit ends it;
`write_async`, `clear` and `clear_on_device` end it before their blit and the
next dispatch opens another in the same command buffer. Tracked, directly
bound buffers and serial dispatch order preserve dependencies. Timed dispatches
still end an encoder each, including the stage-counter attachment path.
Discarding an uncommitted driver also ends its encoder, without submitting it.

**Identity and conditions.** Matched baseline: `d903e3512a` (includes the
prefill merge `a84a84511b`); candidate: that source plus the runtime change
(production `lib.rs` Git blob `6a75944179e00b7b907535c8ba54edd48e549cfe`).
Both are `cargo build -p faber`, default dev profile, same compiler/features;
not release or the historical 4.1 ms/token configuration. M5 Max / Mac17,14,
macOS 27.0.1 (26A434), one Metal partition, default scheduling/QoS, no thread
budget overrides. AC at **both start and end of every rung**; no battery on
this desktop. `pmset -g` and `pmset -g custom` publish **no `powermode` field**;
`lowpowermode = 0` at start and end. IOAccelerator device and renderer
utilization were both 0% for three consecutive one-second samples at start
and after draining each rung. Runs were serial, not concurrent with our GPU
tests. The shared host was not reserved: CPU load and possible background
GPU work remain limitations; peak process memory was not measured.

Binary SHA-256 (copied before measuring, then reused unchanged):

- Before: `3785c74b061cd248fbe4cd8ac46bd737694fa6c84a18cb2ea1800b63b479c83e`
- After: `55a5eb5f6271a80b882573707c3ae7f4a806b34e46e92159176ea20bbcc60dfd`

An initially cached binary lacked the prefill change's receipt field; **all
rung numbers from that stale binary were discarded**. The baseline above was
rebuilt from the starting source, then the candidate restored and rebuilt.
No compiler/KIR changes were made for this experiment.

**Rung boundary.** Fresh `faber run --device metal <case> -- <n> [64 <readback>]`
processes, no `--stats` (which would request per-launch timing). One checked
`n=1` warmup per binary is discarded. Three pairs of small/large `n` follow,
with binary order before/after, after/before, before/after. Each complete
stdout is checked against that case's `+++ text stdout` oracle outside timing;
all warmups and measured runs passed. Per-pair unit time is
`(wall(large) - wall(small)) / (large - small)`; report the median of those
three slopes. Startup, JIT, allocation, fills and the final host oracle are
in each process's wall time; the slope removes their approximately fixed
cost, rather than timing encoding without completion.

| Rung | n pair | Before slopes | After slopes | Before → after median |
|---|---|---|---|---|
| launch-chain (us/launch) | 4096, 262144 | 3.8819, 3.9047, 3.8835 | 3.5965, 3.4763, 3.6770 | 3.8835 → 3.5965 |
| decode-token 64 0 (ms/token) | 256, 1024 | 6.0430, 5.4131, 5.7043 | 5.9360, 5.0844, 5.6282 | 5.7043 → 5.6282 |
| decode-token 64 1 (ms/token) | 256, 1024 | 7.3139, 9.9792, 7.8269 | 6.4891, 7.4671, 6.7490 | 7.8269 → 6.7490 |

Raw wall seconds, each cell `small / large`, in each binary's sampling order:

| Rung / binary | Discarded n=1 | Pair 1 | Pair 2 | Pair 3 | 1-min load start → end |
|---|---|---|---|---|---|
| launch-chain / before | 0.074186 | 0.069647 / 1.071363 | 0.071513 / 1.079114 | 0.080130 / 1.082251 | 12.57 → 12.33 |
| launch-chain / after | 0.074244 | 0.069874 / 0.997947 | 0.070779 / 0.967840 | 0.081775 / 1.030614 | 12.57 → 12.33 |
| decode-token 64 0 / before | 1.168071 | 2.742610 / 7.383631 | 2.449463 / 6.606709 | 2.406776 / 6.787704 | 12.33 → 13.75 |
| decode-token 64 0 / after | 1.151548 | 2.576401 / 7.135268 | 2.708924 / 6.613749 | 2.504224 / 6.826687 | 12.33 → 13.75 |
| decode-token 64 1 / before | 1.220454 | 2.788718 / 8.405765 | 2.925599 / 10.589632 | 3.461208 / 9.472281 | 13.30 → 17.73 |
| decode-token 64 1 / after | 1.080931 | 2.768666 / 7.752308 | 2.737125 / 8.471826 | 3.103690 / 8.286901 | 13.30 → 17.73 |

**Interpretation.** Launch-chain improved by about 0.287 us/launch (7.4%).
Decode without per-token readback changed by only 0.076 ms/token (1.3%), well
inside the sample spread. With readback the observed difference was 1.078
ms/token (13.8%), but the host load and wide before distribution make that
an indicative observation, **not a demonstrated causal token speedup**. The
review's reasoned 0.3–0.5 ms gain is not established by this receipt. Preserve
these mixed results; repeat on a reserved host with a release compiler before
making a production throughput claim.

**Both driver entry points, timed and untimed.** The ignored
`system_driver_launch_window_timings` test runs 16,384 dependent in-place
increments, six completed runs per mode (first discarded), checking the exact
result after every run. `launch_same_entry` uses shares in batches of 64 with
the same buffer and bytes layout as ordinary launches. Host time is encode
through `sync`; GPU time is the sum of command-buffer GPU intervals (not
per-dispatch timestamps on the untimed path). Baseline was measured before
editing the production driver; the final candidate repeat is shown below.
These are non-interleaved diagnostic samples, with AC/lowpowermode=0 preflight
and postflight as above; do not infer a timed-path optimization from their
spread. Timed mode still takes one encoder per dispatch.

All five retained samples below are **us/launch**, converted from the raw
nanosecond counters by dividing by 16,384,000. Host/GPU medians:

| Timing / entry | Before host / GPU | After host / GPU |
|---|---|---|
| untimed / launch | 1.0500 / 0.9233 | 0.9064 / 0.8806 |
| untimed / launch_same_entry | 0.8925 / 0.8719 | 0.9504 / 0.8822 |
| timed / launch | 5.5973 / 5.2722 | 6.1159 / 5.7614 |
| timed / launch_same_entry | 6.4868 / 6.1173 | 6.7869 / 6.2544 |

Raw driver distributions (host / GPU):

- untimed launch, before: [1.1608, 1.0500, 1.0323, 1.0420, 1.1812] / [0.9336, 0.9121, 0.9233, 0.9229, 0.9789]
- untimed launch, after: [1.1094, 0.9849, 0.9064, 0.8877, 0.9029] / [0.9004, 0.8989, 0.8806, 0.8639, 0.8755]
- untimed batch, before: [0.8925, 0.8832, 0.8834, 0.9938, 0.8968] / [0.8719, 0.8649, 0.8596, 0.8913, 0.8733]
- untimed batch, after: [0.9286, 0.9141, 0.9774, 0.9504, 0.9603] / [0.8728, 0.8789, 0.8822, 0.8861, 0.8894]
- timed launch, before: [5.5973, 5.3904, 5.5347, 6.3474, 6.5692] / [5.2722, 5.1088, 5.2286, 5.9371, 6.3085]
- timed launch, after: [5.5323, 5.5467, 6.1159, 7.1473, 6.5822] / [5.1474, 5.2054, 5.7614, 6.0767, 6.2516]
- timed batch, before: [6.4770, 6.1947, 6.4868, 6.5351, 7.2947] / [5.9948, 5.8323, 6.1173, 6.1915, 6.9806]
- timed batch, after: [6.5036, 6.3732, 6.7869, 6.8950, 8.9575] / [6.1514, 6.0420, 6.2544, 6.6011, 8.7155]

An earlier candidate repeat had host/GPU medians of 0.9016/0.8813 (untimed
launch), 0.8861/0.8709 (untimed batch), 5.6026/5.2616 (timed launch), and
5.3965/5.0870 (timed batch). The final repeat above is retained rather than
selecting the most favorable samples. There is no consistent batch or timed
improvement; the mode controls demonstrate the noise floor.

**Reproduce.** Build each source version once, preserve its binary, then run
only these named rungs, checking stdout on every invocation. For the exact
paired receipt, use n=1 warmups and the n pairs/order above with external
monotonic wall timing. The existing ramp is a convenient independent check:

```sh
cargo build -p faber
scripta/corpus-ramp --case launch-chain --start 4096 --limit 1 --repeat 3 --faber "$FABER"
scripta/corpus-ramp --case decode-token --extra '64 0' --start 256 --limit 10 --repeat 3 --faber "$FABER"
scripta/corpus-ramp --case decode-token --extra '64 1' --start 256 --limit 10 --repeat 3 --faber "$FABER"
cargo test -p radix-device-metal --lib system_driver_launch_window_timings -- --ignored --nocapture --test-threads=1
```

Correctness coverage: Metal crate unit/integration tests, Faber Metal-selected
unit tests and ordered/repeated buffer-reuse integrations, plus exact encoder
identity/window tests, timed timestamp counts, compute→blit→compute ordering
for both clears and staged uploads, bound host writes, partial batch failure,
and drop with Metal API validation enabled. No corpus cases, grammar tags,
or expected results were changed. Full corpus legs remain the integration
hub's check; only these named rungs and focused device proofs were run here.

---

## 3. Anti-patterns, with measured costs

### A1. Host loops over tensor elements (the Python-style loop) on the Rust backend

**Tempting form.** `for exclusive F let t { … x[[t, i, 0]] … }` in host code,
built `-t rust`. It checks clean, is numerically perfect, and it was the
slowest shape in the repository at the Oct-28 tree.

**Measured cost.** bio-md host at `28a6d8e073` (2026-10-28): **12-42x slower
than serial Numba on the same algorithm** (RMSD 0.967 s vs 32 ms = 30x; Rg
0.674 s vs 16 ms = 42x; contacts 8.77 s vs 0.71 s = 12x; and 0.018x-0.24x of
the best expert); ~30 ns per pair-evaluation vs Numba's 1-3 ns. Cause per the
README: each element read is `Tensor::index_get(&[t, j, 0])` through `accipe`
on `Arc<Mutex<Vec<T>>>` (runtime shape, strides, offset, edge-policy view,
temporary index array, a lock), the counter is `exact::add` in i128 plus
`store::<i32>`, and `for range` becomes an `iter::from_fn` closure with
`checked_add`. numpy-matmul's baseline runtime contraction was 37-70x off
NumPy for the same class of reason (generic tensor path, i-k-j, no
parallelism).

**Landed fix (2026-11-24, `#1959`).** The rank-three plain-slice lowering
lowers a chain of proven `for range` clauses over one dense statically-shaped
pair to plain slices with a row-major linear binding and no per-element index
check; unproven accesses decline to the checked fallback. The same bio-md
host source then measured 0.0258 s RMSD (31.3x), 0.0236 s Rg (24.1x) and
0.756 s contacts (9.6x) against its pre-lowering twins in one paired session
— beating serial Numba on RMSD (0.0258 s vs 0.032 s). The Oct-28 rows above
are that pre-lowering receipt; do not quote them as the current host cost.

**Partial engineering fix (2026-11-05, merge `ba907ad857`).** A lane loop
(`for from t at [i, j] thread lane …`) with a plain scalar body now takes
each tensor's storage lock once for the whole loop on the rust route, for
any number of read and written tensors of one shape. A view read is
snapshotted once instead. The per-element lock remains for host loops that
are not lane loops, and for lane loops that read one storage under two names
or write the tensor they iterate (both decline to the checked loop).

**Fix.** Move the loop into a kernel and run a device route (P1-P3), or
express it as a whole-tensor library operation (P10). When the host path is
unavoidable, keep it flat and bulk at the edges (P7): the plain-slice
lowering removes the per-element cost for proven rank-3+ range chains
(`#1959`, above), and a proven-but-checked access outside that shape is
still a compiler finding to report, not a reason to distort the source.

### A2. Debug CLIF or the MIR runner for hot code

**Tempting form.** `cargo build -p faber` + `faber build -t clif`, or
`faber run` of kernels with no `--device`, because both "just run".

**Measured cost.** integer-dot: debug CLIF **201-223x slower than Numba**
(smoke 6.9x, medium 201x, large 223x); the *same fused source* on release
Rust is 14-16x — i.e. CLIF cost 14-15x on its own
(`bench-gpu/numba-integer-dot/RESULTS.md`, `OPTIMIZED_RESULTS.md`).
bio-md: clif is 4.8x off rustc on scalar code *with bit-identical output*,
and cannot run the real workload at all (no fs/process/clock leaves, no
tensors: failures C1-C3). The MIR runner is two orders slow (bio-md: contacts
7.9 s for 5M pair-evaluations; the full workload would be ~400 s vs 3.89 ms
on Metal). heat2d's interpreted device-MIR CPU engine measured seconds where
the native AOT application measured milliseconds
(`bench-gpu/numba-heat2d/PARALLEL_REPORT.md`).

**Hidden form (2026-11-05).** `--device cpu` does not guarantee native
kernels. When Cranelift declines a lane kernel, its body runs in the MIR
interpreter, with no message. rocket-nozzle-flow on `--device cpu`: 93% of
worker time is the interpreter running lane bodies (`evaluation_ns` 3.7 s
of 4.0 s; 930,515 evaluator invocations against 528,102 native ones). Check
`--stats-file` for `native_evaluations` before you trust a CPU-device
number.

Update (2026-11-05, merges `678cd469af`, `15cd893169`):
- **The fallback is now loud.** `info[ENGINE001]` names why a host half runs
  on the interpreter. `info[ENGINE002]` names each kernel on the interpreted
  lane engine, with the Cranelift decline or verifier text.
- **The nozzle and fusion declines are closed:** bool `and`/`or`, float `%`
  and libm math, and reduction helpers that failed Cranelift's verifier.
  rocket-nozzle-flow lanes went from 57% to 100% native (kernel CPU 35.1 →
  0.31 ms per step), and fusion magna is all native.
- **Output never shows a decline.** The interpreter prints the same bytes, so
  only the native-versus-evaluator counters or the note reveal it.

**Fix.** `faber build -t rust --release` for host programs; `--device
cpu|metal|cuda` for kernels. Note that on CLIF-JIT, dense-float matmul now
takes an unboxed fast path (`#2503`) and host scalar math calls `libm`
directly (`#2490`), though `-t rust --release` remains the primary AOT host
route. The runner stays as the oracle. Every `faber
run` refuses an interpreter landing (exit 69, `ENGINE001`/`ENGINE002`) and
names the gap, instead of producing a slow number; only `--device interpreter`
runs on the interpreter.

### A3. Synchronizing the device every kernel call (wait-per-commit)

**Tempting form.** Launch a kernel, read something back, launch the next —
host and GPU alternating idle.

**Measured cost.** a2-flood: 142.3 s with wait-per-commit vs **59.6 s** with
in-flight command windows (host waits only at read/sync/fault points) —
2.4x, the single largest step in the whole ledger journey; final GPU
utilization 95.7% with 6 blocking waits for 332 submits
(`ledger/wall-clock.jsonl`, last row; commit family "Metal: keep command
buffers in flight instead of waiting for each batch to complete",
`0407f4ab1a` et seq.).

Launches are cheap; reads are not (launch probe, 2026-11-05, merge
`aead9befa2`; trivial lane kernel, 20,000 launches, median of 5):

| Route | Launch, no read | Launch + host read |
| --- | ---: | ---: |
| Metal | 1.5 µs | 152 µs |
| CPU device, 1 / 4 threads | 5.9 / 6.3 µs | — |

Each host read of device data costs a full GPU round trip. rocket-nozzle-flow
does about 53 of them per step, so its Metal step is ~8.5 ms, almost all
waiting. Count your read-backs per step before you count launches.

**Small launches use CPU threads only once priced.** Since merge
`4a4e1cdc9f` a lane-grid kernel is cut below its 128-lane workgroups after
its first launch has been timed, when each chunk would run at least 100 µs
and 10x its own overhead. The first launch of each kernel is never cut, and
reductions and scans stay one chunk.

**A buffer first written by a kernel became a host observation point
(found 2026-11-05).** The runtime fixed a buffer's lifetime class at its
first kernel use. A buffer first bound as a `mut` output then forced a
download and wait after every later write. On Gradus decode that was ~484
blocking waits per token, every submit. Until the runtime fix lands, Gradus
works around it by reading each scratch and cache buffer once before its
first write ("priming", `decode_step.prime1/prime2`), which cut waits to 3
per token and decode from ~200 ms to ~30 ms per token on its own. If a
device program shows a blocking wait per launch, check this first.

**Fix.** Batch step groups inside one `do device` region, keep dt on the
device (P4), read state on a schedule (P3). The runtime now keeps windows in
flight; the author's job is to stop giving it reasons to wait.

### A4. Default tier where relaxed verifies

**Tempting form.** Leaving every kernel default (`kernel …`) because it is the
default and "safe".

**Measured cost.** ~2x solve time on division-heavy float kernels (a2-flood
note; drone-mission default-tier refresh 1.88-1.91x, P6).

**Fix.** `kernel … relaxed` on launch entries whose results verify within
tolerance; keep integer/decimal kernels default (they lose nothing); verify
with `faber run --safe` and keep that receipt.

### A5. Per-element decode/encode and per-item upload paths

**Tempting form.** A loop that walks the file bytes and stores one element at
a time; a host that builds inputs item by item.

**Measured cost.** a2-flood G21: 120.7 s vs a load inside an ~18 s wall
(P7). Fusion SPARC host input path: 19.185 s vs 4.296 s wall for identical
GPU time. bio-md shows the payoff of the bulk form: 30 ms for 120 MB.

**Readback form (2026-11-12).** Reading a big device tensor into a host list
costs the same per-element price. On the clif-jit host, `tensor.flatten()`
decodes every element into a boxed runtime value and pushes it into a new list,
and a `vector<f32, size 4>` element becomes a list of its own. A 1.39M-cell
vec4 state took about 86 ms per read. The bulk byte form,
`tensor ↦ list<b8> via le`, is refused for vector elements
(`tensor_to_list_b8_element_unsupported`) and refused on clif-jit for every
element type (`Convert … Tensor->Array`). a2-flood paid 29 s of an 86 s solve
on 338 such reads (P3).

**Fix.** `via le` bulk conversion both directions (P7); pass whole tensors to
kernels, never per-item host round trips. For what the host needs from a large
device tensor, compute it on the device and read the small result (P3).

### A6. Hand-rolled "vectorized" shapes on the Rust backend

**Tempting form.** Rewriting the flat update as explicit vectors, row
windows, or grouped multi-output scalars to "help the compiler vectorize".

**Measured cost.** heat2d large grid vs Numba: flat 5.49x, windows 5.93x,
vector 7.38x, bulk 5.15x — every clever variant neutral or worse; explicit
vectors lowered to fixed arrays/`from_fn` with no SIMD; row windows still
emitted checked reads and added a copy (`bench-gpu/numba-heat2d/REPORT.md`,
`BACKEND_EXPERIMENT.md`). numpy-matmul's source-side serial candidates
(panel blocking ~603 ms, indexed accumulators ~597 ms, scalar microtiles
~1200 ms) all lost to the plain kernel under row parallelism
(`bench-gpu/numpy-matmul/OPTIMIZATION.md`).

**Fix.** Write the flat whole-tensor form first; spend the effort on route
and library operations (P9, P10); record the residual gap as compiler
evidence (the heat2d slice-ABI/SIMD experiment is exactly that).

### A7. Host-side task threading wrapped around non-scaling work

**Tempting form.** `@ answer` task fan-out over rows because "more threads"
(the annotation was spelled `@ call` when this receipt was taken; `@ call`
is retired — `#2486` renamed the responsum annotation to `@ answer`, la
`@ ad`).

**Measured cost.** scipy-fft: medium regressed 0.181 → 0.441 ms from W=1 to
W=8; large flat-to-slower (10.4 → 12.0 ms) while SciPy's own workers scaled
5.0 → 2.9 ms — per-task setup and frame copying ate the compute
(`bench-gpu/scipy-fft/REPORT.md`).

**Fix.** Prefer device lanes (cpu workers) or runtime-parallel library ops;
if host tasks are the only tool, measure the sweep and keep the serial
control row. (CPU *device* workers do scale when the work is lane-shaped:
heat2d 4 workers = 2.57x its 1-worker time; fusion cpu-4 = 2.4x reference —
but note heat2d's absolute engine cost, A2.)

### A8. Writing across coordinates / returning scalars from kernel entries

**Tempting form.** One rank-2 output `[N, 9]` written from a rank-1 lane
loop; `fn k(...) → f32` returning a reduction.

**Measured cost.** Not a slowdown — a wall: `SEM010
filum_independence_unproven / inconsistent_written_coordinate` and
ABI-synthesis refusal ("requires at least one output local"); both cost the
fusion spike a rewrite (GAPS.md S1, S6).

**Fix.** One rank-1 `mut tensor` per output column; scalars through a
one-element tensor (P8).

### A9. Unproven indexes and trapping counters in lane bodies

**Tempting form.** Reading `clock[base + 1]` with an unconstrained `i32`
parameter; `mut i32` counters in lanes; float→int casts for cell lookup.

**Measured cost.** `WARN033 unproven_kernel_index` keeps one compare per lane
per access (bio-md D3 on every `x[[t,i,k]]` of the size-generic kernels;
re-confirmed today on a2-flood's clock helpers). Trapping i32 counters are
refused outright at the time (`nucleum_trapping_store`, bio-md D1; since
2026-11-09 they are checked stores that trap on overflow); `wrapping` could
not be converted back into an i32 tensor on Metal at the time. Unbounded helper
indexes also hit `nucleum_wide_intermediate` / `nucleum_extent_unproven`
(fusion S2). Narrow integer arithmetic whose exact value can leave its type
(`x * 3`, `(a + b) / 2` over `i32`, a 48-bit masked `u32` product) was refused
on Metal ("the `i64` value it needs has no native Metal lane"); since
2026-11-09 device lowering carries exactly the intermediates the range rule
flags in the signed 64-bit carrier and checks their store, so the math is
exact until the store on Metal, as on the host. Kernels with no flagged
intermediate compile unchanged (the inference rungs' Metal source is
byte-identical).

**Fix.** Bound the index once (`x ↦ 0 ‥ N` range conversion, or a bounded
integer search as in fusion's `cella()` — which also avoids float→int in the
kernel); write integer coordinates, lane binders, size reads, reductions,
and scans in `i32` (`#2448`; `SEM008: nucleum_int_not_allowed` refuses
unsized `int`/`numerus` in kernels; host `apud` coordinate binders are
`trapping<int, 0..E>`, `#2500`). Store integer indices directly (e.g.
`gradus` `topm_chunks` now stores `tensor<i32, [P, M]>` instead of an `f32`
scratch workaround); split long time bases (P4, P12).
Guards the range rule reads (`if n ≥ 1 and n ≤ 960`) keep a value at its
own width: a flagged intermediate costs 64-bit arithmetic and a store check.

### A10. Expecting f64 kernels on Metal/WGSL/AMD, or quoting GPU numbers from non-device paths

**Tempting form.** "Just use f64 in the kernel for precision on Metal"; "the
runner showed 8 s so the GPU will too".

**Measured cost.** `f64` is legal in kernels on `--device cpu` and
`--device cuda` (`corpus/reference/kernel/f64-cpu/f64-cpu.fab`), but Metal,
WGSL, and AMD refuse `f64` by name (bio-md D2; scipy-fft's f64 FFT on Metal,
`bench-gpu/scipy-fft/REPORT.md`), and implicit `f64` widening requires
explicit conversion (`SEM011 kernel_float_widening_requires_conversion`) —
discovering this late costs a precision redesign (bio-md wrote QCP twice: f64
host, f32 kernel, failure L1). Runner/CLIF numbers as GPU claims are invalid
by rule (`README.md`, Measurement rules) and wrong by 2-3 orders (A2).

**Fix.** Use `f64` on CPU/CUDA when binary64 is needed, or plan `f32` (or
`d64`/`i64` where the target carries them) from the start on Metal/WGSL/AMD,
with compensated accumulation where long sums demand it (P12); take GPU
numbers only from real device routes.

### A11. Constraint annotations that create guards instead of removing them

**Tempting form.** Narrowing every counter to a trapping range "so the
compiler knows the bound"; giving working lists finite size ranges as a
"reserve hint"; doing bit permutation in mathematical integers because the
values happen to be small.

**Measured cost.** An emission-census cost, not a timing (flagged as
such). scipy-fft's check census (`bench-gpu/scipy-fft/CHECKS.md`):
"Narrowing every counter to a trapping range is therefore not
automatically better: a counter of range [0,L] incremented by one has the
type-level interval [1,L+1]. Unless the loop guard's fact reaches that
proof, the compiler must check the store." Loop-guard facts and relations
such as `k < m` are *not* inputs to the arithmetic proof — only literals,
declared slot types, tensor element types and literal masks are. Finite
list ranges "add shape guards; do not use them as a reserve hint", and the
LLVM backend enforces a bounded lista's capacity in emitted append code
(`crates/radix-mir-llvm/src/array.rs:744-766`). The census also records the
positive twin: moving bit-reversal to `b64` made "repeated exact integer
width/cap helpers disappear" — the boundary must be one the prover reads,
not an invariant only the algorithm knows.

**Fix.** Pick the policy that makes the store check-free by construction
(`wrapping`/`saturating` words, P13); keep counters in the width whose
interval the prover already proves (tensor element types are proven since
`c9c7a3d197`); use `bN` for bit patterns, never mathematical integers; let
`for range` extents carry loop bounds (P2); annotate a range only where
the value's proven interval already fits it — then, and only then, the
check elides (P14).

### A12. Few lanes walking long serial loops

**Tempting form.** One lane per head or per partial, each walking the whole
context or every P-th element: it is the obvious serial algorithm placed in
a lane.

**Measured cost (decode-layer kernels at context 64, M5 Max, Metal).**
`softmax_fin` (15 lanes, two 64-step loops with exp) 11.6 us; `scores` (each
lane a 64-step dot over a cache row) 8.8 us; `rms_part` (32 lanes striding
30 loads) 5.7 us; against 1.1-1.7 us for any small kernel without such a
loop. Together the small kernels of a SmolLM2 token cost about 2 ms of a
5.6 ms token.

**Fix.** A language reduction (P16), a row operation such as `.softmax()`
(P21), or more lanes each walking less (P18).

### A13. Loop bounds the compiler cannot place

**Tempting form.** `for exclusive count` over an unguarded `i32` parameter,
or over a mutable or converted copy of a guarded one (`if n ≥ 1 { mut i32 m
← n; for exclusive m … }`), in a hot kernel loop. An immutable copy of the
same type (`let i32 m ← n`) keeps the guard's floor.

**Measured cost.** The same 32-step loop: 2.3 us with an unproven bound,
against 1.5 us once its direction is proven and 1.2 us with a literal
bound. The general walk tests the step's sign, the bound and an overflow
brink every step, and Metal does not unroll it.

**Fix.** Loop to a `size` generic (1.2 us when the kernel is instantiated
at a literal shape, as fast as a literal bound), or guard the bound with a
literal floor (`if count ≥ 1`) and loop to it or to an immutable copy of it
(1.5 us). Literal-step ranges for strides (P19).

### A14. A GEMV as one lane per output row with a serial dot

**Tempting form.** `gemv_lane`: each lane owns a row and walks it.

**Measured cost.** One layer's seven projections: 0.63 ms per layer
(63 GB/s) against 0.080 ms for the glyph (P17); a lane per row reads rows
uncoalesced and leaves most of the GPU idle at 960-2560 rows.

**Fix.** The glyph (P17).

### A15. Per-visit kernel sequences are launch-bound on the CPU device

**Tempting form.** "It is lane kernels, so add threads."

**Measured cost (table-build version; Schelling receipts).** The strict,
interleaved 2D run (57,121 cells, about 9.8k moves) took 419 s at one CPU
thread, 302 s at four (1.39x), and 363 s at eight (1.16x). Each visit runs a
fixed 16–17 small lane-kernel sequence whether or not it moves, so adding
workers does not remove dispatch cost. Metal 2D took 15 s on the same
table-build version. Its 3D run took 19 s and recorded 9,234,809 launches,
9,032 submits and 100 blocking waits (176.8 ms total, one per round
readback). These figures are recorded in the 2026-11-08
`stage3-cpu-2026-11-08/README.md` and `stage4-metal-2026-11-08/README.md`
receipts under `simulations/schelling-nd/receipts/`, not timings of the
later coordinate-adjacency build.

**Update (coordinate adjacency).** The engineering pass removes the C × OFF
neighbour table and computes adjacency from coordinates. That pass measured
Metal 2D at 22 s rather than the table-build 15 s, and 3D at 31 s rather than
19 s (medians of three); branchy coordinate tests cost 1.4–1.6x for those
shapes. It does not remove the per-visit board sweeps: the Schelling
`simulations/schelling-nd/GAPS.md` §13 still identifies missing
conditional launch/scatter as the obstacle to skipping satisfied visits. The
later receipt is
`simulations/schelling-nd/receipts/big-boards-2026-11-08/README.md`.

**Rule.** Do not expect more CPU threads to amortize a fixed per-visit kernel
sequence. Choose the route per workload (P9), keep readbacks scheduled (P3),
and do not carry the old table-build wall times forward as coordinate-build
measurements. Metal is the measured route for dynamics at scale; CPU-device
runs remain useful for exact route/thread parity.

---

## Scalability: one source, many placements (kernel clusters)

Not a speed pattern — a scalability discipline, per the operator's framing
(2026-11-04). Placement — threads, partitions, worker processes, owned
buffers — is execution configuration, never simulation logic: "Source code
contains no hostnames, ranks, worker identities, physical-device ordinals,
communication calls, or topology-dependent branches"
(`docs/factory/kernel-clusters/delivery.md`, R1-R3). The same source must
run unchanged on the sequential reference, on local partitions, and across
worker processes. This is the route-selection rule (P9) one level up: the
route is a flag, and here the flag names a topology.

**The surfaces (verified in code).** `--partitions N` splits one logical
device into N partitions sharing the total `--threads` worker budget; on
CUDA each partition takes its own physical device
(`crates/faber/src/commands/run.rs:1151`). `--cluster TOPOLOGY` is
"explicit worker placement and budgets for the logical device"
(`crates/faber/src/cli/mod.rs:997`): certificate-bound identities and
per-partition thread counts and byte budgets
(`crates/faber/src/package/cluster/config.rs`) — a *declared* topology the
coordinator validates before execution. The placement planner then decides
per buffer from kernel facts: `acceptance/c4-slab-placement` (need
3141fe65, S4) documents the taxonomy — a lane-written tensor only read
back on the host is a **slab** (one partition owns it); a tensor a
single-lane kernel reads anywhere is a **replica** (forced by the reader).
A slab needs a reflected slab origin, and the KIR launch image states none,
so the static table reports every buffer as a replica today.

**What placement buys and costs (measured).** From
`docs/factory/kernel-clusters/cpu-baseline-2026-10-31.md` (medians,
complete solves/10 s, both pinned sizes; the diffusion shape again):

| Placement | N=1031/T=24 | N=8191/T=12 |
| --- | ---: | ---: |
| CPU MIR, 1 thread | 187 | 45 |
| CPU MIR, 18 threads | 497 | 148 |
| shared-six (6 partitions, one shared store), 18 threads | 502 | 147 |
| private-six (6 private stores, one process), 18 threads | 341 | 206 |
| three-by-two (3 worker processes, 2 private partitions each), 18 threads | 50 | 27 |

Read honestly: the worker budget scales (2.66x/3.29x from 1 to 18
threads); private stores beat the shared store on the larger grid
(1.40x) but lose on the small one; and the three-process route is slower
than local at both sizes — the report's own words: the results "do not
demonstrate a speedup from distributing this simulation" and "do not
separate network, coordinator and scheduling costs". These rows establish
that placement is real, accounted, and observation-identical — not that it
is fast yet.

**The boundary today (facts, not checks — same principle as P13).** The
private-partition planner admits only what it can prove: the canonical dot
workload is refused with `E_DEVICE_UNSUPPORTED: kernel has no verified
private-partition execution plan`
(`bench-gpu/numba-integer-dot/parallel/cluster-diagnosis.md`) — the
planner admits rank-1 lane grids and the ungrouped `SumI32` reduction
(i32 `[N]` → i32 `[1]`), while the dot kernel's grouped i64 `GridReduce`
is outside every current plan. Slab binding is refused in the live runtime
before any child runs (`crates/radix-device-core/src/span_slab_test.rs`,
`refusal=slab_buffer_in_launch`). The spanning planner and its facts exist
(`crates/faber/src/package/device/span_plan.rs` `SpanFacts`; the spike's
phase 3 — spans, LaunchId ordering, perf peepholes, param borrowing —
merged as `6cd3b4c3c2`, with the perf gate itself `504ba6d2c3`); the slab
execution ABI is required work (§5 item 7). A placement the compiler can
prove (lane-local writes, owned ranges) is free; a placement it cannot
prove is a refusal, never a silent split.

---

## 4. Scenario-author checklist: write this shape first

1. **Hot loop is a kernel.** `kernel name(…) → void` (or `kernel name(…) relaxed → void`
   if the tolerance admits) — never host `for exclusive` over tensor indexes. One
   lane per element / particle / scenario; inner sequential work as
   `for exclusive N` over `size`-generic extents (a guarded or `size` bound
   walks one direction and unrolls on Metal; an unproven bound does not:
   A13).
2. **One writer per coordinate.** Output tensors are written only at the
   lane's own coordinate; K outputs = K rank-1 tensors; scalar results go
   through `tensor<T, [1]>`.
3. **Neighbors are view reads.** `shift(...).edge<clamp|wrap>()` bound before
   the loop, read at `[i, j]`; computed boundaries are guards on the lane
   coordinate.
4. **Control signals are device reductions.** `reduce via max/min/sum …`
   into a device tensor; call-site `coalesce` after possibly-empty `max`/`min`
   is legal and canonical, while `coalesce` on non-optional reductions (`sum`)
   or inside the reduction clause is refused. A small no-lane kernel turns the
   results into dt.
5. **State stays on the device.** Step groups batched in one
   `do device { … } catch err { … }`; readbacks on a schedule (and sized to
   one plane/tensor, not per element). Inside `do batch` / `do all`, avoid
   host reads of a tensor written by an earlier launch in the same block
   (`WARN038 batch_host_sync`).
6. **I/O is bulk `via le`** in both directions, sizes centralized as
   literals/constants.
7. **Tier decided per kernel**: `relaxed` for float launch entries, default
   for integer/decimal; a `--safe` receipt beside the fast one.
8. **Counters/accumulators** follow kernel store policy (f32 / `wrapping` /
   per-target i64/d64), compensated where sums grow.
9. **Route per workload**: device route for lanes; `-t rust --release` for
   genuine host code; runner/reference only as oracles; never a perf row.
   Under `faber run --device <gpu> --stats` (or `--stats-file`),
   read `device.runtime.gpu_launch_count` for GPU kernel launches,
   `device.runtime.cpu_launch_count` for CPU dispatches, and
   `device.runtime.launch_count` for the CPU+GPU total,
   `device.runtime.command_submit_count`,
   `device.runtime.blocking_wait_count` and
   `device.runtime.blocking_wait_ns` in the run artifact. They are JIT-host
   runtime counters captured after the final flush; stats do not force the MIR
   interpreter or request per-launch GPU timing (`device.timed_launches` stays
   zero and `device.untimed_launches` records untimed launches). Confirm the
   route by checking there is no `ENGINE001`/`ENGINE002` diagnostic. Do not use
   the CPU-engine `native_evaluations`/`evaluator_invocations` coverage fields
   to certify this JIT-host route.
10. **Measure per `bench-gpu/README.md`**: paired, interleaved, fresh
    processes, receipts; shared-host noise is ±15% (bio-md) — design the
    margin so the claim survives it.
11. **Boundaries declared, not rediscovered.** Pick the store policy that
    makes the check free (P13): default `trapping` where the range rule or
    a proof already fits; `wrapping`/`saturating` words for counters and
    clamps; `bN` for bit patterns; ranges only where the value's proven
    interval already fits them (P14) — an annotation the prover cannot
    read adds a guard (A11). Extents stay `size` generics (P2).
12. **Placement is a run flag, not source.** `--device`, `--threads`,
    `--partitions`, `--cluster` carry the topology; the package stays
    placement-free and must check and run unchanged on every route (P9,
    Scalability section).
13. **No interpreter fallback.** A silent interpreter fallback once made
    whole simulations look 10-100x slow. Every `faber run` now refuses an
    interpreter landing with a refusal that names the gap to close; only
    `--device interpreter` runs on the interpreter (2026-11-10).
14. **Reductions and products are language forms.** A sum, max or argmax
    is `reduce via` (P16); a matrix × vector product is the `⇇ ·` glyph
    (P17, using the single `⇇` into-operator; `⇜` is retired); a strided
    walk is a literal-step range (P19). Count lanes against
    the serial work each walks (A12).

---

## 5. Open compiler-side opportunities (referenced, not judged)

Recorded here as references for scenario authors; none is evaluated by this
pass.

1. **Lower statically-shaped tensors to plain slices in the Rust (and clif)
   backend** — bio-md README "Top three improvement opportunities" #1.
   **Landed for the Rust rank-3+ proven-range-chain shape (`#1959`;
   measured 2026-11-24 at 9.6-31.3x on the bio-md host path — A1 and the
   section 1 update).** The clif side and host shapes outside the admitted
   chain remain open; heat2d's slice-ABI/SIMD proposal
   (`bench-gpu/numba-heat2d/BACKEND_EXPERIMENT.md`) still records the
   wider experiment.
2. **Give clif the leaves and types a real program needs** (tensors or float
   lists, fs/process/clock, template escapes) — bio-md #2 (failures C1-C4);
   CLIF-JIT dense-float matmul now takes an unboxed fast path (`#2503`) and
   host scalar math calls `libm` directly (`#2490`), while general scalar
   codegen remains off rustc.
3. **Kernel precision and reduction core** — `f64` is legal on CPU and CUDA
   but refused on Metal/WGSL/AMD (with explicit conversion required for
   widening, `SEM011 kernel_float_widening_requires_conversion`); pairwise/Kahan
   lowering of `reduce`/`sum` and a small-matrix SVD/eigensolver in Norma
   (bio-md #3, failure L1) remain open; runtime-extent `via le` has landed
   (P7 applicability).
4. **ABI/launch conveniences observed by fusion** (S6: scalar returns from
   entries; multiple top-level reductions per kernel) — currently worked
   around by one-element tensors and split kernels.
5. **List-capacity ergonomics** — reservation removes reallocs (19→1) but
   was wall-neutral in the microbenchmark
   (`bench-gpu/list-append/RESULTS.md`); noted as evidence, not a
   recommendation.
6. **Consume the policy/range facts the semantics already prove.** The
   facts exist end to end (P13's mechanisms) but several emitters leave
   them on the table: the HIR Rust emitter does not read
   `flow_range_index`'s proven index facts (scipy-fft `CHECKS.md`); the
   conservative interval proof rejects trees whose intermediates touch a
   value a native carrier could hold (`range-arithmetic.fab` probe — a
   proof-precision opportunity); `saturating<W>` kernel stores are
   deferred on every device target row (`SaturatingLoweringDeferred`,
   `kernel_requirements.rs`); ranged integer types are now admitted in kernels
   (`#2460`), while ranged *float* types remain refused
   (`ISSUE_RANGED_FLOAT_NOT_BUILT`, i.e.,
   `SEM008 nucleum_ranged_policy_not_built`) and list size ranges are
   runner+Rust only; kernel index containment from declared ranges is
   "the later parts of the series" (`grammar/EBNF.md`). Each is a
   facts-available-but-unused row in the P13 sense — the boundary is
   declared, the check still emitted.
7. **Widen the private-partition planner and land the slab ABI.** The
   cluster planner admits rank-1 lane grids and the ungrouped i32 `SumI32`
   reduction only
   (`bench-gpu/numba-integer-dot/parallel/cluster-diagnosis.md`);
   grouped/i64 reductions and rank-2 lane sources
   are refusals, and slab binding is refused before any child runs
   (`span_slab_test`). The Scalability rows stop at three-by-two until
   these land. Update 2026-11-05: rank-two private lane facts landed
   (`5cd0b6663d`), and halo layouts grow to wider proven read radii
   (`657ae97cea`).
8. **Say when a CPU-device kernel falls back to the interpreter, then close
   the declines.** `image.rs` drops the Cranelift `compile_chunk` decline
   without naming the kernel (see A2's hidden form). Done 2026-11-05: every
   fallback is loud (`ENGINE001`/`ENGINE002`); since 2026-11-10 every one is
   refused (no fallback at all), and the nozzle/fusion declines are closed. Still declining in the
   corpus sweep: 34 kernel programs (was 40).
9. **Adaptive CPU chunking.** Done 2026-11-05 (merge `4a4e1cdc9f`).
   Per-chunk cost now follows the compiler's proven write extents (9 targets
   of 4 MiB: 15.1 ms per chunk → 9.8–266 µs), and priced lane-grid kernels
   are cut below the workgroup (drone grid at 18 threads 42.5 → 18.6 ms).
   Left: the first launch of each kernel is never cut; kernels without write
   maps still pay a whole-buffer pass per chunk; reductions and scans stay
   one chunk; single-thread kernel code is the CPU gap now.
10. **Front-end cost.** Largely fixed 2026-11-05 (merge `6077222518`).
    Generic instantiation rebuilt a type index over the whole arena on every
    call, which was 69% of lowering on rocket-nozzle-flow and 37% on
    a2-flood. One index per pass took nozzle's `--segment-steps 1` from
    about 3.0 s to 0.8 s on Metal and CPU, with MIR byte-identical. The
    remaining ~0.65 s: provider re-analysis (`provider_unit_for_target_with_form`,
    ~22%; also 64% of `faber check`, with `LocalePack::clone` ~20% of check),
    `ValidatedMir::new` (~15%), and the same per-call index build left in
    `instantiate_existing_generic_type` callers (`lower.rs`, `discerne.rs`,
    `monomorphize.rs`, `validate/context.rs`; ~5%).
11. **Session dispatch bookkeeping.** `SessionKernelDispatcher::sweep` walks
    every live buffer on each dispatch (43% of the main thread at 933
    launches with ~400 buffers), and the JIT bridge never freed its tensors.
    Per-pass time grows within one process (Gradus decode 9.3 → 16.5
    ms/token over four passes). Being fixed with the first-use lifetime class
    (A3).
12. **Kernel loop forms the compiler formerly refused.** Checked against
    the code 2026-11-08: a range with a positive literal step is admitted
    in kernels since `c454ab94da` (P19), and a run-time step since
    2026-11-09 (its check traps through the fault record). Transposed lane
    stores `o[[p, i]]` are admitted under the bijective lane-store rule
    above.
13. **Kernel loop bounds** (A13, P2 correction). Landed 2026-11-08: a
    range proven ascending walks one direction and Metal counts and unrolls
    it with a run-time bound; an instance at a literal shape reads its size
    generics as literals. Still open: a counted path for a step other
    than 1.
    Recorded with evidence in `inference/README.md`.
14. **One launch for several GEMVs over a shared input** (P20). Done for
    independent direct F32 products on Metal; measurements, admission limits
    and correctness receipts are in `inference/README.md`.
15. **Host readback of large tensors on clif-jit** (A5, found 2026-11-12).
    `tensor_flatten` in `crates/faber/src/package/clif_device.rs` goes
    through per-element runtime values; the bulk byte encode is not
    admitted on clif-jit or for vector elements. A memcpy-shaped path into
    the list's storage would serve both.
16. **Reductions that index a second tensor** (found and partly fixed
    2026-11-12). P16's forms, a plain `reduce` whose body reads
    `key[[i, j]]` and `⇇ reduce via sum … per [key[[i, j]]]`:
    - *Metal, rank 2 with run-time extents* — fixed. Kernel signatures bound
      run-time extents only for tensors the kernel body named, not for those a
      reduction's term or key helper captures, so the helper could not
      linearize `[[i, j]]` ("lane kernel extent has no resource").
      `radix-mir` `abi/signature.rs` now binds them, as it already did for
      scan captures.
    - *Any route, kernel in an imported module* — fixed. The module merge
      (`radix-program` `mir/lower.rs`, `rewrite_statement_type_id`) moved a
      runtime call's conversion and type-check types into the entry table but
      not a reduction's term, grouped result and key types, or a scan's. The
      merged kernel failed validation ("filum group key helper result is not
      integer").
    - *Legacy interpreter* — refuses a reduction body that reads a second
      tensor ("aggregate element type mismatch"). Not a blocker: the
      interpreter is not run (operator, 2026-11-12).
    - *Grouped reductions on Metal scale with the bucket count* — open. Stage 1
      gives every bucket its own workgroups, and each re-reads the whole
      source for elements with its key: 256 buckets over 1.39M cells cost
      2.8 ms, against about 0.04 ms for one plain sum. Use a grouped
      reduction for few buckets; for a byte key, per-bucket plain sums are
      faster today. a2-flood's volumes are per-basin plain sums.
17. **Float `.maximum` / `.minimum` on Metal** (measured 2026-11-12, open).
    Faber's float extremum propagates NaN and orders -0 below +0
    (`archive/c4-scalar-extrema`); the Metal lane emitter
    (the retired Metal lane emitter) spelled it as two `isnan` tests, a
    sign-bit test and a compare. On the A2 stencil rungs, with 10 per axis,
    that is 8-18% of a stage kernel: paired against the WebGPU twin, stage 1
    runs 1.24 times the twin today, 1.15 when the sign of zero is ignored and
    1.07 with plain `fmax` (`simulations/a2-flood/ladder/README.md`).
    A cheaper exact spelling gains nothing. Relaxing it is a semantic
    decision (kernel-math-tiers ruling 2026-10-28: no NaN or infinity
    assumption at any tier). Also found there, and since closed: vectors and
    matrices lift the cataloged unary math methods, `.abs()` included
    (`corpus/behavior/register-lane/runner-lifts-unary-math-over-vector-lanes`,
    `corpus/behavior/register-lane/runner-lifts-unary-math-over-matrix-cells`),
    and an untyped literal in a lifted comparison adopts the aggregate's
    element type
    (`corpus/behavior/register-lane/runner-lifts-comparisons-logic-and-select-over-registers-lane-by-lane`).
    Whole-tensor `⇇` statements over `shift(...)` views still do not compile
    for the device.

### Prefill attention (P23)

Batched products take the simdgroup body on Metal, and a rank 3-4 softmax
with run-time sizes runs over its last axis (both done 2026-11-10). Open: a
fused attention kernel recognized from the composed statements (`Q·Kᵀ`, scale
and mask, `.softmax()`, `·V` in one kernel), with no `T × T` scores in memory.
Both are compiler work over the existing statements, no new syntax. The
natural form and the refusals met on the way are in
`training/attention-forward-expr`.

---

### Evidence ledger entries 15–37 (historical records retained)

These focused receipts describe the cited changes and measurements at the
recorded source states; they are not whole-suite or current cross-target
performance claims.

15. **Borrow recursive optional class reads on the Rust route.** Before
    `7e2bf83e9f`, the `bench/recursion-tree` walk received
    `Option<Node>` by value and read `left` and `right` through
    `p_node.clone().left.as_deref().cloned().clone()`, deep-cloning subtrees at
    every recursive step. The source has no `copy` or `own` marker, so this was
    an emitter admission gap, not a Faber deep-copy requirement. In the
    exploratory five-repetition AC baseline on 2026-11-08 (`2c99203082`, other
    work active on the host), Rust took 2,321.1 ms against C 30.7 ms, Go 71.8 ms
    and LLVM 100.0 ms for the same checksum. The fix lends nullable structs as
    `Option<&T>` and forwards boxed children with `as_deref()`; explicit copy,
    ownership transfer and mutation retain their owned forms. Non-null
    assertions remain conservatively owned.
16. **Use proven direct list access in LLVM instead of the generic array ABI
    on every element.** In `bench/workload-heat2d`, each source read or
    write emitted a call to `__faber_rt_v1_array_get` or
    `__faber_rt_v1_array_set`, with an output temporary and global status
    handling; the Rust route borrows plain slices. The same exploratory baseline
    measured LLVM 225.7 ms against Rust 4.2 ms and C 9.2 ms. Commit `a9617f100e`
    adds direct typed access only for checker-supplied `ProvenIndex` on flat
    `f64` lists, with checked traps for every other access. Heat2d itself still
    uses the generic path because its indexes lack a live-length proof; the
    remaining work is upstream proof support or a sound hoisted range check.
17. **Replace indirect C comparators with typed primitive sorting only after
    isolating the sort.** The `list-sort` case combines generation, appends and
    sorting, so the cross-target gap alone did not name the cause. A focused
    probe measured append/generation at 20.2 ms, the original complete C path at
    361.1 ms, and a typed i64 replacement at 198.9 ms. Sorting by subtraction
    was about 94% of the original total. Commit `66e0c081d0` therefore uses
    direct i64 comparisons for `.sort()` and `.sorted()`, while every other
    list family retains generic `qsort`. Do not infer from this receipt that
    every primitive sort needs a bespoke algorithm.
18. **C arena retention can dominate an already-bulk copy; reuse needs a
    lifetime proof.** `list-copy-share` already uses `memcpy`, and combining its
    header/item allocations was neutral (41.6 -> 41.1 ms in a focused probe).
    Reusing the buffer was 4.4 ms and separate malloc/free was 6.2 ms, while the
    full C case retained about 529 MB against Rust's 2.2 MB. The difference is
    allocation lifetime, not copy mechanics. No code changed: a copied list can
    escape or share aliases, so the emitter must prove the previous copy dead
    before reusing its storage. Do not turn explicit `copy` into aliasing or add
    benchmark-specific reclamation.
19. **Propagate index bounds through immutable bindings before adding emitter
    special cases.** Commit `87be6469a8` lets the semantic upper-bound proof
    follow immutable index bindings, composing strict inequalities and failing
    closed on cycles. This is a proof-precision improvement, not a measured
    speedup: heat2d MIR stayed byte-identical because its `sweep` function has
    no interprocedural list-length precondition. The next useful fact belongs
    at that semantic boundary, not in an unchecked backend access.
20. **Lower only arithmetic identities whose preconditions are explicit.**
    Commit `e0814628ab` lowers narrow signed division by a power of two to an
    arithmetic shift and remainder by a power of two to a mask in CLIF.
    Dynamic, zero, negative, non-power-of-two and wide divisors retain checked
    paths. The Collatz AOT/JIT oracle stayed `8419699`; no timing claim is made
    until the integrated benchmark is measured.
21. **Remove allocation and shared coordination from small CPU launches before
    changing the scheduling policy.** `lanes-small` spent about 204.6 ms in pool
    wall time while accounted work totaled about 10 ms in the exploratory
    baseline. Commit `e525652a89` removes a per-chunk native-signature `Vec`
    allocation. Commit `fb4ee91e4c` then gives empty and single-chunk launches a
    direct path without the shared work owner, atomic cursor or indexed result
    tuple; a repeated eight-worker probe improved its median by about 11.7%.
    Worker hand-off, panic containment and the general multi-chunk path remain.
    These focused results do not yet claim an end-to-end `lanes-small` speedup.
    A native-lane test still disagreed on transcendental output digits, so that
    unrelated red is not hidden by these arithmetic-neutral changes.
22. **Integer maps need integer mixing, not a byte-oriented generic hash.**
    Typed Rust maps emitted standard `HashMap`; a focused map-histogram probe
    measured 51–52 ms with `RandomState` against 16–17 ms with integer mixing.
    Commit `bd3c435437` adds randomly seeded integer hashing for concrete
    native integer keys only, preserving standard hashing for other key types
    and avoiding a predictable fixed hash seed. Confirm the whole-case result
    on the integrated tree before quoting a benchmark speedup.
23. **Do not clone immutable text merely to inspect or iterate it.** LLVM text
    iteration cloned each complete input and allocated a retained text handle
    and UTF-8 buffer for every character on every pass. Commit `f46066815c`
    borrows validated UTF-8 views and caches immutable one-character handles
    per runtime context while keeping snapshots distinct and ordered. A focused
    `text-char-scan` run took about 0.57 s against the 1,181.9 ms baseline;
    Unicode boundary, malformed-input and golden-output tests pass. Snapshot
    materialization, checked list reads and comparison calls remain.
24. **A native remainder fast path must retry exact arithmetic for exceptional
    divisors, not trap early.** Commit `eec4486c1c` uses native C `int64_t`
    remainder for pure narrow trees, with exact fallback for zero and
    `INT64_MIN % -1`; this preserves trap precedence and floor-remainder signs.
    Thirty focused Life runs improved from 19.544 to 12.323 ms median with
    identical output. Heat2d generated C stayed byte-identical because its
    dynamic range counters remain wide.
25. **A typed cell accessor is only a partial list-access optimization.** CLIF
    commit `a5703d1750` replaces generic value-cell get/set with a validated
    `f64` payload address plus native load/store for checker-proven flat-list
    indexes. It still makes a runtime call for the address and bounds/tag check,
    and heat2d has no qualifying indexes, so no benchmark speedup is claimed.
    The larger opportunity is a typed layout and access path the backend can
    inline, not merely a narrower extern signature.
26. **Feed pure list reads into an existing narrow arithmetic proof rather than
    creating a second fast path.** C commit `1417082c28` marks pure `list<int>`
    reads as narrow leaves, allowing surrounding arithmetic to use checked
    `int64_t` operations with exact fallback. Effectful reads and other numeric
    policies stay exact. A focused interleaved Life probe improved from 30.4 to
    26.2 ms with identical output; heat2d emission was unchanged.
27. **Safe integers do not require BigInt arithmetic on every TypeScript
    operation.** Commit `9d67e8b97a` computes `+`, `-` and `*` with native
    numbers only when both inputs and the result are safe integers, otherwise
    retaining the exact BigInt path. A 3,004,800-case differential check matched
    results and traps. Focused three-sample observations improved Collatz from
    1019.1 to 733.9 ms and list-sieve from 548.8 to 321.5 ms; these are noisy
    shared-host receipts, not final cross-target claims. Six unrelated runtime
    tests remain red, four reproduced before the change.
28. **Batch CPU worker results without replacing dynamic scheduling.** Commit
    `d55382b3ee` keeps the atomic chunk cursor but sends one indexed outcome
    batch per worker rather than one channel message per chunk. Eight
    interleaved 128-chunk probe pairs improved from 4.877 to 1.186 ms median,
    with all eight pairs favoring batching. Result ordering, panic cleanup,
    concurrent callers and pool reuse have focused controls; end-to-end lane
    benchmarks remain the required next measurement.
29. **Select range direction once, not in every iterator step.** Rust commits
    `0a73554859` and `aec7d7853c` emit native `start..end` for ascending unit
    ranges. Dynamic exclusive ranges lazily choose that iterator or the existing
    checked descending walker with `Option`/`chain`, so endpoints and bodies are
    not duplicated or re-evaluated. Descending, stepped and inclusive forms
    retain the general walker. Boundary, direction, endpoint-order and optional
    list-get oracles pass; integrated timing is still pending.
30. **Native range counters still need checked terminal advancement.** C commit
    `3dcda10f33` uses `int64_t` counters when all bounds and steps have narrow
    read forms. Checked addition/subtraction holds the current value and marks
    completion on terminal overflow, matching the exact walker. Focused medians
    improved from 49.474 to 46.801 ms for sieve and 34.327 to 31.658 ms for
    Life. Computed heat2d bounds remain on the exact path pending safe facts.
31. **Checked native arithmetic is a speculative success path, not a new overflow
    policy.** Rust commit `47c8d5f197` stages stored operands once, uses native
    `checked_add`/`checked_mul`, and re-enters the original exact helper and
    consumer store only on native overflow. Thus a valid ether result does not
    trap per operation, and diagnostic sites stay unchanged. Computed operands,
    subtraction, wide arithmetic and explicit policies remain exact in this
    increment. Generated-program overflow and oracle tests pass.
32. **Confirm the element type and projection before assigning a list-access
    optimization.** CLIF commit `9095648f19` adds direct `i64` payload access
    for proven flat lists, and `workload-dot` now mixes typed and generic paths.
    By contrast, list-sieve is `list<bool>` with ordinary `Index` projections,
    so the handoff's proposed integer/proven fast path cannot affect it. This
    routing census is necessary evidence; no sieve speedup is claimed.
33. **Native overflow checks need their own adversarial arithmetic tests.** Go
    commit `388e8dfbe5` retries a complete pure signed `+`/`*` tree through the
    exact carrier after native overflow. Its multiplication guard compares the
    recovered right operand and explicitly catches `MIN * -1` in either order;
    a simpler quotient-only check misses Go's special division overflow case.
    Both end-to-end boundary controls retain the return-store diagnostic and
    exit 70. Timings from the interrupted intermediate candidate are not carried
    forward after this guard correction.
34. **Exact floor division can avoid floating-point quotient rounding.** The
    TypeScript fast path in `516a855c1d` computes an exact truncating remainder
    first, then `(a - r) / b`, and applies the floor-sign adjustment. It accepts
    only safe-integer inputs and results and retains BigInt for every fallback.
    Zero-divisor precedence, fractional traps and signed zero are explicit test
    controls; the three affected bench oracles pass.
35. **Checked typed cells can serve ordinary indexes without claiming a proof.**
    CLIF commit `2a5aa8a1fb` adds bool cells and lets ordinary `Index` use the
    existing checked `f64`/`i64` cell helpers. The runtime still checks bounds
    and tags on every access; only the generic value-cell get/set call changes.
    Unsupported widths, bounded arrays and vectors retain `list_get`/`list_set`.
    List-sieve now exercises the bool path and matches its oracle.
36. **Separate current-base resolution from checked element lookup in LLVM.**
    Commit `6e5f56672a` uses native cells for signed integers and bools: ordinary
    indexes call the checked element-pointer helper, while checker-proven indexes
    resolve the current base and emit a typed GEP/load/store. Every access
    reacquires storage across possible growth; unsigned and unknown ABIs retain
    generic calls. Growth, traps and ABI controls pass, as do the sieve,
    list-copy-share and BFS oracles.
37. **Measure a native-arithmetic change against saved old/new executables.** The
    Swift `Int` fast path in `84fe02665a` widens to `Int128` only after native
    overflow and returns native `Int` directly at a successful store. Earlier
    corpus timings were dominated by shared-load drift. A later 31-pair
    interleaved comparison of saved executables measured sieve 22.635 -> 22.024
    ms and Collatz 15.809 -> 13.317 ms, with the candidate winning 27/31 and
    31/31 pairs and exact outputs. This is focused evidence, not a full matrix.


### Schelling sequential dynamics: preserve the workaround and current bottleneck

The device ABI still admits only one mutable tensor per sequential kernel and
no scatter write, conditional launch, or sufficiently cheap host-visible
per-visit branch. The Schelling kernels therefore express point updates as
whole-board lane passes, and each visit pays the fixed sequence of board
passes even when no agent moves (`simulations/schelling-nd/GAPS.md`,
sections 7 and 13). The remaining scaling limit is skipping those no-op
visits: the big-board receipt estimates roughly A × 17 × C lane-cell work per
round at 5D side 20, about 40 minutes on the measured architecture.

The old C × OFF neighbour-table estimate is no longer current: the 2026-11-08
engineering pass replaced that table with coordinate adjacency, reducing its
storage from O(C × OFF) to O(24 bytes/cell), at a measured 1.4–1.6× Metal cost
for the cited shapes. See
`simulations/schelling-nd/receipts/big-boards-2026-11-08/README.md`.
The unremoved per-visit sweep/launch cost, not the table, is the present gap.

Keep the reusable correctness workaround explicit: host-uploaded order tables
plus `reduce via argmin` give route- and thread-count-identical picks under the
first-index tie rule; guarded integer-valued f32 ranks below 2^24 preserve
exactness. There is no device-side randomness because of the route-specific
integer defects recorded in `GAPS.md` 1–3. The 24/24 reference/CPU/Metal oracle
checks and route comparisons are in the same big-board receipt. These are
simulation-specific constraints and a workaround, not a general source-shape
recommendation.

---

## 6. Evidence gaps (honest ledger)

- **P5's view-vs-materialized A/B** exists for the rust route only
  (chemical-diffusion, 2026-11-05). The Metal number is n=2 whole-process
  wall with the host on the interpreter; a device-side kernel-time A/B is
  still missing.
- **a2-flood tier effect** ("about twice the solve time") is a header note
  plus the drone cross-check, not a dedicated A/B ledger row.
- **heat2d parallel numbers** come from the interpreted device-MIR CPU
  engine of that pass; they establish engine cost and worker scaling, not a
  native-CPU-kernel claim (the report says so itself).
- **Fusion route-table walls** are end-to-end process walls (256-1,024
  particles) at release 1.17.0 — small inputs, fixed overheads visible; the
  SPARC rows are the throughput evidence.
- **bio-md absolute times** carry a shared-studio load caveat (±15%,
  README); every ratio cited is far outside it.
- The **in-flight command windows** change has multiple commit hashes
  (first landing on a need branch measured 2026-10-30; durable series
  `0407f4ab1a`/`b0c2833844`, plus "Device sessions: the host synchronizes
  only at observation points" `362b4fdc6a`/`97477feaff`); the ledger row is
  the authoritative measurement.
- **No per-policy store timing exists.** The native-optimization-2 rows
  measure whole phases (dead-cost removal, then proofs, then peepholes —
  each phase bundles several slices), and no receipt isolates a wrapping
  store against its trapping twin, or a saturating clamp against a checked
  store, on the same expression. P13's claims rest on the mechanisms plus
  the phase rows plus the scipy-fft census — a policy-only A/B is missing.
- **Ranged-cell performance is unmeasured** (P14). The elision path is
  shared with the width-level proofs and verified in code, but no receipt
  times `trapping<W, lo ‥ hi>` against `trapping<W>`. Ranged integer types are
  admitted in kernels (`#2460`); only ranged *float* types remain refused
  (`ISSUE_RANGED_FLOAT_NOT_BUILT`).
- **Cluster route has no admitted canonical workload.** The dot kernel's
  grouped i64 reduction is refused by the private-partition planner
  (`cluster-diagnosis.md`), so the placement table in the Scalability
  section is the only cluster-adjacent measurement; its three-process row
  does not separate network, coordinator and scheduling costs (the report
  says so itself), and GPU delivery is explicitly incomplete.

---

## 7. KIR-lowered recipes on Metal: what the paired timing taught (2026-11-20)

Evidence: `docs/kir/timing-2026-11-20.md` (workspace docs, not in this repo).
Old binary `d5248bd789` (every recipe on its old Metal body) against new
`bfae9ac29e` (every KIR recipe lane merged), release builds, M5 Max on AC,
interleaved runs, three passes; ratios are new over old on the per-unit cost
(the slope of `corpus-ramp`-style runs), so below 1 is KIR faster.

**Slow shapes this showed (all open work, not rulings):**

- **A launch-bound unit is priced by the host path, not the kernel.** One
  15-head `softmax-decode` unit is one tiny launch: 2.0 to 2.3 us per unit on
  the old body, 4.5 to 4.9 us on the KIR body (ratio about 2.1 at context 32 to
  513, forms 1 to 3; 1.2 at context 2048, where the kernel is longer and the
  host cost is a smaller share). The same share explains `prefill-layer` at
  T = 64 (2.3 to 3.2 times slower) against T = 512 (1.1 to 1.7 times), and
  `decode-layer` (1.2 to 1.3) against `decode-token` (1.1 to 1.2). Under
  `--stats` the KIR body shows `launch_plan_ns` at 175 ms against 4.5 ms for
  100000 launches (1.75 us versus 0.04 us per launch). When a recipe moves to a
  new lowering, count launches and host plan time per launch first; the lever
  for decode-sized work is fewer launches, not a faster kernel.
- **`--stats` is not a neutral meter for launch-bound rows.** It turns on
  per-launch GPU timing and changes the pipeline: the same 100000-unit
  `softmax-decode` run was 0.70 to 0.73 s on KIR and 0.85 to 0.87 s on the old
  body with `--stats`, and 0.96 s versus 0.475 s (200000 units) without. Take
  speed ratios from unmetered whole-process wall; take launch counts and phase
  splits from `--stats`.
- **Shapes one off a lane multiple cost extra on the KIR body.** Context 1023
  costs 7.9 us (form 2) against 4.6 us at 1024, 1.7 times; the old body is the
  reverse at 1024 (5.3 to 7.1 us against 2.8 to 3.7 at 1023), so KIR is faster
  at exactly 1024 and 2 to 3 times slower at 1023. Time a recipe at `2^k - 1`,
  `2^k` and `2^k + 1`, not only at the round number.
- **A scan's carry stage can be the whole cost.** The 16M-element sum scan:
  KIR block scan plus apply is 0.89 ms against 3.99 ms old, but the carries
  launch is 21.0 ms against 0.21 ms, so device time is 5 times worse (21.9 ms
  against 4.2 ms) while the process wall is unchanged (0.87 s against 0.85 s)
  because the host loop that fills the input takes about 0.8 s. A scan whose
  carries launch is a serial pass over the block sums stops scaling once the
  block count outgrows one workgroup; the fix is to scan the block sums
  hierarchically, not to speed the block kernel.

**Fixed since (2026-11-20, laptop on battery, ratios provisional):**

- **Never clone a record to read one field of it.** The KIR launch cloned
  every class record (stages, bindings, scratch, `Size` trees) on each launch
  only to pass them to `select`, which reads the selection predicates. A
  profile of 600000 launches put 64 percent of the dispatch time in that
  clone and its drop. `select` now walks borrowed records; one-softmax
  decode went from 2.0 to about 1.06 times the old body.
- **A lookup that allocates its key is a per-launch cost.** `NamedExtents`
  built an owned `String` for every `get`, and the launch counter built three
  `String`s per launch; both now borrow.
- **Measure the class threshold at the shape that decides it.** Row programs
  switched from one subgroup per row to one workgroup per row at 1024
  columns; the paired sweep showed the workgroup form winning from about 384
  (width 512: 1.30 times the old body narrow, 1.02 standard; width 1023: 2.2
  against 1.09), so the threshold is 256. The old "1023 is 2 to 3 times
  slower than 1024" was this, not the host path.
- **`--stats` per-entry GPU time of an unchanged kernel can move when its
  neighbours change** (launches overlap, so a launch's interval includes its
  neighbours' work); compare the wall, not the per-entry sum, across builds.

**Fast shapes this showed:**

- **A defined cross-lane fold is nearly free on Metal.** `FoldOrder::defined`
  (a fixed 64-partial order) against the hardware `simd_sum` order, on a
  shared binary with one constant changed, three passes of 5, 15 and 15 rounds:
  `gemv-layer` Target was 10 to 12 percent slower in every pass, `gemv-token`
  0.91, 0.90 and 1.00 (equal), `gemv-output-head` 1.12, 0.97 and 1.02 (equal).
  Choose the defined order by default: it costs nothing measurable and it is the
  order a deterministic program needs.
- **KIR recipes can match the old bodies when the kernel is the cost.** The
  three GEMV rungs are within 5 percent of the old bodies (1.05, 1.05, 0.96),
  and `c4-grid-reduce` is the same within noise at three sizes. Setup (compile
  and pipeline build) is the same on both: 0.05 to 0.25 s for the inference
  rows, no regression from the new lowering.

**Measurement lessons (apply to every Metal A/B on a shared machine):**

- Interleave the binaries inside each round and reverse the order on odd
  rounds; run several passes, because one pass can be wrong by a factor of
  five. Pass 2 of this session had five softmax points at 2 to 4 times the
  values of passes 1 and 3 because another session was using the GPU.
- Gate on the GPU, not only on process names. `pgrep` for a Metal `faber` run
  missed work from other sessions; the macOS `Device Utilization %` counter
  (`ioreg -r -d 1 -w0 -c AGXAccelerator`) at or under 3 over five samples
  removed those outliers. CPU load average was 2 to 148 over the session and
  did not move the ratios.
- Measure the unit cost as a slope between two sizes, not as one wall. A
  `prefill-layer` n = 1 wall is setup-dominated (0.66 to 15 s) and read 1.0 to
  1.1 times old, while the per-unit slope showed 1.1 to 3.2 times.

## 8. Product tile: the aligned staging class (2026-11-21)

Evidence: the Fable KIR review of 2026-11-21 (`~/tmp/kir-review-fable-2026-11-21.md`
on the hub), priority 4. The KIR tile staged one scalar per lane under a
branch (a guard plus two stores per element); the pre-KIR body at
`d5248bd789` staged whole tiles with `float4` loads and ran 1.3 to 2.9 times
faster at 64^3 to 1024^3 (paired, provisional, on battery).

The fix is a new tile class in `crates/radix-kir-lower/src/product.rs`, ahead
of the guarded scalar tile in every class list: when every tile lies wholly
inside its matrix — extents literal tile multiples, or the class predicate's
round-down comparisons at launch — each staging step moves four contiguous
`f32` elements with one W4 load at a 16-byte-aligned address and writes the
group into the stage rows with one W4 store; no step is guarded. Admission
also needs both read operands `f32` (the targets refuse wide loads of any
other element) and a workgroup that divides both staged tiles' four-element
groups, so AMD's 128-lane fragment tiles keep the scalar class. The printers
lower a wide store where the IR's element-alignment contract lets them: Metal
as one packed `packed_float4` write and LLVM as one `<4 x float>` store at
`align 4` (both f32 and i32), PTX and WGSL as one element store per lane
(`st.v4` needs the 16-byte alignment a `Store` does not state; WGSL has no
pointer reinterpretation), and every printer refuses a wide store under a
narrowing policy by name. A staged group lands `B_PITCH` apart in the `OutIn`
right layout (a transpose), so those stores stay scalar lane by lane.

The direct-from-buffer interior epilogue of the fragment tile is kept
unchanged: an aligned-extents launch takes it on every tile.

**Paired against `d5248bd789`: the aligned class is faster at every size
(2026-11-23).** One session, M5 Max on AC (power state at start and end),
release builds of `main` and `d5248bd789`, the `bench-gpu/` `04-gemm`
package (`faber perf` + `case.toml [perf]`, `#968`) self-timed (`faber run --device metal`, 5 windows of 20000, 2000 and 200 reps
at 64^3, 512^3 and 1024^3, 3 warmups, three interleaved passes, order
reversed on the middle pass, medians of 15 windows per side). The session
shared the machine with other builds (load average 5.5 to 17); the interleave
cancels shared CPU load (the 2026-11-20 lesson above) and the window spread
is under 2.2 percent at every size. The package ran from one copy adapted to
the current grammar (`let size` witnesses; the `bench-gpu/` copies
predating the `const size` retirement were updated separately),
and the sentinel outputs matched exactly between the two builds at all three
sizes. Ratios are this build over `d5248bd789`; below 1 is the aligned class
faster.

| size | `d5248bd789` | this build | ratio |
| ---- | ------------ | ---------- | ----- |
| 64^3 | 76.6 ms | 59.8 ms | 0.78 |
| 512^3 | 76.1 ms | 57.1 ms | 0.75 |
| 1024^3 | 48.1 ms | 41.3 ms | 0.86 |

Every size is inside the 1.1 target, so the review's 1.3-to-2.9-times gap is
closed and reversed. Correctness on the device is in: the aligned fragment
tile runs within the f64 oracle bound on M5 Max
(`products_on_metal_are_within_the_f64_oracle_bound`).

#### Interior-epilogue A/B: kept (2026-11-23, provisional)

One session, Mac Studio M5 Max on AC (power state at start and end), the
`bench-gpu/` `04-gemm` package (`faber perf` + `case.toml [perf]`) self-timed (`faber run`, 5 windows of 20000, 2000
and 200 reps at 64^3, 512^3 and 1024^3, 3 warmups, medians of 10 windows per
side over two interleaved passes, pass order reversed between them): this
build against one with the staged epilogue forced on every tile (`if_else`
condition made `false`). Ratios are staged over direct.

| size | direct (this build) | staged forced | ratio |
| ---- | ------------------- | ------------- | ----- |
| 64^3 | 116.1 ms | 115.1 ms | 0.99 |
| 512^3 | 57.3 ms | 58.7 ms | 1.02 |
| 1024^3 | 41.5 ms | 42.0 ms | 1.01 |

The direct-from-buffer interior path is kept: forcing the stage-out costs
about 2.5 percent at 512^3 and 1.3 percent at 1024^3 (the epilogue runs once
per tile, so the slice loop dwarfs it) and nothing at 64^3, which is
launch-bound. Provisional in the review's sense: another session held the
GPU at 93 to 95 percent utilization through the session; the A/B interleave
cancels shared load and the window spreads are under 0.3 percent, but the
absolute times are not clean-machine numbers.
