# Inference throughput rungs

Small, self-contained Faber programs, each one step of model inference, timed
on a device. The question each case answers is whether that step runs near
the device's floor. Inference math is well known, so a rung that runs an order
of magnitude off its floor is a defect to explain, not a fact to accept.

Pure compiler/runtime floors live under [`clean-room/`](clean-room/README.md)
and import nothing beyond Norma. ML codecs and model layers outside
`clean-room/` import device-neutral kernels from
[`faberlang/gradus`](https://github.com/faberlang/gradus) (`gradus:*`, `main`
at or after `73f7800e` for `iq4_nl`, ternary `tq1_0`/`tq2_0`, NVFP4
`dual_scaled_fp4`, MXFP4/MXFP8 `block_fp4`/`block_fp8`, and `decode_split`
exports); pass
`--library-home <parent-dir-of-gradus>` (for example `--library-home ..` when
`gradus/` is checked out alongside `proof/`). `scripta/corpus-ramp`,
`scripta/check-smoke`, and `scripta/audit-codegen` auto-detect `../gradus/src`
and automatically omit `--library-home` for `clean-room/` cases.

| Case | Step | Unit | Floor |
| --- | --- | --- | --- |
| [launch-chain](clean-room/launch-chain/main.fab) | an empty one-lane kernel, each launch depending on the last | one launch | launch latency |
| [launch-cost](clean-room/launch-cost/main.fab) | a chain of dependent small launches whose kernel differs from an empty one in one way per form (lanes, buffers, scalars, loop bound kind, math, domain, kernel and buffer rotation, run-time size); the second operand picks the form | one launch | launch latency |
| [gemv-output-head](clean-room/gemv-output-head/main.fab) | the decode output head: [49152, 960] f32 weights times a [960] vector, `⇇ ·` | one GEMV, 188.7 MB read | memory bandwidth |
| [gemv-layer](clean-room/gemv-layer/main.fab) | one layer's seven projections (q, k, v, o, gate, up, down), `⇇ ·` | one layer, 39.3 MB read, 7 launches | memory bandwidth (may be cache-resident) |
| [gemv-layer-lane](clean-room/gemv-layer-lane/main.fab) | the same, as a lane per output row with a serial dot (Gradus's former `gemv_lane`) | one layer, 7 launches | memory bandwidth |
| [gemv-layer-split](clean-room/gemv-layer-split/main.fab) | the same, as Gradus's split-K `gemv_part` (64 lanes per row) plus a partial sum | one layer, 14 launches | memory bandwidth |
| [gemv-token](clean-room/gemv-token/main.fab) | every GEMV of a token: 32 layers on distinct weights plus the head, `⇇ ·` | one token, 1.45 GB read, 225 launches | memory bandwidth |
| [gemv-token-split](clean-room/gemv-token-split/main.fab) | the same in Gradus's split-K form | one token, 1.45 GB read, 450 launches | memory bandwidth |
| [decode-layer](decode-layer/main.fab) | one complete decoder layer at a given context: RMSNorm, glyph q/k/v, RoPE, cache write, attention (masked scores, `.softmax()`, split-K context), glyph o + residual, RMSNorm, glyph gate/up, SwiGLU, glyph down + residual | one layer, 19 launches | memory bandwidth plus launch cost |
| [decode-token](decode-token/main.fab) | one complete token: 32 layers on distinct weights, final norm, glyph head GEMV, on-device argmax | one token, 1.45 GB of weights, 611 launches | memory bandwidth plus launch cost |
| [qkv-glyph](clean-room/qkv-glyph/main.fab) | one layer's q, k and v from one input as three `⇇ ·` statements in one kernel, the plain spelling | one step, 6.1 MB read | memory bandwidth (one shared-input GEMV launch on Metal) |
| [qkv-split](clean-room/qkv-split/main.fab) | the same step in Gradus's hand-fused split-K form (`qkv_part` without the norm) | one step, 2 launches | memory bandwidth |
| [qkv-stacked](clean-room/qkv-stacked/main.fab) | the same step as one `⇇ ·` GEMV over the three matrices stacked: the one-launch cost a fused qkv-glyph should reach | one step, 1 launch | memory bandwidth |
| [attention-decode](attention-decode/main.fab) | one layer's decode attention at a given context, importing `gradus:decode_step` (`attn_scores`, `row_softmax`, `attn_context`) | one step, 3 launches | KV-cache bandwidth |
| [attention-decode-split](attention-decode-split/main.fab) | the same attention spread across lanes, importing `gradus:decode_step` and `gradus:decode_split` (`attn_scores`, `softmax_part`, `softmax_fin`, `softmax_probabilities`, `context_part`, `context_fin`) | one step, 6 launches | KV-cache bandwidth |
| [softmax-decode](clean-room/softmax-decode/main.fab) | attention's softmax over 15 heads alone, in four forms picked by the third operand: decode-layer's former split kernels, `.softmax()` at a literal shape, `.softmax()` at the run-time context returning a fresh output, and the same copied into a reused buffer (`out ⇇ x.softmax()`) | one softmax, 1-3 launches | launch latency, then row width |
| [prefill-layer](prefill-layer/main.fab) | one decoder layer over a T-token prompt in one pass: row `rms_norm`, `⇇ ·` matrix products, RoPE and K/V cache rows for every position, causally masked scores, row softmax, context; the third operand picks the product form (0: weights stored [out, in] multiplied through a transposed view, the decode/Gradus layout; 1: weights stored [in, out], a plain product) | one prompt of T tokens through one layer, 18 launches | compute (matrix products), then attention |
| [exl3-trellis](exl3-trellis/main.fab) | EXL3 trellis-coded quantization (`3INST`/`MCG`/`MUL1` procedural codebooks, 16×16 tail-biting tiles, block-128 Kronecker FWHT, and on-the-fly 4-bpw `MUL1` `4096×4096` GEMV); the second operand picks the form (`0`: specialized Split-K + FWHT-128; `1`: specialized Split-K GEMV only; `2`: output-tile-sharded 1D-lane slab GEMV; `3`: generic runtime-`K` checked Split-K + FWHT-128) | one `4096×4096` 4-bpw projection, 8.42 MB read, 1–6 launches | compressed-weight bandwidth + bit-unpack ALU |
| [exl3-trellis-slab](exl3-trellis-slab/README.md) | multi-GPU owned-slab EXL3 `K=4` `MUL1` `16,384`-wide trellis linear projection (`32`-row warp-coalesced super-tiles, `KParts=16`, block-128 FWHT, zero-readback `23`-seam `f64` oracle), scalable from `33.6 MB` to multi-hundred-GB via `<n> <rows> <layers>` and `--partitions 1\|2\|4\|8` | `layers` passes over `rows × 16,384` 4-bpw banks (`67.21 MB` default `4096 × 2`, `8.59 GB/layer` at `1,048,320` rows) | compressed-weight bandwidth + bit-unpack ALU |
| [nvfp4-linear](nvfp4-linear/main.fab) | NVFP4 dual-scaled 4-bit quantization (FP4 E2M1 nibbles + FP8 E4M3FN group-16 scales + global `f32` scale, `4096×4096` GEMV); the second operand picks the form (`0`: specialized `u32` Split-K `unsafe` + bit-rebiasing FP8; `1`: specialized `u8` ModelOpt Split-K `unsafe`; `2`: output-sharded 1D-lane `u32` slab GEMV; `3`: checked runtime-`group_size` `u8` Split-K baseline) | one `4096×4096` NVFP4 projection, 9.47 MB read, 1–2 launches | compressed-weight bandwidth + FP8/E2M1 unpack ALU |
| [mxfp8-mxfp4-linear](mxfp8-mxfp4-linear/main.fab) | OCP MXFP4 (FP4 E2M1 + UE8M0 group-32) and MXFP8 (FP8 E4M3FN + UE8M0 group-32 and DeepSeek 2D `128×128` block scales) `4096×4096` GEMV; the second operand picks the form (`0`: specialized MXFP4 `u32` G=32 Split-K `unsafe`; `1`: specialized MXFP8 `u32` G=32 Split-K `unsafe` + bit-rebiasing FP8 + bit-shift UE8M0; `2`: DeepSeek 2D `128×128` block-scaled MXFP8 `u32` Split-K `unsafe`; `3`: checked runtime-block `u32` G=32 baseline with 7-multiply UE8M0 tree + branchy FP8) | one `4096×4096` MXFP4/MXFP8 projection, 8.95 MB (MXFP4) / 16.81–17.33 MB (MXFP8) read, 2 launches | compressed-weight bandwidth + UE8M0/FP8/E2M1 unpack ALU |
| [iq4-nl-linear](iq4-nl-linear/main.fab) | GGML IQ4_NL 4-bit non-linear lookup quantization (block-32, 16-entry signed `kvalues_iq4nl` LUT + `f16` block scale, `4096×4096` GEMV); the second operand picks the form (`0`: specialized `u32` Split-K `unsafe`, hoisted `f16` scale, direct single LUT, `.fma()`; `1`: raw 18-byte `u8`-packed GGML block Split-K `unsafe`; `2`: output-sharded 1D-lane `u32` slab GEMV; `3`: Gradus-verbatim `iq4_nl.fab` 1-lane-per-row baseline over `tensor<IQ4_NL>`) | one `4096×4096` IQ4_NL projection, 9.47 MB read, 1–2 launches | compressed-weight bandwidth + LUT unpack ALU |
| [ternary-tq-linear](ternary-tq-linear/main.fab) | GGML ternary quantization (`TQ2_0` 2-bit `{-1,0,+1}` and `TQ1_0` base-3 5-trits/byte, `f16` block-256 scales, `4096×4096` GEMV); the second operand picks the form (`0`: specialized `TQ2_0` `u32`-packed Split-K `unsafe` zero-multiply add/sub; `1`: specialized `TQ1_0` base-3 SWAR `u32` Split-K `unsafe`; `2`: output-sharded 1D-lane `TQ2_0` `u32` slab GEMV `--partitions N` ready; `3`: Gradus-verbatim `tq2_0.fab` 1-lane-per-row checked baseline) | one `4096×4096` ternary projection, 4.36 MB (`TQ2_0`) / 3.57 MB (`TQ1_0`) read, 1–2 launches | compressed-weight bandwidth + bit/base-3 unpack ALU |

The `-lane` and `-split` GEMV cases copy Gradus's GEMV kernel bodies as
written, so the gap between a glyph rung and its twin is the cost of the GEMV
form alone. `attention-decode` imports Gradus's 3-launch `gradus:decode_step`
attention pipeline directly, while `attention-decode-split` imports Gradus's
6-launch split-K pipeline from `gradus:decode_step` and `gradus:decode_split`
(replacing the earlier copied `scores_wide`/`softmax_wide`/`attn_wide` and
clean-room split kernels).

Shapes follow SmolLM2-360M (hidden width 960, 15 query heads and 5 KV heads of
width 64, feed-forward width 2560, 32 layers, vocabulary 49,152), the model
Inferentia runs, so a rung's cost maps straight onto a decoded token.

## Prefill (2026-11-10, M5 Max, Metal, AC, shared GPU: indicative)

`prefill-layer` is exact against its f64 reference at T = 1, 9, 64 and 200 in
both product forms (elements judged against the row's scale, P15). One layer,
`corpus-ramp` unit time:

| T | form 0 (transposed view) | form 1 (plain product) | llama.cpp, whole model / 32 |
|---|---|---|---|
| 64 | 0.81 ms | 0.49 ms | ~0.33 ms (pp64 10.6 ms) |
| 512 | 1156 ms | 1.34-2.56 ms | ~0.55 ms (pp512 17.5 ms) |

Form 0 is correct but its cost is on the host, not the GPU: each `⇇ ·` over a
`.transpose()` view materializes the transposed weight as a separate launch into
a pooled temporary (up to 9.8 MB per product) and releases and clears it again,
about 290 ms of host time per prompt-layer at T = 512 against about 73 ms for
form 1 (`--stats-file`: blocking waits stay at 14-29 ms). A product against a
transposed operand should read it in place. Until then a library that prefills
needs its weights stored [in, out], beside or instead of the [out, in] layout the
decode GEMV glyph reads.

## The ramp contract

Every case takes `n` as its first operand, does `n` units of work, and prints
the same stdout for every `n`. A case may take further operands that stay
fixed for a ramp, such as a context length; the case header's `args` give
their default, and `scripta/corpus-ramp --extra` replaces them. The output:

- `unit <name>`: what one unit is;
- `bytes_per_unit <int>` and `flops_per_unit <int>` where they are known, so
  the harness can report GB/s and GFLOP/s;
- then a checksum of the result, as integers.

The oracle is the case's `+++ text stdout` section. For exact arithmetic
(GEMVs) it is computed by an independent Python program beside the case
(`reference.py`), never from a Faber run, and the inputs are chosen so the
result is exact under any summation order. For inexact arithmetic (exp in
attention) the case checks itself after the timed steps: the host recomputes
the result in f64 from the same closed-form inputs and prints how many
elements fall outside the decode tolerance, abs <= 1e-5 + 1e-4 * abs(ref).

`scripta/corpus-ramp` runs a case at n = 1, 2, 4, ... as one process each,
checks every run's stdout against the oracle, and stops at the first run past
the limit (5 s by default). The cost of one unit is the slope of wall time
over the ramp, so the fixed setup (compile, JIT, weight fill) drops out and is
reported on its own. A faster implementation reaches a larger `n` inside the
same limit; no case is ever resized. The harness also reports the slope of the
last doubling alone and flags the row when the two differ by more than 20%,
which means the line is not straight under sustained load.

## Running

```bash
cargo build --release -p faber
PATH=/opt/homebrew/bin:$PATH scripta/corpus-ramp                         # every case, Metal, 5 s limit
scripta/corpus-ramp --case gemv-output-head --repeat 3 --peak-gbps 546 --json /tmp/ramp.json
scripta/corpus-ramp --case attention-decode --extra 2048                  # attention at context 2048
```

`--peak-gbps` is the device's bandwidth as you know it; the harness does not
measure it. Measure on a quiet host on AC power; the script records the power
state at the start and the end.

The same cases are an ordinary corpus suite for correctness at their small
header `args` (with a sibling `../gradus` checkout providing `gradus:*`):

```bash
target/release/faber corpus inference --library-home .. --target clif-jit
```

## Adding a case

- One directory per case with a `main.fab` and, where the oracle needs
  computing, a `reference.py`.
- One step of inference per case, at the reference model's real shape.
- Generate weights and inputs on the device or from a closed-form pattern; no
  model files.
- Pick input values so the result is exact (small dyadic values), and print
  integers; where the math cannot be exact, check against a host f64
  reference at the decode tolerance and print the count of misses.
- Take `n` first and keep the output independent of `n` and of any fixed
  operand after it.
- The shared-input GEMV form keeps its complete signature on the CPU device,
  so qkv-glyph's clif-jit oracle runs as one whole call. This is correctness
  evidence, not a native-CPU throughput claim: strict CPU execution can still
  decline collection runtime calls. Time the throughput rungs on Metal.

## Compiler findings and changes

Changes the rungs point at, recorded so the evidence is not rediscovered.
Completed changes include their before/after evidence; remaining opportunities
and restrictions are called out separately. The named rungs are the measurements.

### One launch for several GEMVs over a shared input

**Done (2026-11-10, Apple M5 Max, Metal, AC).** The plain qkv-glyph spelling
now launches once, without stacking or copying the weights. Independent direct
F32 GEMVs over the same rank-one input, stored into distinct mutable tensor
parameters, share one typed `SharedInputGemv` plan. Each eight-row tile selects
its matrix/output pair uniformly, then uses the ordinary GEMV's packed-four
loads, SIMD-group sums and one threadgroup barrier. The reduction is not
serialized and no temporary stacked allocation or copy is introduced.

The initial admission is deliberately conservative: literal shapes, direct
parameter operands, and only product/forward pairs. Different inputs, dependent
products, extra computation, views and unsupported layouts retain decomposition.
The normal storage-binding budget still applies. Unspanned Metal and the whole-call CPU
image opt in; CUDA and other portable images retain their existing split form.
Unsupported standalone reference/wire emission refuses by plan name rather
than pretending the plan is elementwise.

The original 2026-11-08 measurement was 14.9 us for three glyph launches,
13.5 us for the hand-fused two-launch split-K, and 5.5 us for stacked weights.
On this machine immediately before the change, the named ramps measured
qkv-glyph **13.0 us** (three launches) and qkv-stacked **4.23 us** (one).

Release Faber, alternating qkv-glyph / qkv-stacked ramps (`--limit 5`,
strict Metal engine, original input sizes), on AC power:

| Paired run | qkv-glyph, us/step | qkv-stacked, us/step |
| --- | ---: | ---: |
| 1 | 4.809 | 4.278 |
| 2 | 4.462 | 4.299 |
| 3 | 4.478 | 4.285 |
| Median | **4.478** | **4.285** |

The plain form is **4.5%** above stacked (within 10%), versus 13.0 us before:
**2.9x faster**, with three product launches reduced to one. The means are
4.583 / 4.287 us (6.9% apart), so the conclusion is not median-only.
The unfused one-product body is shared without changing its generated operations;
qkv-stacked is 4.23 -> 4.285 us, inside the observed spread. All ramp outputs
matched their oracles. An earlier alternating pair on the same final binary
was 6.432 / 4.229 us; its glyph ramp was explicitly flagged **NOT STRAIGHT**
(last doubling 8.4 us), and that pair was excluded before computing the three
straight paired rows above. Shared-host load is visible in that outlier.

Reproduce each alternating pair with:

```bash
scripta/corpus-ramp --case qkv-glyph --case qkv-stacked --limit 5 --json /tmp/qkv.json
```


Correctness: qkv-glyph and qkv-stacked pass their independent checksum oracles
on clif-jit. The Metal qkv-glyph run at `n=2` reports six GPU launches: four
fills and two qkv launches, versus ten before (four fills plus six products).
An additional hardware regression compares two fused products of shapes
`[9, 7]` and `[3, 7]` with separate glyph launches at
`abs <= 1e-5 + 1e-4 * abs(reference)`, covering both partial row tiles and a
`K % 4` tail, with outputs interleaved among inputs in the parameter list.
The launch geometry rejects mismatched shapes; the existing dispatcher rejects
written-buffer overlap before launch. A different shared-vector identity does
not fuse, and the CUDA image still contains two product units.

### Range loops whose bound is not a literal

- **Rung:** launch-cost forms 7, 17 and 18 (the same 32-step loop in a 960-lane
  kernel). Before: 1.3 us per launch with a literal bound, 2.3 us with an `i32`
  parameter bound, 2.8 us with a `size` generic bound (2026-11-08, M5 Max).
- **Done (2026-11-08):** range lowering now walks one direction when the bounds
  prove it ascends: both bounds literal and in order, or a literal start at or
  below the least value the end can hold (a `size` generic, an integer type's
  floor, or a floor an enclosing `if` proves for an immutable binding, such as
  `if count ≥ 1 { for range 0 ‥ count … }`). Such a walk has no step-sign
  test, and an exclusive unit-step one has no overflow guard (the admitted
  counter is below the bound, so the next one fits). The Metal counted-loop
  path takes a proven-ascending loop with any bound the loop does not change,
  so it unrolls too. After: form 7 1.2 us, form 17 1.5 us, form 18 1.5 us;
  decode-layer 139.7 -> 131.6 us per layer.
- **Copies (2026-11-08):** an immutable `let` takes its initializer's floor
  when it has the same type (or is a literal), so `scores`, which guards
  `awdh ≥ 1` and loops to `let i32 dh ← awdh`, now gets the counted loop. Seen
  in the emitted Metal; its share of decode-layer (about 1 us, from form 17)
  is below the laptop's run-to-run spread once warm, so it is not separately
  timed.
- **Left:**
  - A guard only proves floors from literal comparisons (`x ≥ 1`, `x ≻ 0`),
    not from other bindings.
- **Size generics (2026-11-08):** an instance at a literal shape now reads a
  witnessed `size Q` as the literal (monomorphization folds the extent read
  once the instance's shapes are final), so `0 ‥ Q` has a literal trip count
  and the kernel binds no extent buffer for it. Form 18 1.5 -> 1.2 us, the
  same as a literal bound. decode-layer 122.7-128.4 us against 139.0-142.1 us
  before the range and size changes, in alternating runs; decode-token 5.54
  -> 5.13 ms per token (means of three alternating pairs, each pair faster by
  0.12-0.80 ms). An extent a
  reduction or scan takes as an operand stays a read; an instance at a
  run-time size keeps its reads.

### Loops the Metal backend can unroll, and the facts that would allow it

- **What unrolls today (historical):** the retired Metal lane emitter's
  counted-loop path (`lane_counted_loop`, deleted with the MIR emitter) took a
  unit-step loop with constant start and bound of at most 64 iterations, or
  (since the change above) a unit-step loop that range lowering proved
  ascending, with any bound the loop leaves unchanged. Both get
  `#pragma clang loop unroll_count(8)`; every other loop becomes a general
  `while (true)`.
- **Strided loops** (2026-11-08, in a kernel):
  - A range with a positive literal step, `for range p ‥ 960 step 32`, is
    admitted since radix `c454ab94da`: the kernel checker bounds its binder by
    the unit-step range (a stepped range visits a subset of it), and lowering
    drops the run-time step check and its panic path when the step is a
    positive literal. It runs in 3.8 us against 4.6-5.1 us for the
    `while k ≺ D { ...; k ← k + Q }` form kernels used before. It walks one
    direction when its bounds prove it ascends, but the counted path does not
    take a step other than 1 yet.
  - A run-time step (`step Q`, `step s`) is admitted since 2026-11-09: its
    "step is positive" check traps through the kernel's fault record (the
    panic is a fatal fault site, and its `Unreachable` block a structured
    leaf), and the binder keeps the unit-step bounds. Only unit steps take
    the counted, unrolled Metal path.
  - A counted loop with a computed index (`p + 32 * (i ↦ i32 ⊥ 0)`) is refused
    as well: the conversion may trap and the derived index is unproven.
- **Range-typed bounds:** `trapping<i32, 1 ‥ 64>` is legal, but a kernel
  refuses a ranged parameter (`SEM008 nucleum_ranged_policy_not_built`), a range
  bound must be `int` or `instant`, and a range end that names a `size`
  (`1 ‥ size Q`) parses and is refused by name for now. None of these can
  carry a bound fact into a kernel loop today.
- **The remaining change:** a counted path for a constant step other than 1.

### Reductions and row operations in decode attention

- **Rung:** softmax-decode (forms 0-3), probes at decode shapes (2026-11-08,
  re-timed 2026-11-09 on an idle GPU).
- **Idle-GPU timings (2026-11-09, M5 Max, AC, three alternating rounds):**

  | context | 0: split (3 kernels) | 1: `.softmax()`, literal shape | 2: `.softmax()`, fresh output | 3: `.softmax()` `⇇` reused buffer |
  |---|---|---|---|---|
  | 64 | 12.4 us | 3.2 us | 2.0-2.1 us | 1.5-1.6 us |
  | 512 | | 13.3 us | 4.0 us | 3.9 us |
  | 2048 | 19.0 us | 90.5 us | 13.1-13.2 us | 13.1 us |

  After the workgroup-shared row statistics (2026-11-09, three alternating
  rounds against the previous binary, AC, powermode 2): form 2 at 512 2.1-3.9
  us, at 2048 4.6-5.0 us; form 3 at 512 2.0-2.1 us, at 2048 4.6-4.8 us
  (before: 3.9-4.1 and 13.0-13.4 us). Context 64 is unchanged (its rows are
  narrower than a workgroup). decode-layer at context 2048: 125.7-128.8 us
  per layer against 134.9-140.1 us; at 512, 96.7-100.3 against 97.6-109.3 us
  (inside the spread). decode-token at context 2048 spread 4.9-11.1 ms over
  three rounds, so no token-level figure is claimed.

  Form 1, the literal shape, was meant as the target for the run-time forms,
  and it was the slowest: the literal path never got the SIMD-group or
  workgroup row statistics, so each element rescanned its row (3.2, 13.3 and
  90.5 us above). Since 2026-11-09 a literal width takes the same body as a
  run-time one, and is now slightly faster (three alternating rounds against
  the previous binary, AC, powermode 2): 1.8-2.1 us at 64 (2.0-2.1 before),
  1.9 us at 512 (13.0-13.1), 4.2 us at 2048 (89.8), against 1.5, 2.0 and
  4.6 us for form 3.

  The language form beats the hand-written split at every measured context
  (8x at 64, 1.45x at 2048); the 2026-11-08 figures that had the split ahead
  at context 2048 were taken while another workload shared the GPU. Copying
  into a reused buffer saves the fresh output's fixed ~0.5 us per call:
  visible on a short row, gone in a long one. decode-layer and decode-token
  now use form 3: decode-layer 89.2-90.0 us against 90.3-92.3 us per layer
  (three alternating rounds); decode-token shows no difference beyond its
  0.7 ms run-to-run spread (old 3.55-4.23 ms, new 4.04-4.27 ms over six
  rounds; the expected ~32 us per token is far below that noise).
- **Done:** a grouped reduction stored into a `mut` tensor gets its buckets
  (radix `7746c2e9c8`); a run-time-shaped `.softmax()` runs on Metal and on
  the CPU device (`368c36ee53`, `d3a064207f`); the run-time Metal body reduces
  each row per SIMD group when the width is a multiple of 32 (`12157a5d85`),
  and since 2026-11-09 once per 128-lane workgroup when the width is a
  multiple of 128 (the SIMD groups combine through threadgroup memory).
  At context 64 the softmax step is 3.0 us against 12.6 us for the three split
  kernels, and decode-layer and decode-token now use it (21 launches a layer;
  decode-token's layer binds the fresh result to a local, so it needs no copy
  into a `mut` parameter). Since 2026-11-09 grouped `max` and `min` run on the
  device as whole-grid reductions (each bucket folds its terms, a number beats
  NaN, and an empty bucket takes the `coalesce` value), and a grouped
  reduction needs no `thread lane let … { … }` term: without one, its term is
  the element itself. `out ⇇ reduce … per …` and `out ⇇ x.softmax()` write
  straight into a kernel's `mut` output on Metal, like their `return` forms.
- **Left:**
  - Row operations at literal and run-time shapes got different bodies.
    Since 2026-11-09 softmax, RMSNorm and LayerNorm share one per-element
    body (the retired MIR emitter's row statistics: the row's statistics are
    shared across the SIMD group or the 128-lane workgroup), RMSNorm and
    LayerNorm launch 128-lane workgroups like softmax (they had one thread
    per workgroup), a literal RMSNorm runs (it was refused on Metal), and a
    run-time LayerNorm compiles (its extent channels shared buffer slots with
    its weight and bias). Probe of `o ⇇ x.softmax()`, `x.rms_norm(...)` and
    `x.layer_norm(...)`, previous binary to new, ms per call, AC, powermode 2:

    | shape | RMSNorm run-time | LayerNorm literal | LayerNorm run-time |
    |---|---|---|---|
    | 15x512 | 0.022 -> 0.0021 | 0.0084 -> 0.0021 | 0.042 -> 0.0024 |
    | 15x2048 | 0.091 -> 0.0036 | 0.050 -> 0.0039 | 0.187 -> 0.0045 |
    | 1x960 | 0.039 -> 0.0047 | 0.0102 -> 0.0052 | 0.076 -> 0.0059 |
    | 64x4096 | 1.40 -> 0.020 | 0.69 -> 0.033 | 2.88 -> 0.036 |
    | 4096x1024 | 5.84 -> 0.18 | 3.50 -> 0.20 | 12.1 -> 0.25 |
    | 2048x4096 | 46.2 -> 0.76 | 23.2 -> 0.97 | 93.7 -> 1.08 |

    Softmax and a literal RMSNorm (already on the per-row workgroup launch)
    are unchanged.

    Many wide rows, and widths SIMD groups cannot divide, now take one SIMD
    group per row: its 32 lanes fold the row once per statistic and write it
    together. The per-row bodies had also never been reachable from source:
    their admission wanted the recipe to write the output local itself,
    while `out ⇇ x.softmax()` and `return x.rms_norm(...)` lower through a
    temp (radix `result_ends_as_output` now follows the forward). Previous
    commit to new, ms per call:

    | shape | softmax literal / run-time | RMSNorm run-time | LayerNorm literal / run-time |
    |---|---|---|---|
    | 16x2049 | 0.134 -> 0.016 / 0.256 -> 0.016 | 0.110 -> 0.015 | 0.084 -> 0.018 / 0.208 -> 0.018 |
    | 1024x1024 | 0.036 -> 0.014 / 0.044 -> 0.017 | 0.041 -> 0.024 | 0.047 -> 0.023 / 0.060 -> 0.026 |
    | 4096x1024 | 0.173 -> 0.074 / 0.196 -> 0.092 | 0.172 -> 0.115 | 0.191 -> 0.106 / 0.243 -> 0.128 |
    | 2048x4096 | 1.06 -> 0.18 / 1.08 -> 0.19 | 0.70 -> 0.21 | 0.91 -> 0.24 / 1.02 -> 0.24 |

    Literal and run-time shapes are now within ~25% of each other for all
    three operations at every probed shape; a literal RMSNorm on the per-row
    workgroup launch (0.19 ms at 2048x4096) is no faster than one SIMD group
    per row.
  - Run-time rows still rescan a row once per 128-lane workgroup (16 times at
    2048 wide). One workgroup per row needs a run-time row-reduction launch
    contract (the row-reduction contract is literal-only); at decode shapes
    the remaining cost is near launch latency.
  - On the CPU device, grouped reductions run natively (no interpreter fallback)
    since 2026-11-09 (exact float bucket sums through the shared
    `radix_mir::ExactF64Sum`), but collection recipes do not: a bodiless
    ungrouped `return reduce via max …` (`TensorMax`) and `.softmax()` have
    no native CPU executor and are refused there (`ENGINE002`).
  - The reference interpreter's host form folds a grouped float `sum` with a
    running sum in the term's width (1e16 + 1 - 1e16 gives 0 in f32), while
    its grid executor, Metal and the CPU device sum exactly (giving 1). Both
    are within the kernel tolerance; the two interpreter paths should agree.
  - A grouped `argmax`/`argmin`, `product`, `all` or `any` is still refused on
    the device (the refusal now says which operators a grouped device
    reduction supports).
  - `SEM010.reducta_group_extent_unknown` has no locale row.

### The GEMV body on layer-sized matrices

- **Rungs:** gemv-layer, gemv-token, decode-token (2026-11-09, M5 Max, idle
  GPU, alternating base and new binaries).
- **Done:** the direct GEMV body keeps its launch (an 8x8 workgroup per 8-row
  tile) and changes how the tile is read and reduced. Each invocation loads
  four elements at a time (`packed_float4`, so any K and any row start
  qualify; a scalar loop takes the `K % 4` tail and BF16 operands). Both SIMD
  groups split K across all 8 rows, and `simd_sum` plus one barrier replaces
  the threadgroup tree reduction. Before choosing it, a standalone Metal
  harness timed 17 bodies over a token's 224 layer GEMVs on distinct weights:
  every simdgroup-reduced body landed at 2.43-2.60 ms against 3.35-3.50 ms
  for the old one; the scalar loads with `simd_sum` alone gave 2.80 ms.
- **Measured:** gemv-token 3.60 -> 2.75 ms (402 -> 527 GB/s); gemv-layer
  78.5 -> 51.5 us; decode-token, three alternating rounds at context 64:
  4.82-5.38 ms (base) -> 4.29-4.66 ms (new GEMV) -> 4.19-4.25 ms (new GEMV
  and `.softmax()`), and 4.06 ms in a later run.
- **Left:**
  - gemv-output-head is 3-6% slower on the rung (330-338 -> 342-354 us,
    alternating), while the harness times the new body equal on one repeated
    head and about 5% faster on cold heads. The rung repeats the same 188 MB
    head 16384 times; the gap is outside the kernel's GPU time and is not yet
    explained.
  - Short literal direct projections now use four rows per 64-lane workgroup
    (16x4, rather than 8x8) below 1024 output rows. This doubles the 320-row
    k/v grid from 40 to 80 workgroups without changing any row's K split or
    reduction order. Shared-input qkv uses the same rule when every product
    is short. Runtime-extent and static vector-grid paths are unchanged.
    The target rule, bitwise hardware proof, all before/after timing samples
    and the still-open idle-GPU ~527 GB/s acceptance are recorded in
    `performance/PATTERNS.md`, P17's short-GEMV fill receipt.

### Multi-recipe kernels on the CPU device

- **Rung:** qkv-glyph now passes on the clif-jit corpus lane: its shared-input
  plan retains all parameters and runs the original body as one whole call.
- **Remaining restriction:** other multi-recipe bodies still decompose into
  units whose partial bindings cannot call the CPU engine's whole source body.
  The two-matmul `corpus/product/tensor-fragment` cases remain outside that
  engine's admission. Native strict CPU collection calls are separate work.

### The fused-attention and quantized-product KIR classes have no rung

- **Boundary (2026-11-22):** no rung reaches the fused attention
  (`BatchedAttention`, context-sequence-major) or the quantized product
  (`QuantizedMatMul`) KIR class, and none can until the language grows a
  spelling for them. Both collection ops are target-lane-owned internal
  vocabulary (`radix-module`'s bijection ratchet lists them on its permanent
  allowlist): no intrinsic row, grammar production or method lowers to either,
  and the model-fact device-plan construction that does produce them
  (`radix-mir`'s `device_plan_ingress`) is driven by no `faber` command, so no
  checked source can form the kernel units those classes launch. The
  product-path launch plumbing exists
  (`crates/faber/src/package/device/kir_attention.rs`, `kir_quantized.rs`;
  the class names appear in `--stats` under `device.kir`), but nothing
  source-checked reaches it.
- **Checked today:** the class programs themselves, at the program level —
  `radix-kir-lower`'s `attention` and `quantized` tests build them, run them
  on the independent oracle against an `f64` closed form within the kernel
  tolerance and, on hardware (`--ignored`), on Metal; `attention_operands`
  reads the fused form's operands from an emitted kernel body. Both hardware
  suites pass at main `9cc0a607bb` (M5 Max, 2026-11-22).
- **Left:** an end-to-end rung — class names in `--stats` on cpu and metal,
  self-checked against a host `f64` reference — needs a language-core decision
  on the spelling first. The paired timing against the pre-KIR base
  `d5248bd789` is not recoverable: both classes, their lowering and their tests
  are entirely post-base.

### 2026-11-29, Apple M5 Max, Metal, AC power (powermode 2): `faber 1.26.0` (`1c13ad768e`) full sweep

`scripta/corpus-ramp --suite inference --device metal --limit 5 --peak-gbps 546`
on modernized `proof` `b24351c` using release `faber 1.26.0` (commit
`1c13ad768eee77991d8fc79eba8f8cf188a250bd`), plus extra forms for
`prefill-layer` (`64 1`, `512 1`) and `softmax-decode` form 3 (`out ⇇ x.softmax()`
at context 64, 512, 2048). Power remained `AC Power, powermode 2` at start and
end of every run; all 22 runs matched their oracles and were straight
(`gemv-token` re-verified with `--repeat 3` after a single-point spike on pass 1).

| Case | Unit | Last doubling | Rate / Floor | Note |
| --- | ---: | ---: | --- | --- |
| `launch-chain` | 1.1 µs | 1.1 µs | 910k launches/s | |
| `launch-cost 1` | 1.2 µs | 1.3 µs | 861k launches/s | |
| `qkv-glyph` | 5.4 µs | 5.3 µs | 1,135 GB/s *(cache)* | 1.00× parity with `qkv-stacked`; 6.7× faster than `qkv-split` |
| `qkv-stacked` | 5.4 µs | 6.1 µs | 1,146 GB/s *(cache)* | |
| `qkv-split` | 36.0 µs | 36.0 µs | 171 GB/s (31%) | |
| `gemv-layer` | 51.9 µs | 51.9 µs | 759 GB/s *(cache)* | 4.7× faster than `-split`, 17.6× faster than `-lane` |
| `gemv-layer-split` | 241.5 µs | 243.2 µs | 163 GB/s (30%) | |
| `gemv-layer-lane` | 913.2 µs | 934.8 µs | 43 GB/s (8%) | Pre-`#5581` KIR loop checks |
| `gemv-output-head` | 0.401 ms | 0.439 ms | 471.2 GB/s (86%) | |
| `gemv-token` (`--repeat 3`) | 3.585 ms | 3.590 ms | 404.3 GB/s (74%) | 2.4× faster than `gemv-token-split` |
| `gemv-token-split` | 8.736 ms | 8.774 ms | 165.9 GB/s (30%) | |
| `softmax-decode 64 0` | 27.4 µs | 27.2 µs | — | 3-kernel split form |
| `softmax-decode 64 3` | 2.0 µs | 2.1 µs | 490k/s | Built-in `out ⇇ x.softmax()`, 13.7× faster than form 0 |
| `softmax-decode 512 3` | 3.0 µs | 3.1 µs | 331k/s | Default-tier `kir_math_exp` |
| `softmax-decode 2048 3` | 7.2 µs | 7.3 µs | 138k/s | Default-tier `kir_math_exp` |
| `attention-decode 512` *(historical wide)* | 304.8 µs | 305.8 µs | — | Historical pre-import unsplit wide KV loop |
| `attention-decode-split 512` *(historical split)* | 84.5 µs | 89.1 µs | — | Historical pre-import clean-room split (3.6× faster than unsplit) |
| `decode-layer 64` | 129.8 µs | 135.8 µs | — | `--stats-file`: `scores` 30.9 µs, attention total ~51 µs (~40%) |
| `decode-token 64 0` | 5.112 ms | 5.376 ms | 283.0 GB/s (52%) | 195.6 tokens/s |
| `prefill-layer 64 0` | 0.651 ms | 0.671 ms | — | −20% vs. Nov 2026 (`0.81 ms`) |
| `prefill-layer 64 1` | 0.566 ms | 0.616 ms | — | |
| `prefill-layer 512 1` | 5.416 ms | 5.777 ms | — | `--stats-file`: 7 GEMMs 1.24 ms; `scores_rows`+`context_rows` 4.63 ms (85%) |

- **Attention dominates prefill and decode:** On `prefill-layer 512 1`, all seven
  built-in `·` GEMMs finish in 1.24 ms while the hand-written `scores_rows`
  (1.92 ms) and `context_rows` (2.71 ms) lane loops take 4.63 ms (85% of the
  layer) under `1.26.0` pre-`#5581` loop checks and an unfused score matrix.
- **Shared-input GEMV fusion gap in decode:** `qkv-glyph` matches `qkv-stacked`
  1.00× (5.4 µs), while `decode-layer` / `decode-token` still dispatch separate
  `gemv` launches for `q`/`k`/`v` and `gate`/`up`.

### 2026-12-02, Apple M5 Max, Metal, AC power (powermode 2): `faber 1.28.0` full sweep

Commands run sequentially on `proof` `30df04c` (`macOS 27.2.1`, `Apple M5 Max`, `AC Power`, `powermode 2`, `faber 1.28.0`, `Python 3.15.2`):

```bash
./scripta/check-smoke --device cpu
./scripta/check-smoke --device metal
./scripta/corpus-ramp --suite inference --device metal --limit 5 --peak-gbps 546 \
  --faber "$FABER_BIN" --json /tmp/proof-bench-v1.28.0-inference.json
./scripta/corpus-ramp --suite inference --device metal --limit 5 --peak-gbps 546 \
  --faber "$FABER_BIN" --case prefill-layer --extra "64 1"
./scripta/corpus-ramp --suite inference --device metal --limit 5 --peak-gbps 546 \
  --faber "$FABER_BIN" --case prefill-layer --extra "512 1"
./scripta/corpus-ramp --suite inference --device metal --limit 5 --peak-gbps 546 \
  --faber "$FABER_BIN" --case softmax-decode --extra "64 3"
./scripta/corpus-ramp --suite inference --device metal --limit 5 --peak-gbps 546 \
  --faber "$FABER_BIN" --case softmax-decode --extra "512 3"
./scripta/corpus-ramp --suite inference --device metal --limit 5 --peak-gbps 546 \
  --faber "$FABER_BIN" --case softmax-decode --extra "2048 3"
```

Smoke summary (`clif-jit` CPU and Metal): `17 case(s): 17 passed, 0 refused, failed: 0`. Ramp summary: **`17/17` base cases + `5/5` extra forms passed (`22/22` passed, `0` refused, `0` errors)**, with `AC Power, powermode 2` unchanged at start and end and **zero** `NOT STRAIGHT` flags on pass 1.

| Case | Unit | Last doubling | Rate / Floor | Note |
| --- | ---: | ---: | --- | --- |
| `launch-chain` | 0.9 µs | 0.9 µs | 1,117k launches/s | 1.22× faster than `1.26.0` (1.1 µs) |
| `launch-cost 1` | 1.0 µs | 0.9 µs | 1,040k launches/s | 1.20× faster than `1.26.0` (1.2 µs) |
| `qkv-glyph` | 4.8 µs | 5.0 µs | 1,278 GB/s *(cache)* | 1.02× parity with `qkv-stacked`; 3.4× faster than `qkv-split` |
| `qkv-stacked` | 4.7 µs | 5.0 µs | 1,304 GB/s *(cache)* | |
| `qkv-split` | 16.2 µs | 17.0 µs | 379 GB/s (69%) | 2.22× faster than `1.26.0` (36.0 µs) |
| `gemv-layer` | 52.5 µs | 53.0 µs | 750 GB/s *(cache)* | 2.17× faster than `-split`, 4.57× faster than `-lane` |
| `gemv-layer-split` | 113.8 µs | 114.4 µs | 346 GB/s (63%) | 2.12× faster than `1.26.0` (241.5 µs) |
| `gemv-layer-lane` | 239.7 µs | 245.8 µs | 164 GB/s (30%) | 3.81× faster than `1.26.0` (913.2 µs) |
| `gemv-output-head` | 0.405 ms | 0.423 ms | 466.1 GB/s (85%) | |
| `gemv-token` | 3.014 ms | 2.923 ms | 480.9 GB/s (88%) | 1.19× faster than `1.26.0` (3.585 ms); 1.59× faster than `-split` |
| `gemv-token-split` | 4.778 ms | 4.764 ms | 303.4 GB/s (56%) | 1.83× faster than `1.26.0` (8.736 ms) |
| `softmax-decode 64 0` | 19.5 µs | 19.7 µs | 51.4k/s | 1.41× faster than `1.26.0` (27.4 µs) |
| `softmax-decode 64 3` | 1.7 µs | 1.7 µs | 600k/s | Built-in `out ⇇ x.softmax()`, 11.5× faster than form 0 |
| `softmax-decode 512 3` | 2.6 µs | 2.6 µs | 386k/s | 1.15× faster than `1.26.0` (3.0 µs) |
| `softmax-decode 2048 3` | 6.0 µs | 6.0 µs | 167k/s | 1.20× faster than `1.26.0` (7.2 µs) |
| `attention-decode 512` *(historical wide)* | 178.8 µs | 181.1 µs | 5.59k/s | Historical pre-import wide kernels; 1.70× faster than `1.26.0` (304.8 µs) |
| `attention-decode-split 512` *(historical split)* | 51.1 µs | 51.9 µs | 19.57k/s | Historical pre-import split kernels; 1.65× faster than `1.26.0` (84.5 µs); 3.5× faster than unsplit |
| `decode-layer 64` | 98.1 µs | 106.4 µs | 10.19k/s | 1.32× faster than `1.26.0` (129.8 µs) |
| `decode-token 64 0` | 4.337 ms | 4.631 ms | 333.7 GB/s (61%) | **230.6 tokens/s** (+17.9% over `1.26.0`'s 195.6 tokens/s) |
| `prefill-layer 64 0` | 0.845 ms | 0.931 ms | 46.5 GB/s (9%) | Slower than `1.26.0` (0.651 ms) |
| `prefill-layer 64 1` | 0.859 ms | 0.911 ms | 45.8 GB/s (8%) | Slower than `1.26.0` (0.566 ms), matching single-GEMM shift in `training` |
| `prefill-layer 512 1` | 3.073 ms | 3.573 ms | 12.8 GB/s (2%) | 1.76× faster than `1.26.0` (5.416 ms) |

- **Counted lane-loop improvements lift every hand-written decode and prefill rung:** `gemv-layer-lane` (3.81×), `qkv-split` (2.22×), `gemv-layer-split` (2.12×), `gemv-token-split` (1.83×), `prefill-layer 512 1` (1.76×), `attention-decode 512` (1.70×), and `attention-decode-split 512` (1.65×) all advance sharply, bringing end-to-end SmolLM2-360M `decode-token` from 195.6 to **230.6 tokens/s** (4.337 ms/token) and `gemv-token` to **480.9 GB/s** (88% of 546 GB/s).
- **Short-prompt `prefill-layer 64` regressed:** `prefill-layer 64 0` (`0.651 → 0.845 ms`) and `prefill-layer 64 1` (`0.566 → 0.859 ms`) slowed while `prefill-layer 512 1` improved 1.76× (`5.416 → 3.073 ms`), consistent with the small-M GEMM shift observed on `gemm-layer-expr` in `training/`.
- **Grouped shared-input GEMV in `decode-token` (optional comparison rung, not a target):** grouping q/k/v and gate/up the way `qkv-glyph` groups them — three `⇇ ·` statements over one input in one kernel — takes a layer from 19 to 16 launches, 96 fewer per token, with exact argmax and sampled-head parity against the ungrouped token. Full-token time moves by under 1% at context 64 (`4.828 → 4.797 ms/token` buffered, `5.266 → 5.224 ms/token` streaming), so the token is weight-bandwidth bound at these shapes, not launch bound; the grouping is recorded here as a comparison rung, not pursued as a primary optimization.

## EXL3 Trellis Quantization (`exl3-trellis`, 2026-12-06, `faber 1.32.0`, M5 Max Metal AC & RTX 5070 CUDA)

`exl3-trellis` implements the ExLlamaV3 / QTIP trellis quantization codec (`3INST`, `MCG`, and `MUL1` procedural codebooks, 16×16 tail-biting tiles with `tensor_core_perm`, two-pass Kronecker block-128 Walsh-Hadamard transform, and fused on-the-fly 4-bpw `4096×4096` GEMV) from one portable Faber source targeting CPU, Metal, and CUDA. Every run verifies all 65,536 states of all three codebooks and three 256×256 tile reconstructions into native `tensor<u16, [...]>` buffers bit-for-bit against [`exl3-trellis/reference.py`](exl3-trellis/reference.py), plus host `f64` parity on the timed `4096×4096` output (`mismatches 0`).

Measured with `./scripta/corpus-ramp --suite inference --case exl3-trellis --device metal --extra <form>` (`AC Power, powermode 2`, `faber 1.32.0`, `8,421,376 B/unit`, `33,554,432 MACs/unit`):

| Form | Description | Last `n` | Unit | Last doubling | Real BW | FP16-equiv BW |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `0` | Specialized `K=4` `MUL1` Split-K (`unsafe`, coalesced `[16, 2, 2048]`) + pre/post FWHT-128 (6 launches) | `131,072` | `53.9 µs` | `56.9 µs` | `156.3 GB/s` | `622.7 GB/s` |
| `1` | Specialized `K=4` `MUL1` Split-K GEMV only (`unsafe`, coalesced `[16, 2, 2048]`, 2 launches) | `131,072` | `45.9 µs` | `47.8 µs` | `183.3 GB/s` | `730.3 GB/s` |
| `2` | Output-tile-sharded `[TN, TK*32]` Split-K slab GEMV (`unsafe`, `[256, 256]` partials, 2 launches) | `131,072` | `62.1 µs` | `60.8 µs` | `135.5 GB/s` | `540.0 GB/s` |
| `3` | Generic runtime-`K` checked Split-K + pre/post FWHT-128 (6 launches) | `16,384` | `498.3 µs` | `523.8 µs` | `16.9 GB/s` | `67.3 GB/s` |

Measured from the exact same `.fab` source on NVIDIA GeForce RTX 5070 (`--device cuda`, `SM 12.0`):

| Form | Description | Last `n` | Unit | Last doubling | Real BW | FP16-equiv BW |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `0` | Specialized `K=4` `MUL1` Split-K (`unsafe`, coalesced `[16, 2, 2048]`) + pre/post FWHT-128 (6 launches) | `32,768` | `91.1 µs` | `108.0 µs` | `92.4 GB/s` | `368.2 GB/s` |
| `1` | Specialized `K=4` `MUL1` Split-K GEMV only (`unsafe`, coalesced `[16, 2, 2048]`, 2 launches) | `32,768` | `97.5 µs` | `101.6 µs` | `86.4 GB/s` | `344.1 GB/s` |
| `2` | Output-tile-sharded `[TN, TK*32]` Split-K slab GEMV (`unsafe`, `[256, 256]` partials, 2 launches) | `32,768` | `75.8 µs` | `80.7 µs` | `111.1 GB/s` | `442.6 GB/s` |
| `3` | Generic runtime-`K` checked Split-K + pre/post FWHT-128 (6 launches) | `8,192` | `424.5 µs` | `441.2 µs` | `19.8 GB/s` | `79.1 GB/s` |

Key optimization takeaways (compared against the initial baseline of `62.0 / 52.1 / 314.3 µs` on Metal AC and `122.5 / 128.6 / 920.4 µs` on RTX 5070 CUDA):
- **Coalesced zero-divergence Split-K + output-sharded slab:** Ordering partials as `[KParts=16, c_hi=2, tn*8+c_lo=2048]` (and `[TN=256, 256]` with `c_hi` outer, `kp` middle, `c_lo` inner in Form `2`) eliminates warp divergence between the two tile halves, gives contiguous tile reads and warp-wide `x_had` broadcasts, and speeds up Form `2` by **5.1×** on Metal (`314.3 → 62.1 µs`, `~46 µs` before sustained thermal ramp) and **12.1×** on CUDA (`920.4 → 75.8 µs`). On CUDA, Form `2`'s `[TN, TK*32]` layout beats Form `1` by `1.29×` because each lane scans 16 contiguous 128-byte `tk` tiles (`2 KB` linear stride) instead of striding `32 KB` across `[TK, TN, 32]`.
- **SWAR 4-byte sum + exact `0x4B000000` FP32 bit-cast + FMA in `decode_mul1_f16`:** Summing the four unsigned bytes of `idx * 2212286765` via `((lo + hi) * 65537) >> 16` and decoding via a single fused multiply-add `fma(f32_from_bits(0x4B000000 + bsum), 0.00676727294921875, -56771.453125)` rounded to `f16` avoids both 64-bit `i64 -> f32` conversions and `u16` range clamps while staying 100% bit-identical across all 65,536 states (`FNV-1a` match across CPU, Metal, and CUDA). The fused operation is mandatory: evaluating the FP32 multiply and subtract with separate intermediate rounding already diverges in `f16` at codebook state `1`. Combined with 5-word sliding-window loads and `w12 = (ab << 12) | (bb >> 20)` shift factoring in the `c_hi == 0` half, Form `1` reaches **`730.3 GB/s` FP16-equivalent** on M5 Max Metal and Form `2` reaches **`442.6 GB/s` FP16-equivalent** on RTX 5070 CUDA.
- **Metal codegen audit (`./scripta/audit-codegen inference/exl3-trellis/main.fab`):** `kir_k3` (`probe_codebooks`) uses native `ushort*` buffers (`184` MSL lines, `0` fault sites); Form `0`/`1` `kir_k16` (`836` MSL lines, `388` `long`, `0` fault sites) and Form `2` `kir_k18` (`834` MSL lines, `383` `long`, `0` fault sites) have zero runtime bounds traps, while checked Form `3` `kir_k44` (`1,077` lines, `49` fault sites, `4` floor-div helpers) tracks remaining compiler codegen headroom (constant-count 32-bit shifts, `assert`-bounded `Div`/`Rem` elision, `i64 -> f32` narrowing on 32-bit-bounded values, and `u32` `W4` load vectorization).

## EXL3 Multi-GPU Owned-Slab Scaling (`exl3-trellis-slab`, 2026-12-07, `faber 1.32.0`)

See [`exl3-trellis-slab/README.md`](exl3-trellis-slab/README.md) for the complete cross-hardware scaling tables, 3-way RTX 5070 and `8× NVIDIA B300 SXM6` comparisons against hand-written `nvcc -O3` and official ExLlamaV3 v1.7.0, reproducible reference harnesses, and structured JSON run records under [`exl3-trellis-slab/runs/2026-12-07/`](exl3-trellis-slab/runs/2026-12-07).

`exl3-trellis-slab` imports its EXL3 `K=4` `MUL1` codecs, block-128 Kronecker FWHT, and 32-row warp-coalesced owned-slab Split-K kernels from `gradus:quant/exl3` and scales **unchanged** across **420× real bandwidth** and **3,580× parameter count** from an **8 GB Apple M1 Mac Mini (Metal)** to an **8× NVIDIA B300 SXM6** cluster (`2.30 TB` HBM3e, `--partitions 1|2|4|8`), verifying all `65,536` codebook states, all `16,384` FWHT-128 elements, and `23`/`46` host `f64` seam rows on every run (`mismatches 0`).

Headline cross-hardware ladder (`faber 1.32.0`, `mismatches 0`, per-GPU `loop_gpu` steady-state deltas):

| Hardware | Backend / `P` | Config (`rows × layers`) | Params / 4-bit Size | `ms/pass` (`tok/s`) | Real BW | FP16-Equiv BW | vs Reference |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| **Apple M1** (`8`-core, `8 GB`) | Metal (`P=1`) | `65,536 × 1` | `1.07B` / `537 MB` | `14.92 ms` (`67.0`) | `36.0 GB/s` | `144.0 GB/s` | Baseline (`1.0×`) |
| **Apple M5 Max** (`32`-core, `36 GB`) | Metal (`P=1`) | `524,288 × 1` | `8.59B` / `4.30 GB` | `10.61 ms` (`94.3`) | **`405.1 GB/s`** | **`1.62 TB/s`** | **`98.8%`** of `410 GB/s` peak |
| **NVIDIA RTX 5070** (`12 GB` GDDR7) | CUDA (`P=1`) | `1,048,320 × 1` | `17.18B` / `8.59 GB` | `13.69 ms` (`73.1`) | **`627.8 GB/s`** | **`2.51 TB/s`** | **`99.9%`** of `nvcc`, **`1.47×`** ExLlamaV3 |
| **1× NVIDIA B300 SXM6** (`275 GiB`) | CUDA (`P=1`) | `1,048,320 × 16` | `274.8B` / `137.5 GB` | `69.11 ms` (`14.5`) | **`1.99 TB/s`** | **`7.95 TB/s`** | **`102.9%`** of `nvcc`, `89.8%` ExLlamaV3 |
| **8× NVIDIA B300 SXM6** (`2.20 TiB`) | CUDA (`P=8`) | `1,048,320 × 80` | `1.37T` / `687.4 GB` | `45.48 ms` (`22.0`) | **`15.11 TB/s`** | **`60.43 TB/s`** | **`101.5%`** of `nvcc`, `85.7%` ExLlamaV3 (`420×` M1) |
| **8× NVIDIA B300 SXM6** (`2.20 TiB`) | CUDA (`P=8`) | `1,048,320 × 224` | **`3.85T` / `1.92 TB`** | **`127.59 ms` (`7.84`)** | **`15.08 TB/s`** | **`60.31 TB/s`** | **`101.4%`** of `nvcc`, `85.6%` ExLlamaV3 (`240.7 GB`/GPU, `560 KB/pass` NVLink) |

## NVFP4 Dual-Scaled Quantization (`nvfp4-linear`, 2026-12-06, `faber 1.32.0`, M5 Max, Metal, AC)

`nvfp4-linear` implements the NVIDIA NVFP4 dual-scaled 4-bit codec (FP4 E2M1 weights packed 8/word in `u32` or 2/byte in `u8` ModelOpt layout, FP8 E4M3FN group-16 scales decoded via IEEE-754 exponent rebiasing, and a scalar `f32` global scale) from one portable Faber source targeting CPU, Metal, and NVIDIA PTX. Every run verifies all 16 E2M1 states (preserving `-0.0`), all 256 FP8 E4M3FN states (subnormals, `-0.0`, canonical NaN), and `256×256` `u32`/`u8` dequantization bit-for-bit against [`nvfp4-linear/reference.py`](nvfp4-linear/reference.py), plus host `f64` parity on 32 strided rows of the timed `4096×4096` output (`mismatches 0`).

Measured with `./scripta/corpus-ramp --suite inference --case nvfp4-linear --device metal --peak-gbps 546 --extra <form>` (`AC Power, powermode 2`, `faber 1.32.0`):

| Form | Description | Last `n` | Unit | Last doubling | Real BW | FP16-equiv BW |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `0` | Specialized `u32` G=16 Split-K (`unsafe`, single LUT, explicit `.fma()`, 2 launches) | `262,144` | `26.0 µs` | `27.7 µs` | `364.7 GB/s` (67%) | `1,292 GB/s` |
| `1` | Specialized `u8` ModelOpt G=16 Split-K (`unsafe`, 2 launches) | `131,072` | `67.9 µs` | `69.1 µs` | `139.5 GB/s` (26%) | `495 GB/s` |
| `2` | Output-sharded 1D-lane `u32` G=16 GEMV (`unsafe`, 1 launch) | `65,536` | `84.6 µs` | `86.3 µs` | `111.9 GB/s` (20%) | `397 GB/s` |
| `3` | Checked runtime-`group_size` `u8` Split-K baseline (branchy FP8, 2 launches) | `65,536` | `95.8 µs` | `96.3 µs` | `98.9 GB/s` (18%) | `351 GB/s` |

Dual-target codegen audit (`./scripta/audit-codegen inference/nvfp4-linear/main.fab`):
- Form `0` (`kir_k10`): **422 MSL lines** (`193` `long`, `0` fault sites, `1` constant LUT array) and **952 PTX lines** (`367` `.b64` regs, `15` `fma.rn.ftz.f32`, `4` `div.u32`, `70` `bra`, scalar `ld.global` `f32:17 u32:2 u8:1`).
- Inlining the `E2M1_LUT` lookup directly in Form `0` collapsed 16 duplicate constant arrays (`kir_k10_c_p0..p15`) down to 1 array and saved 79 `.b64` virtual registers in PTX (`446 → 367`).
- Remaining compiler headroom is isolated in `u32`/`u8` `W4` load vectorization (`form 0` vs. `form 1` is `2.6×` on identical weight bytes), 64-bit arithmetic overflow/fallback checks in NVPTX KIR, loop-invariant lane-coordinate `div.u32` hoisting, and parameterized `float[S, E, M]` kernel lowering.

## OCP MXFP4 & MXFP8 Microscaling Quantization (`mxfp8-mxfp4-linear`, 2026-12-06, `faber 1.32.0`, M5 Max, Metal, AC)

`mxfp8-mxfp4-linear` implements the OCP MXFP4 (FP4 E2M1 + UE8M0 group-32 scales) and MXFP8 (FP8 E4M3FN + UE8M0 group-32 scales, plus DeepSeek-style 2D `128×128` block scales) codecs from one portable Faber source targeting CPU, Metal, and NVIDIA PTX. Every run verifies all 256 UE8M0 states (`e=0` → `2^-127` subnormal, `1..254` → `2^(e-127)`, `255` → canonical NaN), all 256 FP8 E4M3FN states (subnormals, `-0.0`, canonical NaN), all 16 E2M1 nibbles (preserving `-0.0`), and `256×256` dequantization across MXFP4 G=32, MXFP8 G=32, and 2D `128×128` MXFP8 bit-for-bit against [`mxfp8-mxfp4-linear/reference.py`](mxfp8-mxfp4-linear/reference.py), plus host `f64` parity on 32 strided rows of the timed `4096×4096` output (`mismatches 0`).

Measured with `./scripta/corpus-ramp --suite inference --case mxfp8-mxfp4-linear --device metal --peak-gbps 546 --extra <form>` (`AC Power, powermode 2`, `faber 1.32.0`). Because `corpus-ramp` validates every `--extra` form against the single fixed stdout oracle (`bytes_per_unit 8945664`, matching default form `0`), `corpus-ramp`'s printed `GB/s` column reflects form `0`'s `8.95 MB` footprint (`bytes / unit_s / 1e9`). To reproduce the `Real BW` column below in GB/s from `corpus-ramp`'s printed `unit ms` (which is rounded to 4 decimal places), compute `actual_bytes / (unit_ms * 1e6)` — or equivalently scale `corpus-ramp`'s printed `GB/s` by `1.9377×` for forms `1` and `3` (`17,334,272 B`) and `1.8792×` for form `2` (`16,811,008 B`):

| Form | Description | Bytes/unit | Last `n` | Unit | Last doubling | Real BW | FP16-equiv BW |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `0` | Specialized MXFP4 `u32` G=32 Split-K (`unsafe`, bit-shift UE8M0, single LUT, `.fma()`) | `8.95 MB` | `262,144` | `24.0 µs` | `24.2 µs` | `372.2 GB/s` (68%) | `1,397 GB/s` |
| `1` | Specialized MXFP8 `u32` G=32 Split-K (`unsafe`, bit-rebiasing FP8 + bit-shift UE8M0) | `17.33 MB` | `131,072` | `52.3 µs` | `52.8 µs` | `331.2 GB/s` (61%) | `642 GB/s` |
| `2` | DeepSeek 2D `128×128` block-scaled MXFP8 `u32` Split-K (`unsafe`, `1 KB` scales) | `16.81 MB` | `131,072` | `49.1 µs` | `50.9 µs` | `342.6 GB/s` (63%) | `684 GB/s` |
| `3` | Gradus-verbatim `block_fp8.fab` `u32` G=32 checked Split-K (7-mul UE8M0 + branchy FP8) | `17.33 MB` | `32,768` | `159.9 µs` | `161.2 µs` | `108.4 GB/s` (20%) | `210 GB/s` |

Dual-target codegen audit (`./scripta/audit-codegen inference/mxfp8-mxfp4-linear/main.fab`):
- Form `0` (`kir_k14`): **394 MSL lines** (`173` `long`, `0` fault sites, `1` constant LUT array) and **977 PTX lines** (`346` `.b64` regs, `17` `fma`, `4` `div.u32`, `83` `bra`, scalar `ld.global` `f32:16 u32:2 u8:1`).
- Form `1` (`kir_k15`) & Form `2` (`kir_k16`): **585 MSL lines** (`222` `long`, `0` fault sites) and **821–826 PTX lines** (`334–336` `.b64` regs, `5` `fma`, `3–4` `div.u32`, `75` `bra`, scalar `ld.global` `f32:4 u32:1 u8:1`).
- Form `3` (`kir_k17`): **1,205 MSL lines** (`20` fault sites, `3` `kir_floor_div`/`rem` helpers) and **1,454 PTX lines** (`378` `.b64` regs, `318` `.f32` regs, `0` `fma`, `8` `div`, `186` `bra`), running `3.06×` slower than Form `1` on identical bytes.
- Key compiler headroom isolated by the audit: if-converting pure scalar `c ✓ a ✗ b` conditionals into branchless `select`/`selp`, direct 32-bit immediate shifts for constant-count `b32`/`u32` shifts (eliminating 64-bit `min(K, 64)`/`& 0xFFFFFFFF` expansion), intra-iteration SLP `W4` load coalescing for contiguous `f32` activation loads (`x[j0..j0+3]`), propagating kernel `assert` bounds into signed `Div`/`Rem` to elide dead zero/`INT64_MIN/-1` traps and floor-div helpers, and preserving proven integer sub-ranges across explicit `↦` integer conversions.

## GGML IQ4_NL Non-Linear Quantization (`iq4-nl-linear`, 2026-12-06, `faber 1.32.0`, M5 Max, Metal, AC)

`iq4-nl-linear` implements the GGML `IQ4_NL` 4-bit non-linear lookup quantization codec (block-32, 18 bytes/block: 2-byte `f16` scale `d` + 16 packed nibble bytes mapping low nibbles to elements `0..15` and high nibbles to elements `16..31` through the 16-entry signed `kvalues_iq4nl` table) from one portable Faber source targeting CPU, Metal, and NVIDIA PTX. Every run verifies all 16 `kvalues_iq4nl` entries and `256×256` block dequantization across all three layouts (`u32`, raw 18-byte `u8`, and structured `IQ4_NL` block genus) bit-for-bit against [`iq4-nl-linear/reference.py`](iq4-nl-linear/reference.py), plus host `f64` parity on 32 strided rows of the timed `4096×4096` output (`mismatches 0`).

Measured with `./scripta/corpus-ramp --suite inference --case iq4-nl-linear --device metal --peak-gbps 546 --extra <form>` (`AC Power, powermode 2`, `faber 1.32.0`):

| Form | Description | Last `n` | Unit | Last doubling | Real BW | FP16-equiv BW |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `0` | Specialized `u32` Split-K (`unsafe`, hoisted `f16` scale, single LUT, `.fma()`, 2 launches) | `262,144` | `22.5 µs` | `23.1 µs` | `421.3 GB/s` (77%) | `1,494 GB/s` |
| `1` | Raw 18-byte `u8`-packed GGML block Split-K (`unsafe`, zero re-layout, 2 launches) | `131,072` | `59.2 µs` | `61.5 µs` | `160.0 GB/s` (29%) | `568 GB/s` |
| `2` | Output-sharded 1D-lane `u32` slab GEMV (`unsafe`, 1 launch) | `131,072` | `49.9 µs` | `50.9 µs` | `189.9 GB/s` (35%) | `673 GB/s` |
| `3` | Gradus-verbatim `iq4_nl.fab` 1-lane-per-row baseline (`tensor<IQ4_NL>`, checked, 1 launch) | `8,192` | `619.4 µs` | `619.7 µs` | `15.3 GB/s` (3%) | `54 GB/s` |

Dual-target codegen audit (`./scripta/audit-codegen inference/iq4-nl-linear/main.fab`):
- Form `0` (`kir_k8`): **571 MSL lines** (`287` `long`, `0` fault sites, `1` constant LUT array) and **1,527 PTX lines** (`565` `.b64` regs, `31` `fma.rn.ftz.f32`, `6` `div`/`rem`, `108` `bra`, scalar `ld.global` `b16:1 f32:32 u32:4`).
- Form `1` (`kir_k9`): **170 MSL lines** (`68` `long`, `0` fault sites) and **465 PTX lines** (`148` `.b64` regs, `51` `bra`, `ld.global` `f32:2 u8:3`); `2.63×` slower than Form `0` on identical compressed weight bytes due to scalar `u8` loads and per-block 2-byte unaligned `f16` assembly.
- Form `3` (`kir_k29`, Gradus-verbatim `tensor<IQ4_NL>`): **91 MSL lines** (`3` fault sites) and **209 PTX lines** (`5` `div`/`rem`, `23` `bra`, `ld.global` `f32:1 u8:3`); Form `0` runs **27.5×** faster (`619.4 µs → 22.5 µs`) by hoisting the `f16` block scale, splitting K across 16 lanes/row, unrolling `u32` word loads, and eliminating inner-loop `div`/`rem` and redundant packed-load fault traps.

## GGML Ternary Quantization (`ternary-tq-linear`, 2026-12-06, `faber 1.32.0`, M5 Max, Metal, AC)

`ternary-tq-linear` implements GGML `TQ2_0` (2-bit ternary `{-1, 0, +1}`, 66 bytes per 256-weight block) and `TQ1_0` (base-3 5-trits/byte fixed-point, 54 bytes per 256-weight block) linear projections from one portable Faber source targeting CPU, Metal, and NVIDIA PTX. Every run verifies all 81 valid 4-trit `TQ2_0` byte states (`324` values), all 256 `TQ1_0` byte states across all 5 base-3 positions via the shared SWAR base-3 decoder (`1,280` values), and `256×256` block dequantizations in both `u32`-packed SWAR and GGML struct (`TQ2_0` / `TQ1_0`) wire layouts bit-for-bit against [`ternary-tq-linear/reference.py`](ternary-tq-linear/reference.py), plus NaN-safe host `f64` parity on 32 strided rows of the timed `4096×4096` output (`mismatches 0`).

Measured with `./scripta/corpus-ramp --suite inference --case ternary-tq-linear --device metal --peak-gbps 546 --extra <form>` (`AC Power, powermode 2`, `faber 1.32.0`):

| Form | Description | Bytes/unit | Last `n` | Unit | Last doubling | Real BW | FP16-equiv BW |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `0` | Specialized `TQ2_0` `u32`-packed Split-K (`unsafe`, `KParts=16`, zero-multiply add/sub, 2 launches) | `4.36 MB` | `262,144` | `16.8 µs` | `18.2 µs` | `260.2 GB/s` (48%) | `2,005 GB/s` |
| `1` | Specialized `TQ1_0` base-3 SWAR `u32` Split-K (`unsafe`, `KParts=16`, unrolled `*3` + add/sub, 2 launches) | `3.57 MB` | `262,144` | `19.1 µs` | `20.3 µs` | `187.5 GB/s` (34%) | `1,763 GB/s` |
| `2` | Output-sharded 1D-lane `TQ2_0` `u32` slab GEMV (`unsafe`, 1 launch, `--partitions N` ready) | `4.36 MB` | `131,072` | `47.6 µs` | `48.9 µs` | `91.6 GB/s` (17%) | `706 GB/s` |
| `3` | Gradus-verbatim `tq2_0.fab` 1-lane-per-row checked baseline (`tensor<TQ2_0, [4096, 16]>`, 1 launch) | `4.36 MB` | `8,192` | `626.0 µs` | `644.7 µs` | `7.0 GB/s` (1%) | `53.7 GB/s` |

Form `0` achieves `37.4×` speedup over the Gradus-verbatim Form `3` baseline and crosses `2.0 TB/s` FP16-equivalent throughput with zero inner-loop float multiplies. Form `1` (`TQ1_0`) emits its form-specific `bytes_per_unit 3571712` (verified by `reference.py --form 1`) so `corpus-ramp --extra 1` directly reports the exact `3.57 MB/unit` `TQ1_0` bandwidth and percent-of-peak.

Dual-target codegen audit (`./scripta/audit-codegen inference/ternary-tq-linear/main.fab`):
- Form `0` (`kir_k14`): **591 MSL lines** (`144` `long`, `0` fault sites) and **998 PTX lines** (`272` `.b64` regs, `0` `fma`, `3` `div.u32`, `135` `bra`, scalar `ld.global` `b16:1 f32:16 u32:1`).
- Form `1` (`kir_k15`): **1,927 MSL lines** (`530` `long`, `0` fault sites) and **3,502 PTX lines** (`1,077` `.b64` regs, `0` `fma`, `24` `div.u32`, `453` `bra`, scalar `ld.global` `b16:1 f32:56 u32:3`).
- Form `3` (`kir_k17`): **106 MSL lines** (`45` `long`, `1` fault site) and **257 PTX lines** (`84` `.b64` regs, `6` `div`/`rem`, `25` `bra`, `ld.global` `f32:1 u8:3`, routing `(q - 1) ↦ f32` through `cvt.rn.f64.s64` + `cvt.rn.f32.f64` and `TQ2_0.d` through two `ld.global.u8` loads).
- Remaining compiler headroom is isolated in direct `int -> f32` PTX conversion (avoiding the FP64 intermediate), aligned 2-byte packed struct loads (`ld.global.u16` for 2-byte-aligned `f16` block scales), unsigned power-of-two `div.u32`/`rem.u32` strength reduction to shift/mask, scalar if-conversion to `select`/`selp`, constant-shift 32-bit folding, and SLP `W4` load coalescing.
