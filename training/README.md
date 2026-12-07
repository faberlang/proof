# Training throughput rungs

Small, self-contained Faber programs, each one step of model training, timed
on a device. This ladder follows the inference ladder (`inference/`).
Its purpose is stress: each case puts one piece of training on the language
and the compiler, so a slow piece shows where Faber, its compiler or a backend
is slow. A case that runs far off its floor is a defect to explain, not a fact
to accept.

This file is the plan and the working guide. The case table below says which
cases exist; a case marked planned does not exist yet. When this file and the
code disagree, the code is right and this file needs fixing.

## Rules carried over from the inference ladder

The inference README's "ramp contract" holds here unchanged:

- Every case takes `n` first, does `n` units of work, and prints the same
  stdout for every `n`.
- Further operands stay fixed for a ramp; the header's `args` give their
  defaults and `scripta/corpus-ramp --extra` replaces them.
- Output: `unit <name>`, then `bytes_per_unit` and `flops_per_unit` where
  known, then integer checksums.
- The oracle is the case's `+++ text stdout` section. Exact results come from
  an independent `reference.py`, never from a Faber run.
- Clean-room rungs live under `training/clean-room/` and import nothing beyond
  Norma. All 25 non-clean-room training workloads import their device kernels
  from `gradus:*` via `--library-home "$LIBRARY_HOME"` (minimum compatible
  `gradus` commit: `342f1679` across Waves 3, 4A, and 4B:
  `attention-forward-lane`, `attention-backward-hand`, `swiglu-backward-hand`,
  `cross-entropy-hand`, `sgd-layer-lane`, `adamw-layer-lane`, `grad-clip-lane`,
  `lora-frozen-base-hand`, `lora-train-step-hand`, `rmsnorm-backward-hand`,
  `rope-backward-hand`, `softmax-backward-hand`, `embedding-backward-hand`,
  `bf16-native-adamw`, `lora-train-step-ad`, `train-layer-hand`,
  `train-step-hand`, `train-layer-ad`, `train-step-ad`, `muon-layer-lane`,
  `chunked-ce-distill-hand`, `qat-ste-linear-hand`, `moe-routed-backward-hand`,
  `mhc-residual-backward-hand`, and `looped-layer-backward-hand`).
- Weights and inputs come from closed-form patterns or are generated on the
  device. No model files.
- Cases run with no interpreter fallback: `faber run` refuses any landing on
  the interpreter (`ENGINE001`/`ENGINE002`). A case that would land there is a
  defect.
- No case is ever resized to fit a time limit. A faster implementation
  reaches a larger `n`.

Two rules are new for training:

- **A unit never feeds the next.** A real training step changes the weights,
  so `n` chained steps would print different output for each `n`. Every unit
  starts from the same parameters and writes its results (updated weights,
  moments, gradients) to separate buffers. The bytes read and written are the
  same as an in-place step.
- **A case that cannot be written is a finding.** If the compiler refuses a
  form, the case records the diagnostic in its header and in the findings
  section below, and its twin lands without it.

## Two versions of every case

Every step is written twice, as a pair of sibling cases. The time between
the twins is the cost of the higher-level form alone.

- **Gradient steps: `<step>-ad` and `<step>-hand`.**
  - `-ad` writes the forward pass with `@ radix { lane = "air" }` and
    `@ radix backward "<name>"`, and times the compiler's generated backward
    companion.
  - `-hand` writes the backward kernels directly, in the clearest fast
    Faber the case author can find.
  - A slow `-hand` points at the compiler or a backend. A fast `-hand` with a
    slow `-ad` points at the AD transform.
  - If the AD transform only differentiates scalar results, `-ad` wraps the
    step as the scalar loss `sum(step(x) ⊙ g)` with a fixed upstream gradient
    `g`. Its gradient is exactly the step's backward with upstream `g`, so
    both twins print the same output.
  - The unit is one backward: inputs and upstream gradient in, gradients out.
    Each twin recomputes whatever forward values it needs inside the unit.
- **Steps with no gradient (forward products, optimizers, clipping):
  `<step>-expr` and `<step>-lane`.**
  - `-expr` uses the whole-tensor language form: `·` and `⇇ ·`, tensor
    arithmetic, `.softmax()`, `reduce`.
  - `-lane` is a hand-written lane kernel doing the same work.
  - This is the same split as the inference ladder's glyph and `-lane`
    twins.

## Shapes

The cases use SmolLM2-360M layer shapes, the same model as the inference
ladder, so costs line up with the decode rungs:

- hidden width 960, 15 query heads and 5 KV heads of width 64;
- feed-forward width 2560, 32 layers, vocabulary 49,152;
- tied embedding and output head (one [49152, 960] table).

Per layer that is 9,830,400 projection weights (39.3 MB in f32). The whole
model is about 362 M parameters.

Training works on many tokens at once. Each case fixes the sequence length
as a constant, `const size T = 256`. It cannot be an operand: corpus-ramp
checks every run against the one oracle in the header, and exact checksums
change with `T`. To time another length, change the constant and regenerate
the oracle with the case's `reference.py <T>`. A batch is one sequence; batch
and sequence are the same axis for every step except attention.

At `T = 256` one full training step is about 0.58 TFLOP:

- one layer's projections: 5.03 GFLOP forward, 10.07 GFLOP backward;
- the output head: 24.2 GFLOP forward, 48.3 GFLOP backward;
- attention: about 0.75 GFLOP per layer, forward and backward together.

## Floors

Decode is bound by memory bandwidth. Training is mostly bound by compute.
Each case names its floor:

- **compute**: matrix products. The harness reports GFLOP/s from
  `flops_per_unit`.
- **bandwidth**: element-wise steps, optimizers, row operations. The harness
  reports GB/s from `bytes_per_unit`.
- **launch latency**: steps that chain small dependent launches.

## Oracles

- **Matrix products**: small dyadic inputs (as in `gemv-layer`), so every
  result is exact in f32 under any summation order. `reference.py` computes
  the integer checksums.
- **Inexact steps** (exp, log, reciprocal square root): the case recomputes
  its result on the host in f64 after the timed units, and prints how many
  elements miss the tolerance. Each case states its tolerance and why in its
  header. Gradus's numeric-policy row, abs ≤ 1e-4 + 1e-4 × abs(ref), is too
  loose for gradients: a cross-entropy gradient entry is about 1e-7, so an
  all-zero gradient would pass it. Scale the absolute term to the values
  checked (`cross-entropy-hand` uses 1e-9 + 1e-4 × abs(ref)).
- **Host checks read device tensors slowly**, about 0.2 µs per element read.
  Flatten a tensor into a list before walking it, or check a fixed sample of
  rows; the case says which.
- **Composite steps** (`train-layer`, `train-step`): recomputing a whole step
  in f64 on the host is too slow. They check three things instead: the loss
  against an f64 host recompute at the tolerance; the gradient against a
  central-difference estimate along a fixed direction `v`, `(L(θ + εv) −
  L(θ − εv)) / 2ε ≈ ∇L · v`, which needs only two extra forward passes;
  and the `-ad` and `-hand` twins against each other. The exact tolerance for
  the directional check is settled when the first composite case is built.

## Cases

Status is `planned` until the case lands. A `-ad` case that lands but cannot
run on a device is `blocked`; see the findings. Bytes and FLOPs are at
`T = 256`.

### Phase 1: products, optimizers, loss

| Case pair | Step | Unit | Floor | Status (2026-11-28) |
| --- | --- | --- | --- | --- |
| [`gemm-layer-expr`](clean-room/gemm-layer-expr/main.fab) / [`-lane`](clean-room/gemm-layer-lane/main.fab) | one layer's seven projections forward over `T` tokens: q, o [960→960], k, v [960→320], gate, up [960→2560], down [2560→960] | one layer, 5.03 GFLOP | compute | passes (`clif-jit` + Metal) |
| [`gemm-layer-reduce`](clean-room/gemm-layer-reduce/main.fab) | the same seven projections as lane kernels whose dot product is `reduce via sum from 0 ‥ K let k { … }` (a third form beside `-expr` and `-lane`) | one layer, 5.03 GFLOP | compute | passes (`clif-jit` + Metal) |
| [`gemm-layer-backward-ad`](clean-room/gemm-layer-backward-ad/main.fab) / [`-hand`](clean-room/gemm-layer-backward-hand/main.fab) | both gradients of the same seven projections: `dX = dY · Wᵀ` and `dW = Xᵀ · dY` | one layer, 10.07 GFLOP | compute | passes (`clif-jit` + Metal) |
| [`sgd-layer-expr`](clean-room/sgd-layer-expr/main.fab) / [`-lane`](sgd-layer-lane/main.fab) | `p' = p − lr · g` over one layer's 9.83 M weights | one layer, 118 MB | bandwidth | passes (`clif-jit` + Metal) |
| [`adamw-layer-expr`](clean-room/adamw-layer-expr/main.fab) / [`-lane`](adamw-layer-lane/main.fab) | AdamW over one layer's weights: read p, g, m, v; write p, m, v | one layer, 275 MB | bandwidth | passes (`clif-jit` + Metal) |
| [`grad-clip-expr`](clean-room/grad-clip-expr/main.fab) / [`-lane`](grad-clip-lane/main.fab) | global L2 norm over one layer's gradients, then scale them when the norm passes a limit | one layer, about 118 MB, two dependent phases | bandwidth plus launch latency | passes (`clif-jit` + Metal) |
| [`cross-entropy-ad`](clean-room/cross-entropy-ad/main.fab) / [`-hand`](cross-entropy-hand/main.fab) | softmax, loss and logit gradient for `T` rows of 49,152 logits | one loss, about 100 MB | bandwidth | `-hand` passes (`clif-jit` + Metal); `-ad` checks + unit-tests pass, device refused on CPU & Metal (`#3086`) |

### Phase 2: layer pieces

| Case pair | Step | Unit | Floor | Status (2026-11-28) |
| --- | --- | --- | --- | --- |
| [`softmax-wide-expr`](clean-room/softmax-wide-expr/main.fab) / [`-lane`](clean-room/softmax-wide-lane/main.fab) | forward row softmax at [256, 49152], the vocabulary width (added to measure a suspected row-body defect) | one softmax, 100.7 MB | bandwidth | passes (`clif-jit` + Metal) |
| [`softmax-backward-ad`](clean-room/softmax-backward-ad/main.fab) / [`-hand`](softmax-backward-hand/main.fab) | causal attention softmax backward, 15 heads of `T × T` rows: `dx = y ⊙ (dy − sum(dy ⊙ y))` | one layer's softmax | bandwidth | passes (`clif-jit` + Metal) |
| [`rmsnorm-backward-ad`](clean-room/rmsnorm-backward-ad/main.fab) / [`-hand`](rmsnorm-backward-hand/main.fab) | `dx` per row and `dγ` summed over `T` rows (a column reduction) | one norm | bandwidth | passes (`clif-jit` + Metal) |
| [`swiglu-backward-ad`](clean-room/swiglu-backward-ad/main.fab) / [`-hand`](swiglu-backward-hand/main.fab) | gate and up gradients over `T × 2560` | one layer's activation | bandwidth | passes (`clif-jit` + Metal) |
| [`rope-backward-ad`](clean-room/rope-backward-ad/main.fab) / [`-hand`](rope-backward-hand/main.fab) | the inverse rotation on q and k gradients | one layer's q and k | bandwidth | passes (`clif-jit` + Metal; `-ad` through a permutation product, see findings) |
| [`embedding-backward-ad`](clean-room/embedding-backward-ad/main.fab) / [`-hand`](embedding-backward-hand/main.fab) | add `T` gradient rows into the [49152, 960] table by token id, with repeated ids | one batch, 190.7 MB (zeroing the table dominates) | bandwidth | passes (`clif-jit` + Metal; `-ad` through a one-hot product) |
| [`attention-forward-expr`](clean-room/attention-forward-expr/main.fab) / [`-lane`](attention-forward-lane/main.fab) | causal grouped-query attention forward over `T` tokens: `S = Q·Kᵀ/8`, causal mask, row softmax, `O = P·V`, 15 query heads over 5 KV heads of width 64 | one layer's attention, 126.3 MFLOP (causal half), 2.6 MB compulsory | compute plus bandwidth | passes (`clif-jit` + Metal) |
| [`attention-backward-ad`](clean-room/attention-backward-ad/main.fab) / [`-hand`](attention-backward-hand/main.fab) | causal grouped-query attention backward: dQ, dK, dV from Q, K, V and dO, 15 query heads over 5 KV heads | one layer's attention, 315.8 MFLOP (5 causal products), 4.3 MB compulsory | compute plus bandwidth | passes (`clif-jit` + Metal) |

### Mixed precision

| Case / pair | Step | Unit | Floor | Status (2026-11-28) |
| --- | --- | --- | --- | --- |
| [`gemm-layer-bf16-expr`](clean-room/gemm-layer-bf16-expr/main.fab) / [`-lane`](clean-room/gemm-layer-bf16-lane/main.fab) | the seven projections with X, W and Y in bf16 (two per u32 word) and f32 accumulation; `-expr` unpacks, runs `⇇ ·`, packs, `-lane` is one fused lane kernel | one layer, 5.03 GFLOP, 28.3 MB of bf16 | compute | passes (`clif-jit` + Metal; 32-bit `b32`/`u32` bit-packed form) |
| [`adamw-layer-mixed-expr`](clean-room/adamw-layer-mixed-expr/main.fab) / [`-lane`](clean-room/adamw-layer-mixed-lane/main.fab) | AdamW with f32 master p, m, v and a bf16 gradient: writes f32 p', m', v' and a bf16 copy of p' | one layer, 275 MB | bandwidth | passes (`clif-jit` + Metal; 32-bit `b32`/`u32` bit-packed form) |
| [`bf16-native-gemm`](clean-room/bf16-native-gemm/main.fab) | native `tensor<bf16>` forward GEMM (`bf16 × bf16 → bf16` via `⇇ ·`) over one layer's seven projections | one layer, 5.03 GFLOP, 28.3 MB of bf16 | compute | passes (`clif-jit` + Metal) |
| [`bf16-native-adamw`](bf16-native-adamw/main.fab) | native mixed-precision AdamW with f32 master p, m, v, native `tensor<bf16>` gradient, and native `tensor<bf16>` updated weight copy | one layer, 275 MB | bandwidth | passes (`clif-jit` + Metal) |

Real training stores weights and activations in bf16 and keeps f32 master
weights and accumulation. The original `gemm-layer-bf16-*` and
`adamw-layer-mixed-*` cases (2026-11-10) hold bf16 as 32-bit `b32`/`u32` bit
patterns; `bf16-native-gemm` and `bf16-native-adamw` exercise native
`tensor<bf16>` matmul and lane widening/narrowing on CPU and Metal (wide bf16
GEMM staging remains tracked in `#2302`/`#2303`).

### Phase 3: whole steps

| Case pair | Step | Unit | Floor | Status (2026-11-28) |
| --- | --- | --- | --- | --- |
| [`train-layer-ad`](train-layer-ad/main.fab) / [`-hand`](train-layer-hand/main.fab) | one complete SmolLM2-ratio decoder layer forward, backward and out-of-place AdamW update (`T = 16, D = 96, 6 Q / 2 KV heads of 16, F = 256`) | one layer step, 9.62 MFLOP | compute | passes (`clif-jit` + Metal) |
| [`train-step-ad`](train-step-ad/main.fab) / [`-hand`](train-step-hand/main.fab) | end-to-end `L = 2` LM step: embedding, 2 decoder layers, final RMSNorm, tied head, masked CE, backward with tied-weight grad accumulation, L2 clip, AdamW (`T = 16, V = 128, D = 48, 3 Q / 1 KV heads of 16, F = 128`) | one 2-layer LM step, 5.49 MFLOP | compute | passes (`clif-jit` + Metal) |

`train-layer` and `train-step` use scaled SmolLM2-ratio dimensions so each
step fits cleanly inside the ramp budget and can be verified by central finite
differences on the host; raise the constants as the composite path scales up.

### Phase 4: adapters, quantization, MoE, hybrid optimizers and device records

| Case pair | Step | Unit | Floor | Status (2026-11-28) |
| --- | --- | --- | --- | --- |
| [`chunked-ce-distill-ad`](clean-room/chunked-ce-distill-ad/main.fab) / [`-hand`](chunked-ce-distill-hand/main.fab) | token-chunked masked CE + KL distillation loss and `(dH, dW_lm_head)` without materializing full `[T, V]` logits (`T = 64` in 4 chunks of 16, `D = 32, V = 512`) | one chunked loss + backward | compute plus bandwidth | passes (`clif-jit` + Metal) |
| [`lora-frozen-base-ad`](clean-room/lora-frozen-base-ad/main.fab) / [`-hand`](lora-frozen-base-hand/main.fab) | frozen-base LoRA backward over `[256, 960] × [960, 2560]` with rank-16 adapters (zero `dW_base` work in `-hand`) | one LoRA backward, 1.324 GFLOP, 14.9 MB | compute | passes (`clif-jit` + Metal) |
| [`lora-train-step-ad`](lora-train-step-ad/main.fab) / [`-hand`](lora-train-step-hand/main.fab) | end-to-end 2-layer frozen-base LoRA SFT step across 2 asymmetric prompt-masked microbatches (`6 + 4 = 10` valid tokens, `T = 16, D = 64, F = 160, R = 8, V = 128`, 10,752 trainable params), valid-token-weighted grad accumulation, L2 clip, adapter-only AdamW | one 2-microbatch LoRA SFT step, 9.60 MFLOP | compute | passes (`clif-jit` + Metal) |
| [`qat-ste-linear-ad`](clean-room/qat-ste-linear-ad/main.fab) / [`-hand`](qat-ste-linear-hand/main.fab) | QAT linear backward with group-16 symmetric 4-bit clipped STE over `[256, 960] × [960, 2560]` | one QAT/STE backward, 2.519 GFLOP, 24.2 MB | compute | passes (`clif-jit` + Metal) |
| [`moe-routed-backward-ad`](clean-room/moe-routed-backward-ad/main.fab) / [`-hand`](moe-routed-backward-hand/main.fab) | sigmoid-gated top-2 routed MoE forward + backward with loss-free load-balancing bias update (`T = 128, D = 256, E = 16, F = 256`) | one MoE backward, 305.1 MFLOP, 25.6 MB | compute plus bandwidth | passes (`clif-jit` + Metal) |
| [`mhc-residual-backward-ad`](clean-room/mhc-residual-backward-ad/main.fab) / [`-hand`](mhc-residual-backward-hand/main.fab) | 4-stream Manifold-Constrained Hyper-Connections residual mixing backward with 8 unrolled Sinkhorn-Knopp iterations over `[256, 4, 512]` | one mHC backward, 6.29 MB | bandwidth | passes (`clif-jit` + Metal) |
| [`muon-layer-expr`](clean-room/muon-layer-expr/main.fab) / [`-lane`](muon-layer-lane/main.fab) | hybrid optimizer step over a scaled layer: Muon (5-step Newton-Schulz orthogonalization) for 7 2D projections + AdamW for 2 1D norms | one hybrid layer update, 58.3 MFLOP, 741 KB | compute plus launch latency | passes (`clif-jit` + Metal) |
| [`looped-layer-backward-ad`](clean-room/looped-layer-backward-ad/main.fab) / [`-hand`](looped-layer-backward-hand/main.fab) | 3-pass shared-weight looped core with depthwise AttnRes and cross-pass tanh controller, accumulating shared `dW` across all 3 passes (`[16, 32]`) | one 3-pass looped backward, 1.85 MFLOP | compute plus launch latency | passes (`clif-jit` + Metal) |
| [`record-step-device-ad`](clean-room/record-step-device-ad/main.fab) / [`-hand`](clean-room/record-step-device-hand/main.fab) | device-resident 2-layer MLP forward, backward and AdamW (`[16, 32] → [16, 64] → [16, 32]`) using record-shaped AD and flattened class parameter bundles | one 2-layer MLP step | launch latency | passes (`clif-jit` + Metal) |

### Compiler regressions and AD contracts (non-ramp)

These three cases live in `training/` for `faber corpus` coverage and
are skipped automatically by `scripta/corpus-ramp` (they either take no `n`
argument or carry a `diagnostics` reject oracle):

- [`gelu-loss-primal`](clean-room/gelu-loss-primal/main.fab): checks that a scalar GELU
  loss with a generated backward companion still runs its primal on `clif-jit`
  and Metal; the companion is deliberately not called (passes on `clif-jit` +
  Metal).
- [`record-gradient-ad`](clean-room/record-gradient-ad/main.fab): checks a record-shaped
  backward companion over a nested tensor record, a tensor and an integer step
  on the host/CPU route (passes on `clif-jit`; host-side `fn`, so also passes
  under `--device metal`).
- [`record-gradient-sparse-ad`](clean-room/record-gradient-sparse-ad/main.fab): designed
  reject (`PKG001:record_gradient_sparse_unsettled`) for a sparse leaf inside a
  record gradient parameter.

## Gaps these cases are meant to expose

These are hypotheses until a case measures them. Each names the case that
answers it.

- **Matrix × matrix on Metal.** The decode work tuned the GEMV body. Whether
  a tiled GEMM body exists, and how fast it is, is unknown.
  `gemm-layer-expr` answers it first.
- **Transposed products.** `dY · Wᵀ` and `Xᵀ · dY` read a matrix against its
  stored layout. `gemm-layer-backward-hand` shows whether the compiler picks
  a good body for them or pays for a copy.
- **Whether AD output gets the fast bodies.** The generated companions may
  not reach the row-statistics bodies (`emit/row_stats.rs`), the GEMV/GEMM
  bodies or grouped reductions. Every `-ad` / `-hand` pair measures this.
- **Saved forward values.** Whether the backward recomputes forward values or
  reads them back, and how many launches either costs.
- **Column reductions.** `dγ` in `rmsnorm-backward` sums down the `T` axis,
  the other direction from the row work on the inference side.
- **Scatter-add.** `embedding-backward` is a grouped reduction by token id
  into a large table. The grouped device path was built for small bucket
  counts.
- **Wide rows.** `cross-entropy` runs softmax over 49,152-wide rows, wider
  than anything in decode.
- **Optimizer launch shape.** Whether AdamW over many separate tensors pays
  one launch per tensor, and what fusing them would save.

## Order of work

1. **Phase 1.** Done (`grad-clip` landed). `corpus-ramp` takes
   `--peak-gflops`, and `scripta/training-ceiling` gives the MLX ceiling. Only
   `cross-entropy-ad` remains refused on CPU and Metal (`#3086`).
2. **Phase 2.** Done (`attention-backward-ad` / `-hand` landed). All Phase 2
   cases pass on both `clif-jit` (CPU) and Metal (`--device metal`).
   Mixed precision includes both the original 32-bit `b32`/`u32` bit-packed
   cases and the native `tensor<bf16>` cases (`bf16-native-gemm`,
   `bf16-native-adamw`), all passing on CPU and Metal.
3. **Phase 3.** Done (`train-layer-ad` / `-hand` and `train-step-ad` / `-hand`
   landed at scaled SmolLM2-ratio shapes, passing on CPU and Metal).
4. **Phase 4.** Done (chunked CE + KL distillation, LoRA, QAT/STE, routed MoE,
   mHC residual, hybrid Muon+AdamW, 3-pass looped layer, and device-resident
   record step, all passing on CPU and Metal).

Compiler changes the cases point at go in the candidate list below. None is
admitted work; each needs an operator decision before it starts.

## Running

```bash
LIBRARY_HOME=/path/to/gradus-parent # absolute path to the parent directory of a compatible gradus checkout
cargo build --release -p faber
PATH=/opt/homebrew/bin:$PATH scripta/corpus-ramp --suite training --library-home "$LIBRARY_HOME" --json /tmp/training-ramp.json
scripta/corpus-ramp --suite training --library-home "$LIBRARY_HOME" --case gemm-layer-expr --repeat 3
PATH=/opt/homebrew/bin:$PATH scripta/training-ceiling --compare /tmp/training-ramp.json
```

Set `LIBRARY_HOME` to the absolute path of the parent directory containing a
compatible `gradus` checkout so migrated training cases resolve `gradus:*`
imports.

`scripta/corpus-ramp` automatically skips non-ramp suite members (reject
oracles with `diagnostics` and fixed regression cases with empty `[case].args`),
classifies named device capability refusals (`PKG001:E_DEVICE_UNSUPPORTED*`,
exit 69) as `refused` rather than errors, and keeps interpreter-fallback
refusals (`ENGINE001`/`ENGINE002`) as errors.

Measure on a quiet host on AC power, with Low Power Mode off (`pmset -g`
shows `powermode 0` or `2`). Both scripts record the power state at the start
and the end (ignoring battery charge percentage drift while the power source
and power mode stay constant). On battery the laptop runs 2 to 2.5 times
slower, so battery numbers compare only with battery numbers.

The same cases are an ordinary corpus suite for correctness at their small
header `args`:

```bash
LIBRARY_HOME=/path/to/gradus-parent # absolute path to the parent directory of a compatible gradus checkout
target/release/faber corpus training --target clif-jit --library-home "$LIBRARY_HOME"
target/release/faber corpus training --target clif-jit --device metal --library-home "$LIBRARY_HOME"
```

Where `LIBRARY_HOME` is the absolute path to the parent directory of a
compatible `gradus` checkout (minimum commit listed in Rules above). Both
commands check all 58 cases (`56 passed, 2 refused (1 designed, 1 never),
failed: 0`).

## The production ceiling

A Faber number alone does not say whether it is good. `scripta/training-ceiling`
does each case's unit of work in MLX, Apple's production array framework, on
the same GPU at the same shapes, and with `--compare` prints Faber time over
MLX time beside each case:

- **about 1**: production speed;
- **2 to 3**: a real gap worth a candidate change;
- **far above 3**: unoptimized;
- **below 1**: check the case before believing it. The Faber case may do
  less work than the MLX one (a hand-fused kernel against a generic gradient),
  or keep its working set in cache by reusing output buffers that MLX
  allocates fresh.

Two device rows give the hardware context: a 4096 square f32 GEMM (the
compute ceiling MLX reaches) and a 256 MB element-wise pass (the bandwidth
ceiling). Both MLX's GEMM and the MIR emitter's `·` body (deleted with that emitter)
used Apple's SIMD-group matrix multiply; they differ in tile size and launch
scheduling (see the `·` body finding).

## Findings

Each entry has a date, the device and the case. Timings are recorded only
from AC power; refusals do not depend on power and are recorded as found.

### 2026-11-28, Apple M5 Max, CPU (`clif-jit`) & Metal: live-tree baseline audit

Full correctness audit of all 34 cases in `training/` at `c170ca98be`
(`faber corpus training --target clif-jit` and
`faber run --device metal ... -- 1`, plus `-- 2` on edited cases to verify
`n`-invariance; no new timings recorded here):

- **32 / 34 cases pass on both `clif-jit` (CPU) and Metal (`--device metal`)**
  with 0 failures (`corpus clif-jit summary: 34 case(s): 32 passed, 2 refused
  (1 designed, 0 not-yet, 1 never), failed: 0 [pass]`):
  - All previously blocked AD backward cases (`gemm-layer-backward-ad`,
    `rmsnorm-backward-ad`, `softmax-backward-ad`, `swiglu-backward-ad`) now
    pass on both `clif-jit` and Metal.
  - `attention-forward-expr` now passes on both `clif-jit` (no longer faults on
    the CPU transpose output) and Metal.
  - `attention-forward-lane` and `cross-entropy-hand` required explicit
    widening (`(g ↦ i32)`, `(t ↦ i32)`) where `at [...]` coordinate binders now
    carry ranged types `trapping<i32, 0 ‥ E>` and arithmetic multiplied by a
    literal outside `0 ‥ E`; both pass on `clif-jit` and Metal.
  - All four mixed-precision cases (`gemm-layer-bf16-expr`,
    `gemm-layer-bf16-lane`, `adamw-layer-mixed-expr`, `adamw-layer-mixed-lane`)
    were updated from bare `int` (`SEM008:nucleum_int_not_allowed`) to 32-bit
    `b32`/`u32` bit-packing helpers (avoiding `wide-integer-carrier (i64 add)`
    refusals) and now pass on both `clif-jit` (CPU) and Metal. Separate probes
    confirmed native `tensor<bf16>` matmul and lane widening/narrowing also run
    on CPU and Metal now (wide bf16 GEMM staging remains tracked in `#2302` /
    `#2303`).
- **1 / 34 designed reject**: `record-gradient-sparse-ad`
  (`PKG001:record_gradient_sparse_unsettled`).
- **1 / 34 device refusal**: `cross-entropy-ad` (`#3086`). After updating
  `fill_onehot` for ranged coordinate `t`, it checks cleanly (0 warnings) and
  passes its `+++ faber test`, but fails device lowering on both CPU and Metal
  with `PKG001:E_DEVICE_UNSUPPORTED`:
  `kernel k7 cannot launch [on cpu, which launches only] through KIR: a row
  operation inside a larger kernel body (source function loss_backward)`
  (`crates/radix-kir-lower/src/recipes.rs:1096`). Calling primal `loss` alone
  also still fails with `collection op TensorCruxEntropia has no kernel plan
  (no recipe and not an elementwise transform)`.

### 2026-11-09, Apple M5 Max, Metal: refusals

- **No `-ad` case could run without an interpreter landing** (fixed the same day: the
  host now passes the unit residual and takes the gradient tuple back). Every backward companion
  takes a void residual, `(primal params…, residual, upstream)`, and the host
  passes `nil()`. The clif-jit host's `device_call`
  (`crates/radix-mir-clif/src/lower/calls.rs`) accepts only int, float, bool,
  tensor and record arguments, so it declines the whole host half:
  `clif-jit declined the host half of this kernel program: device call
  argument representation`. The existing AD packages
  (`the compiler AD fixtures`, `the compiler kernel-generic-backward fixture`)
  give the same `ENGINE001`; their hardware tests run `main` on the
  interpreter. Calling the companion from inside a kernel is refused too
  (`kernel … has no device kernel`). This blocks every `-ad` / `-hand`
  comparison in the ladder. The `-ad` cases were verified correct on the
  since-retired sequential runner, which is no longer run.
- **AD of cross-entropy has no device route**, apart from the host block:
  `MIR-to-Metal unsupported: kernel runtime call
  Collection(TensorCruxEntropia)`. Row reductions (`.sum(axis n)`) are outside
  the AIR subset (`SEM059 reducta_expression_unsupported`), so targets must be
  a one-hot [T, V] tensor, which adds 100 MB of traffic per unit. A literal
  scalar in the derivative path is refused (`reverse_ad_unsupported_binding`).
  A chain of inferred `let _` bindings reports
  `axis_reduction_rank_unsupported` instead of the real `SEM059`.
- **A kernel with two whole-tensor `⇇` outputs is refused on Metal**: `device
  function body stores to more than one output parameter in subchain 0 of 1
  and cannot decompose (a subchain kernel has one output parameter)`.
  `adamw-layer-expr` needs 21 launches per layer where `-lane` needs 7.
- **Scalar × scalar inside a whole-tensor statement fails in Metal
  emission**: `pn ⇇ p * (1.0 - lr * wd) - …` gives `MIR-to-Metal unsupported:
  unassigned kernel place`. The cases pass `1 − lr·wd` from the host.
- **A transpose inside a product is refused**: `dx ⇇ dy · w.transpose()` gives
  `ABI synthesis failed: recipe operand must reference a tensor local`. Binding
  the transpose to a local first works.
- **Nested range clauses are refused**: `for range a, range b let r, c` gives
  `SEM008 itera_nested_clause_unsupported`.
- **A lane kernel refuses `↦ i32` from `int`** ("lane kernel conversion other
  than a 32/64-bit number to f32 or an integer widening"); storing the
  expression into an `i32` cell works.
- **Decline messages are cut at 240 characters** (`MAX_DETAIL_CHARS` in
  `crates/faber/src/engine_route.rs`), which hides the cause of nested
  declines.
- **Plain Faber cannot write a fast GEMM.** A lane kernel has no threadgroup
  memory, barriers or matrix intrinsics, so the hand twins of the product
  cases are a lane per output with a serial dot.

### 2026-11-09, Apple M5 Max, Metal: phase 2 refusals

With the host fixed, the `-ad` cases stop one layer lower, in device
lowering. Each was verified correct on the since-retired sequential runner,
which is no longer run.

- **`gemm-layer-backward-ad`, `rmsnorm-backward-ad`**: `kernel … : no producer
  for buffer input_N in the unit sequence`. The companion's device program
  reads a buffer no earlier unit writes.
- **`softmax-backward-ad`**: `geometry_plan_not_covered: [("plan",
  "AxisReduction")]`; `crates/radix-mir/src/device_program/launch_geometry.rs`
  has no launch geometry for that plan. On the clif-jit corpus lane it passes
  code generation and then fails at run time (exit 70), a known red.
- **`swiglu-backward-ad`**, and any companion of a purely element-wise
  forward (`g + u`, `g ⊙ u`, `g.silu() ⊙ u`, `(g ⊙ g).sum()`): `kernel call is
  missing a tensor argument for a read resource`, with no code or span. A
  forward with a product in it runs. On the clif-jit corpus lane it fails at
  run time (`ENGINE002 … kernel body runtime call`), a known red.
- **`cross-entropy-ad`**: `kernel runtime call Collection(TensorCruxEntropia)`,
  unchanged.
- **AD has no reshape or gather on the device.** `TensorReshape` has no kernel
  plan, so `rope-backward-ad` rotates through a block-diagonal [960, 960]
  permutation product (15 times the work the reshape form needs). AIR gather
  takes only a literal id array, and runtime `↦` is outside the AIR subset, so
  `embedding-backward-ad` is a one-hot [256, 49152] product.
- **The unused gradient is not eliminated.** `embedding-backward-ad` computes
  the one-hot's gradient it never reads, about 13 of its 18.6 ms.
- **Reductions inside kernels:**
  - two `reduce via sum` in one kernel are declined ("a second top-level
    thread lane loop needs a whole-grid launch split");
  - `ScalarMath(Sqrt)` on a reduced scalar has no kernel plan, so the
    whole-tensor grad-clip returns to the host for the scale;
  - `o ⇇ a.sum(axis 1)` into a kernel's output is `SEM010
    incompatible_tensor_index`;
  - a grouped reduction caps at about 4.19 M buckets (1024 partial slots per
    bucket overflow `u32`), so a 47 M-bucket embedding scatter is refused and
    a 3.9 M-bucket block takes 393 ms;
  - host `(a ⊙ a).sum()` and `a.norm()` on device tensors are declined by the
    JIT host (`runtime call Collection(TensorMul)`).
- **Lane kernels:** a lane may write only its own coordinate (`SEM010
  write_not_own_coordinate`), and atomics are `i32`/`u32` only, so a scatter
  must be written as a gather. A computed index or a flat walk `g[[i / C, i %
  C]]` fails the integer-range proof (`SEM008 nucleum_wide_intermediate`,
  `nucleum_extent_unproven`). A nested `for from` in a lane kernel fails in
  Metal emission.
- **Smaller ones:** rank-3 `.softmax()` runs over its last axis on the device
  (the leading axes are batches of rows); host `reshape` on a device
  tensor is declined by the JIT host; `const size T` in a `let` type inside an
  AIR kernel is `path outside local AIR value scope`; a bare `main { }` in an
  AIR-lane file fails `faber check` (`TARGETLANE001`).

### 2026-11-09, Apple M5 Max, Metal, AC power (powermode 2): first timings

`scripta/corpus-ramp` then `scripta/training-ceiling --compare`, back to back.
Every ramp was straight. MLX's device rows: a 4096 square f32 GEMM at
12,230 GFLOP/s, a 256 MB element-wise pass at 537 GB/s.

| Faber case | Faber ms | Rate | MLX ms | Faber / MLX |
| --- | --- | --- | --- | --- |
| `gemm-layer-expr` | 1.240 | 4,059 GFLOP/s | 0.555 (9,068 GFLOP/s) | 2.23 |
| `gemm-layer-lane` | 3.505 | 1,436 GFLOP/s | 0.555 | 6.31 |
| `gemm-layer-backward-hand` | 2.773 | 3,630 GFLOP/s | 1.011 (9,955 GFLOP/s) | 2.74 |
| `sgd-layer-expr` | 0.238 | 497 GB/s (91%) | 0.225 | 1.06 |
| `sgd-layer-lane` | 0.241 | 489 GB/s (90%) | 0.225 | 1.07 |
| `adamw-layer-expr` | 0.615 | 448 GB/s (82%) | 0.686 | 0.90 |
| `adamw-layer-lane` | 0.515 | 535 GB/s (98%) | 0.686 | 0.75 |
| `cross-entropy-hand` | 0.234 | 430 GB/s (79%) | 0.703 | 0.33 |

- **Products are 2.2 to 2.7 times off production.** The `·` body reaches
  about 4 TFLOP/s on a layer's shapes; MLX reaches 9 to 10 on the same shapes
  and 12 on a large square. This is the main gap in phase 1.
- **The hand-written lane GEMM is 6.3 times off**, the cost of having no
  tiling in plain Faber.
- **Element-wise optimizer steps run at the bandwidth floor.** SGD in both
  forms and AdamW as a lane kernel run at 90 to 98% of 546 GB/s, level with
  or ahead of MLX. `adamw-layer-expr` is 1.19 times its lane twin: three
  launches per tensor instead of one (the two-output refusal above).
- **The hand cross-entropy runs at 79% of the bandwidth floor.** Its ratio
  below 1 says MLX's generated gradient is not fused (143 GB/s), not that
  Faber beats production; the floor is the honest yardstick here.
- **The battery drift was power, not the cases.** On battery in Low Power
  Mode the same ramps drifted upward and were flagged not straight; on AC
  none were.

### 2026-11-09, Apple M5 Max, Metal, AC power (powermode 2): the `·` body

The Metal `·` body for a matrix × matrix product was rewritten
(`try_emit_simdgroup_matmul_body` in the MIR emitter's matmul body, since
deleted). Three `scripta/corpus-ramp`
samples per case, median with the range; MLX rows from
`scripta/training-ceiling` in the same session (a 4096 square f32 GEMM at
11,836 GFLOP/s in that run).

| Faber case | Before ms | After ms (range) | After rate | MLX ms | Faber / MLX before | after |
| --- | --- | --- | --- | --- | --- | --- |
| `gemm-layer-expr` | 1.211 | 0.625 (0.616-0.692) | 8,051 GFLOP/s | 0.534 | 2.27 | 1.17 |
| `gemm-layer-backward-hand` | 2.792 | 1.263 (1.231-1.443) | 7,973 GFLOP/s | 1.023 | 2.73 | 1.23 |

- **The old body already used SIMD-group matrices; its tile was the
  problem.** Each 64-invocation workgroup computed one 8 × 8 output tile,
  its two simdgroups splitting K, so every multiply-accumulate needed two
  fresh 8 × 8 loads from device memory. The new body gives each workgroup a
  32 × 16 output tile: per K slice of 16 it stages A and B through
  threadgroup memory with `float4` loads, and each simdgroup runs 2 × 2
  matrices of 8 × 8 from the staged tiles. It keeps the recipe's launch
  grid (one 8 × 8 workgroup per 8 × 8 output tile); the workgroups past the
  last 32 × 16 tile return at once. That keeps the launch target-neutral
  (CUDA shares it) and cost 0-4% in a prototype against a dedicated grid.
- **Faber runs launches one after another, MLX overlaps them.** The seven
  forward projections are independent. In an MLX custom-kernel prototype
  the same body did a forward layer in 0.38 ms with launches free to
  overlap and 1.13 ms with each launch made to wait for the last, with a
  64 × 32 tile. Under serial launches a product at T = 256 must fill the GPU
  alone, so the small tile wins: 0.68 ms against 1.13 ms. Part of the
  remaining gap to MLX is this scheduling, not the body.
- **The tile trades large-matrix speed for layer shapes.** On a 4096 square
  the prototype ran 11.5 TFLOP/s with 32 × 16 tiles and 13.6 with 64 × 32
  (MLX 14.3-14.5 in that session). One kernel holding both tiles behind a
  uniform branch was slower than either alone.
- **The backward rung still transposes X on every call.** `grad_w` binds
  `x.transpose()` and the left operand of `·` must be row-major, so each
  `dW` is a transpose launch plus a product.
- GEMV is unchanged (its body is separate): `inference` `gemv-layer`
  0.0498 ms before, 0.0501 ms after; `gemv-token` 3.35 and 2.99 ms (the
  same body; run-to-run spread).
- What did not help, in the prototype: K slices of 32 or 8 instead of 16,
  and 16 × 16 tiles (0.65 ms forward but 8.8 TFLOP/s on a 4096 square).

### 2026-11-09, Apple M5 Max, Metal, AC power (powermode 2): phase 2 timings

`scripta/corpus-ramp` then `scripta/training-ceiling --compare`. Another
session was building and timing on the same machine during this run (the GPU
itself was locked per ramp); re-running the phase 1 cases in the same window
came out up to 1.5 times slower than the first table on four of eight cases,
so read these within about 30% until a quiet re-run. Every ramp below was
straight. MLX's 256 MB pass reached 542 GB/s in the same run.

| Faber case | Faber ms | Rate | MLX ms | Faber / MLX |
| --- | --- | --- | --- | --- |
| `grad-clip-expr` | 0.428 | 275 GB/s (50%) | 0.374 | 1.15 |
| `grad-clip-lane` | 0.256 | 460 GB/s (84%) | 0.374 | 0.69 |
| `softmax-wide-expr` | 14.37 | 7 GB/s (1%) | 0.207 | 69.6 |
| `softmax-wide-lane` | 0.229 | 440 GB/s (81%) | 0.207 | 1.11 |
| `softmax-backward-hand` | 0.0153 | cache-resident | 0.0419 | 0.37 |
| `rmsnorm-backward-hand` | 0.0130 | 228 GB/s (42%) | 0.0081 | 1.60 |
| `swiglu-backward-hand` | 0.0151 | cache-resident | 0.0323 | 0.47 |
| `rope-backward-hand` | 0.0046 | 568 GB/s (104%) | 0.0482 | 0.10 |
| `rope-backward-ad` | 0.441 | 6 GB/s | 0.0482 | 9.15 |
| `embedding-backward-hand` | 0.370 | 515 GB/s (94%) | 0.369 | 1.00 |
| `embedding-backward-ad` | 18.76 | 10 GB/s | 0.369 | 50.8 |

- **`.softmax()` on few, very wide rows is 63 to 70 times the hand form.**
  Confirmed on AC: with fewer than 1024 rows the shared row body
  (`emit_shared_row_passes` in the retired MIR emitter's row-statistics body)
  gives each 128-lane workgroup one slice of a row, and every workgroup folds
  the whole row twice, so a row of `W` costs `W² / 128` loads. Per launch:
  256 × 49152 15.7 ms, 1023 × 49152 56.7 ms, 1024 × 49152 2.9 ms (the per-row
  body). The per-row body itself reaches only 139 to 207 GB/s at 1024 to 2048
  rows.
- **The AD companions that run cost 9 to 51 times production.**
  `rope-backward-ad` pays for the permutation product the missing reshape
  forces; `embedding-backward-ad` pays for the one-hot product and the unused
  one-hot gradient.
- **Hand-written element-wise and row steps run at the floor.** Grad-clip as
  lane kernels, the wide softmax by hand, the embedding gather (zeroing the
  table dominates) and RoPE sit at 81 to 104% of bandwidth.
- **RMSNorm backward is 1.6 times MLX's fused kernel**: five launches (row
  statistics, combine, `dx`, column partials, column combine) at about 0.9 µs
  each, against a 5.4 µs bandwidth floor.
- **Whole-tensor grad-clip is 1.7 times its lane twin**: 21 launches and a
  host round trip per unit for the scale, from the reduction refusals above.
- **Ratios below 1 on the small cases mean MLX's form is weak there, not that
  Faber beats production.** The ceiling batches eight small units per MLX step
  to take out MLX's ~15 µs dispatch; MLX's RoPE row is a generic reshape and
  stack (54 GB/s), not `mx.fast.rope`, and its softmax and SwiGLU gradients
  are generic. The bandwidth floor is the yardstick for those rows.

### 2026-11-09, Apple M5 Max, Metal: fixed-order row folds

In the current baseline, the Metal row statistics (softmax, RMSNorm,
LayerNorm) were folded by one lane serially, in column order, so that a row's
statistics could not change with the launch's workgroup width. In the
per-element body every SIMD group inside a row ran that serial fold over the
whole row, so a row of `W` cost `W² / 32` loads on single lanes:
`softmax-wide-expr` took about 800 ms per call on battery, against 14 ms on AC
before the merge.

The fold order is now fixed independently of the launch
(the retired MIR emitter's row statistics): 128 interleaved partials
(column `j` into partial `j mod 128`, ascending), then a halving tree. A
128-lane workgroup, a SIMD group, or a single invocation can each compute
exactly that order, so the statistics stay bit-identical across launch widths
while the work is shared. A wide row (at least 1024, or any width SIMD groups
cannot divide) is owned by one workgroup, whatever the row count. A maximum is
seeded from the row's first element, as the plans' stable-max law requires.

On battery (powermode 1), one ramp each: `softmax-wide-expr` 0.82 ms per call
against `softmax-wide-lane` 0.54 ms, 1.53 times the hand form (it was 63 to 70
times on AC). The Metal row-op hardware tests, the inference rungs that use
row operations (all four `softmax-decode` forms, `decode-layer`,
`decode-token`, `attention-decode`) and both `softmax-wide` cases match their
oracles.

On AC (2026-11-10, powermode 2 at start and end, three runs per point, idle
GPU):

| Faber case | Faber ms | Rate | Before the fix (AC) | Faber / hand |
| --- | --- | --- | --- | --- |
| `softmax-wide-expr` | 0.415 | 242 GB/s (44%) | 14.37 ms | 1.62 |
| `softmax-wide-lane` | 0.257 | 392 GB/s (72%) | 0.229 ms | 1.00 |

`.softmax()` at [256, 49152] is 35 times faster than before the fix and about
2.0 times MLX's 0.207 ms. The rest of the gap to the hand form is the launch:
the one-workgroup-per-row body still dispatches the full element grid, and
most of those workgroups exit at once. A launch sized to one workgroup per row
would close it; that changes the launch contract across backends, so it is a
separate candidate below.

### 2026-11-10, Apple M5 Max, Metal, AC power (powermode 2): a per-lane product as a range reduction

A lane kernel can now write one output of a product as its math,
`y[[t, c]] ← reduce via sum from 0 ‥ K let k { return x[[t, k]] * w[[k, c]] }`,
instead of a `mut` accumulator and a `for range` loop
(`corpus/reference/concept/reducta-range-*`). A written range is a reduction
source, and the term body may read tensors. When the lane loop is exactly a
product (three distinct rank-2 float tensors, the range walking the shared
extent, a plain product term), device lowering gives it the `·` body.
`gemm-layer-reduce` is the layer's seven projections in this form.

| Faber case | Faber ms | Rate |
| --- | --- | --- |
| `gemm-layer-reduce`, before the product recognition | 4.29 | 1,173 GFLOP/s |
| `gemm-layer-lane` (accumulator loop), same run | 4.39 | 1,146 GFLOP/s |
| `gemm-layer-expr` (`·`), same run | 0.665 | 7,567 GFLOP/s |

With the recognition, on a quiet GPU (sampled every 10 s: busy only during
the ramp; AC, powermode 2 at start and end, three runs per point):

| Faber case | Faber ms | Rate |
| --- | --- | --- |
| `gemm-layer-reduce` | 0.766 | 6,574 GFLOP/s |
| `gemm-layer-expr` | 0.687 | 7,327 GFLOP/s |
| `gemm-layer-lane` | 4.71 | 1,068 GFLOP/s |

The range reduction now runs within about 10% of `·` (0.669 against 0.715 ms
on the last doubling, so near noise), 6.2 times the accumulator loop. A term that is
not exactly a product (a scale, a mask, an offset range) keeps the per-lane
loop at the accumulator loop's speed.

**Option C is not pursued (operator decision, 2026-11-10).** The view form
`y[[t, c]] ← x[[t, ‥]] · w[[‥, c]]` would only be sugar for the reduction
above: the reduction covers every term C covers and more, `y ⇇ x · w` already
covers the whole product, and C adds no speed. Its cost is mostly grammar (a
bare `‥` hole in the parser, eight locale grammars and tree-sitter), and the
bare hole makes a read depend on its receiver. Views come back only if row or
group slicing is needed for its own sake (see the candidate list).

### 2026-11-10, Apple M5 Max, Metal, AC power (powermode 2): attention forward

`scripta/corpus-ramp` then `scripta/training-ceiling`, back to back, ramps
straight. One unit is a layer's causal GQA attention forward at T = 256
(15 query heads over 5 KV heads, width 64); GFLOP/s is on the causal half,
126.3 MFLOP, and bytes are the compulsory 2.62 MB (floor about 10 µs compute,
5 µs bandwidth). MLX uses `mx.fast.scaled_dot_product_attention` with a causal
mask. MLX's 4096 GEMM read 10.7 TFLOP/s in this run (8.4 in an earlier run
while another session used the GPU, when MLX attention read 0.0262 ms).

| Faber case | Faber ms | Rate | MLX ms | Faber / MLX |
| --- | --- | --- | --- | --- |
| `attention-forward-expr` | 0.1098 | 1,151 GFLOP/s (10%) | 0.0182 (6,936 GFLOP/s) | 6.03 |
| `attention-forward-lane` | 0.1033 | 1,223 GFLOP/s (10%) | 0.0182 | 5.68 |

- **Both forms sit 6 times off production and 10 times off the compute
  floor.** The whole-tensor form is 25 launches (5 KV groups × 5), the hand
  form 5 launches; MLX is one fused kernel. Neither fuses the softmax into the
  products, and the hand form does only the causal half of the work.
- **The compiler refuses a row softmax above rank 2** (`geometry_plan_not_covered
  RowSoftmax(batched)`), although the rank-4 batched product `[5,3,T,64]
  · [5,64,T]` runs. The whole-tensor case therefore stacks each KV group's 3
  query heads as 768 rows and runs five rank-2 problems; there is no way to
  slice a group out of a rank-3 or rank-4 tensor.
- **Expr stage cost** (µs per unit over the 5 groups): transpose 11.3, scores
  21.4, scale+mask 10.7, softmax 23.8, context 55.2. `context`
  (`[768,256]·[256,64]`) runs at about 2.3 TFLOP/s on its dense flops against
  5.9 for `scores`.
- **Two silent wrong-output defects on Metal**, both from fusing statements in
  one kernel: `let _ w ← s * 0.125 + m` then `p ⇇ w.softmax()` writes wrong
  values (0.0 at `[767, 255]` where the answer is 0.003796), and a transposed
  local followed by a product (`let _ kt ← k.transpose()`, `s ⇇ q · kt`, rank
  2 or 4) is right alone and wrong when any later launch follows. The reference
  engine is right in both. Fusing more than one statement into a kernel also
  gives `no producer for buffer in the unit sequence` or `stores to more than
  one output parameter`; softmax of an expression gives `operand has no local
  in the subchain body`; `s ⇇ q · kt * 0.125 + m` gives `kernel index
  parameter must be u32`.
- **`kt ⇇ k.transpose()` faults on the CPU device**: `E_DEVICE_KERNEL_FAULT
  … kernel left written argument 1 as a strided view` (also `kt ⇇ kᵀ`;
  `.materialize()` has no kernel plan). `attention-forward-expr` is a known red
  on the clif-jit corpus lane (exit 70); it is checked on Metal.
- **Unproven kernel indexes are a 2 to 3 times cost in lane kernels.** With the
  KV group as `h / 3` computed in the lane, `k[[g, j, d]]` stays bounds-checked
  (WARN033; a `↦ 0 ‥ 5` fix gives SEM008 `nucleum_extent_unproven`): the hand
  form took 193 µs, and 121 µs once the group became a coordinate of the lane
  domain (`scores` 74 to 25, `context` 87 to 64).
- **Partial row statistics are worth 4.5 times** for 3,840 short rows
  (8 lanes per row plus a combine: 6.4 µs against 29 µs for one serial lane
  per row), the same shape as `softmax-wide-lane` and `cross-entropy-hand`.
- **The hand form's long pole is `context`** (245,760 lanes, each serially
  walking up to 256 keys, 64 of 101 µs). Splitting the key range across lanes
  needs a strided or chunked loop that the integer-range proof refuses
  (SEM008 `nucleum_wide_intermediate`, `-137438953472..81919`) or mixes
  `i32` and `int` (SEM011).

### 2026-11-10, Apple M5 Max, Metal, AC power (powermode 2): mixed precision

`gemm-layer-bf16-*` and `adamw-layer-mixed-*` store bf16 as bit patterns, two
per `u32` word (a [R, C] tensor is a u32 [R / 2, C]; round to nearest even
through the `b32` view and integer shifts in kernel helpers), because Faber has
no usable half-precision tensor on Metal. Refusals, each with its form:

- `tensor<bf16> y ⇇ x · w` (bf16 × bf16): `MIR-to-Metal unsupported: matmul
  requires f32 tensors or BF16-left/F32-right tensors`. The admitted form (bf16
  left, f32 right, f32 out), including the corpus's own glyph-gemv-bf16-proof
  shape, run rather than checked, fails in the Metal compiler: `assigning to
  'bfloat' from incompatible type 'float'` at `output[out_idx] = acc;` (the f32
  output buffer is declared bfloat).
- A lane kernel cannot narrow to or widen from bf16: `lane kernel conversion
  other than a 32/64-bit number to f32 or an integer widening`.
- `tensor<f16>` as a kernel parameter: `kernel device view element f16`.
- No whole-tensor narrowing: `b ⇇ a ↦ bf16` is `SEM016
  tensor_to_scalar_unsupported`.
- A host holding a `tensor<bf16>` that a kernel writes: `ENGINE001 … device
  value (tensor)` (the clif-jit host has no dense kind for f16 or bf16).
- A plain `fn` is not callable from a kernel (`SEM008 nucleum_host_call`); bit
  helpers must be `kernel`s.
- The native CPU kernel compiler declines `f32 ↦ b32` (`kernel float-to-int
  without recovery`) and a u32 local built from an int expression then `↦ b32
  ↦ f32` (`store to undeclared slot`), so three of the four cases are refused
  on the clif-jit lane (`ENGINE002`, recorded known-fail pins since
  2026-11-10); they are checked on Metal.
- **The MIR runner does no half-precision rounding except at an explicit
  `↦ bf16`**: `let bf16 p ← u * u` keeps the f32 product, and `y ⇇ (a ⊙ b) + c`
  into a `tensor<bf16>` stores the unrounded value. That is neither
  per-operation nor store-only rounding; the ruling says width applies at the
  store. Metal half-precision math is unreachable, so it is unmeasured.

Timings (three samples each, median; MLX 0.32.4; gemm rows from one window,
adamw rows from a quiet re-run because the first pass ran against unlocked
Metal work):

| Faber case | Faber ms | Rate | MLX ms | Faber / MLX | f32 twin ms |
| --- | --- | --- | --- | --- | --- |
| `gemm-layer-bf16-expr` | 0.790 | 6,374 GFLOP/s | 0.470 | 1.68 | 0.672 |
| `gemm-layer-bf16-lane` | 2.520 | 1,997 GFLOP/s | 0.470 | 5.36 | 4.467 |
| `adamw-layer-mixed-expr` | 0.817 | 337 GB/s counted | 0.534 | 1.53 | 0.639 |
| `adamw-layer-mixed-lane` | 0.565 | 487 GB/s (89%) | 0.534 | 1.06 | 0.503 |

- **MLX gains 18% from bf16 on the layer GEMM, Faber's `·` form loses 17%.**
  MLX goes 0.573 to 0.470 ms. Faber's `·` has no bf16 operand, so each unit
  unpacks X, H and every W to f32 and packs every Y (23 launches).
- **The bf16 lane GEMM is 1.77 times faster than its f32 twin, by register
  reuse.** Each W word serves two output rows. It is still 5.4 times MLX.
- **Mixed AdamW moves the same 28 bytes per weight as f32 AdamW.** The bf16
  gradient saves 2 and the bf16 copy costs 2; MLX shows no change (0.530 and
  0.534 ms). Faber pays for the copy: 1.12 times its f32 twin as a lane kernel
  (a second launch and a re-read of p', since a lane may write only its own
  coordinate), 1.28 times as whole-tensor kernels (35 launches against 21).
- `adamw-layer-mixed-expr` ran 0.82 to 0.95 ms and was not straight in two of
  three runs; its passes touch 52 bytes per weight, more than 546 GB/s allows,
  so the f32 gradient is partly cache-served.

### 2026-11-09: the Faber re-emitter folds named size constants

`faber format` (and the corpus reemit gate, `corpus_reemit_gate_test`) re-emits
a shape extent from the folded type: `const size T = 256` then `tensor<f32,
[T, 960]>` comes back as `tensor<f32, [256, 960]>`. Authored type forms keep only
the folded index (`HirTypeFormArg::Size(IndexId)`), so the name is gone before
emission. In a type annotation only the spelling is lost. In a typed zero
(`tensor<f32, [T, 960]> {}`, `tf32[T, 960] {}`) the extents are an expression,
so the re-emitted program means something else (`CODEGEN006
hir_meaning_diverged`), and fifteen training cases failed the gate. They now
write `empty` against the declared type (and `⊥ empty` for a conversion
fallback), which the grammar defines as the same typed zero; their behavior is
unchanged. The fix belongs in the authored type forms: carry the authored
extent (a named constant or size parameter) beside the folded index, and emit
it.

### 2026-11-29, Apple M5 Max, Metal, AC power (powermode 2): `faber 1.26.0` (`1c13ad768e`) full sweep

`scripta/corpus-ramp --suite training --device metal --limit 5 --peak-gbps 546`
on modernized `proof` `b24351c` using release `faber 1.26.0` (commit
`1c13ad768eee77991d8fc79eba8f8cf188a250bd`), paired with
`scripta/training-ceiling` in the same session (`mlx 0.32.4`;
`device-gemm-4096` 12.081 ms / 11,376.4 GFLOP/s, `device-stream-256mb`
1.022 ms / 525.3 GB/s). Power remained `AC Power, powermode 2` at start and
end of every run. All 50 passing cases matched their oracles; every passing
ramp was straight except `grad-clip-expr`.

| Faber case | Faber ms | Rate | MLX ms | Faber / MLX | Note |
| --- | ---: | --- | ---: | ---: | --- |
| `gemm-layer-expr` | 0.489 | 10,297 GFLOP/s | 0.641 | 0.76 | `--repeat 3`: 0.510 ms (9,864 GFLOP/s, 0.80×) |
| `gemm-layer-reduce` | 0.567 | 8,880 GFLOP/s | 0.641 | 0.88 | |
| `gemm-layer-lane` | 29.485 | 171 GFLOP/s | 0.641 | 45.98 | Pre-`#5581` KIR loop checks (see follow-up below) |
| `gemm-layer-backward-hand` | 1.161 | 8,673 GFLOP/s | 1.045 | 1.11 | |
| `gemm-layer-backward-ad` | 1.393 | 7,225 GFLOP/s | 1.045 | 1.33 | 1.20× off `-hand` |
| `sgd-layer-expr` | 0.219 | 537.8 GB/s (98%) | 0.277 | 0.79 | |
| `sgd-layer-lane` | 0.305 | 386.4 GB/s (71%) | 0.277 | 1.10 | `--repeat 3` median (`last_ms` 0.313 ms) |
| `adamw-layer-expr` | 0.598 | 460.0 GB/s (84%) | 0.615 | 0.97 | |
| `adamw-layer-lane` | 0.520 | 529.7 GB/s (97%) | 0.615 | 0.85 | |
| `adamw-layer-mixed-expr` | 0.702 | 392.0 GB/s (72%) | 0.566 | 1.24 | |
| `adamw-layer-mixed-lane` | 0.505 | 544.6 GB/s (100%) | 0.566 | 0.89 | |
| `bf16-native-adamw` | 0.436 | 631.8 GB/s | 0.566 | 0.77 | |
| `bf16-native-gemm` | 0.513 | 9,818 GFLOP/s | 0.451 | 1.14 | |
| `gemm-layer-bf16-expr` | 0.566 | 8,891 GFLOP/s | 0.451 | 1.26 | |
| `gemm-layer-bf16-lane` | 13.225 | 381 GFLOP/s | 0.451 | 29.34 | Pre-`#5581` KIR loop checks |
| `cross-entropy-hand` | 0.451 | 223.0 GB/s (41%) | 0.700 | 0.64 | Pre-`#5581`; MLX autograd unfused (144 GB/s) |
| `cross-entropy-ad` | error | — | 0.700 | — | `loss_outside_tolerance 1` (`gradient_outside_tolerance 0`) |
| `softmax-wide-expr` | 0.451 | 223.0 GB/s (41%) | 0.227 | 1.99 | |
| `softmax-wide-lane` | 0.477 | 211.1 GB/s (39%) | 0.227 | 2.11 | Pre-`#5581` KIR loop checks |
| `grad-clip-expr` | 1.021 | 115.6 GB/s (21%) | 0.411 | 2.48 | Flagged `NOT STRAIGHT` (`last_ms` 1.403 ms) |
| `grad-clip-lane` | 0.390 | 302.2 GB/s (55%) | 0.411 | 0.95 | |
| `softmax-backward-hand` | 0.0666 | 177.1 GB/s (32%) | 0.0489 | 1.36 | |
| `softmax-backward-ad` | 0.0799 | 147.7 GB/s (27%) | 0.0489 | 1.63 | 1.20× off `-hand` |
| `rmsnorm-backward-hand` | 0.0300 | 98.7 GB/s (18%) | 0.0094 | 3.19 | |
| `rmsnorm-backward-ad` | error | — | 0.0094 | — | AIR-to-MIR validation: `tensor_intrinsic_receiver_is_not_tensor` |
| `swiglu-backward-hand` | 0.0144 | 911.0 GB/s *(cache)* | 0.0410 | 0.35 | |
| `swiglu-backward-ad` | 0.0204 | 644.0 GB/s *(cache)* | 0.0410 | 0.50 | |
| `rope-backward-hand` | 0.0049 | 530.7 GB/s (97%) | 0.0489 | 0.10 | |
| `rope-backward-ad` | 0.2534 | 10.3 GB/s (2%) | 0.0489 | 5.18 | Permutation matmul |
| `embedding-backward-hand` | 0.540 | 353.5 GB/s (65%) | 0.427 | 1.26 | Pre-`#5581` KIR loop checks |
| `embedding-backward-ad` | 9.981 | 19.1 GB/s (3%) | 0.427 | 23.38 | One-hot matmul (down from 18.76 ms in Nov) |
| `attention-forward-expr` | 0.106 | 1,191 GFLOP/s | 0.021 | 5.13 | |
| `attention-forward-lane` | 0.676 | 187 GFLOP/s | 0.021 | 32.67 | 6.4× slower than `-expr` |
| `attention-backward-hand` | 1.745 | 181 GFLOP/s | 0.173 | 10.06 | |
| `attention-backward-ad` | 1.103 | 286 GFLOP/s | 0.173 | 6.36 | 1.58× faster than `-hand` |
| `muon-layer-expr` | 1.973 | 29.6 GFLOP/s | 0.401 | 4.92 | 3.6× slower than `-lane` |
| `muon-layer-lane` | 0.550 | 106.1 GFLOP/s | 0.401 | 1.37 | |
| `chunked-ce-distill-hand` | 1.185 | — | 0.211 | 5.61 | |
| `chunked-ce-distill-ad` | 1.421 | — | 0.211 | 6.73 | 1.20× off `-hand` |
| `lora-frozen-base-hand` | 0.244 | 5,417 GFLOP/s | 0.223 | 1.09 | |
| `lora-frozen-base-ad` | 0.573 | 2,312 GFLOP/s | 0.223 | 2.56 | |
| `qat-ste-linear-hand` | 0.325 | 7,753 GFLOP/s | 0.435 | 0.75 | |
| `qat-ste-linear-ad` | 0.434 | 5,807 GFLOP/s | 0.435 | 1.00 | AD matches MLX 1.00× |
| `moe-routed-backward-hand` | 2.728 | 111.9 GFLOP/s | 1.654 | 1.65 | |
| `moe-routed-backward-ad` | 5.651 | 54.0 GFLOP/s | 1.654 | 3.42 | |
| `mhc-residual-backward-hand` | 0.547 | 11.5 GB/s | 0.211 | 2.60 | |
| `mhc-residual-backward-ad` | 35.087 | 0.2 GB/s | 0.211 | 166.61 | 64× AD blowup vs. `-hand` |
| `looped-layer-backward-hand` | 0.429 | 4.3 GFLOP/s | 0.411 | 1.04 | |
| `looped-layer-backward-ad` | error | — | 0.411 | — | Same RMSNorm AIR-to-MIR validation error |
| `record-step-device-hand` | 0.0442 | — | 0.0365 | 1.21 | |
| `record-step-device-ad` | 0.2926 | — | 0.0365 | 8.02 | |
| `train-layer-hand` | 0.468 | 20.6 GFLOP/s | 0.256 | 1.83 | |
| `train-layer-ad` | error | — | 0.256 | — | Same RMSNorm AIR-to-MIR validation error |
| `train-step-hand` | 1.083 | 5.1 GFLOP/s | 0.598 | 1.81 | |
| `train-step-ad` | error | — | 0.598 | — | Same RMSNorm AIR-to-MIR validation error |

**Follow-up KIR loop-counter and legalization fix (`radix` PR `#5581`, merged `c3e3a09531`):**
On `faber 1.26.0` (`1c13ad768e`), KIR's `guard_counters` cleared local step
aliases across fault-only `i32` range-check branches and `legalize` used
context-free `Facts::standalone()`, leaving checked 64-bit overflow and `i32`
narrowing guards inside counted lane loops. Validating the 2-file `#5581` fix
on `7c5e5360f3` (`AC Power, powermode 2`, all ramps straight, all oracles
matched) recovered:

| Faber case | `1.26.0` (`1c13ad768e`) | With `#5581` (`7c5e5360f3`) | Speedup | New Rate |
| --- | ---: | ---: | ---: | --- |
| `gemm-layer-lane` | 29.485 ms | 8.802 ms | 3.35× | 572 GFLOP/s |
| `softmax-wide-lane` | 0.477 ms | 0.302 ms | 1.58× | 333 GB/s (61%) |
| `cross-entropy-hand` | 0.451 ms | 0.299 ms | 1.51× | 337 GB/s (62%) |
| `embedding-backward-hand` | 0.540 ms | 0.497 ms | 1.09× | 384 GB/s (70%) |

Key compiler findings from this sweep:
- **Built-in `·` and elementwise expressions lead the suite:** `gemm-layer-expr`
  (0.489–0.510 ms, ~10 TFLOP/s), `gemm-layer-reduce` (0.567 ms), `sgd-layer-expr`
  (0.219 ms, 98% BW), `adamw-layer-lane` (0.520 ms, 97% BW), and `bf16-native-adamw`
  (0.436 ms) all run ahead of live MLX `0.32.4`.
- **Single RMSNorm AD validation failure blocks four rungs:**
  `rmsnorm-backward-ad`, `looped-layer-backward-ad`, `train-layer-ad`, and
  `train-step-ad` all fail with `mir_validation_tensor_intrinsic_receiver_is_not_tensor`.
- **`bf16` GEMM shows no speedup over `f32`:** `bf16-native-gemm` (0.513 ms)
  and `gemm-layer-bf16-expr` (0.566 ms) track `gemm-layer-expr` (0.489–0.510 ms)
  while MLX gains 1.42× from `bf16` (0.641 → 0.451 ms).
- **Largest remaining AD / expression gaps:** `mhc-residual-backward-ad` (64×
  off `-hand`), `rope-backward-ad` (52×), `embedding-backward-ad` (20×),
  `muon-layer-expr` (3.6× off `-lane`), and `grad-clip-expr` (2.6× off `-lane`).

### 2026-12-02, Apple M5 Max, Metal, AC power (powermode 2): `faber 1.28.0` full sweep

Commands run sequentially on `proof` `30df04c` (`macOS 27.2.1`, `Apple M5 Max`, `AC Power`, `powermode 2`, `faber 1.28.0`, `Python 3.15.2`, `mlx 0.32.4`):

```bash
./scripta/check-smoke --device cpu
./scripta/check-smoke --device metal
./scripta/corpus-ramp --suite training --device metal --limit 5 --peak-gbps 546 \
  --faber "$FABER_BIN" --json /tmp/proof-bench-v1.28.0-training.json
PATH="/opt/homebrew/bin:$PATH" ./scripta/training-ceiling \
  --compare /tmp/proof-bench-v1.28.0-training.json
```

Smoke summary (`clif-jit` CPU and Metal): `58 case(s): 55 passed, 1 refused (1 designed, 0 not-yet, 0 never), 0 not-applicable, failed: 2`. Ramp summary: **`53 passed, 0 refused, 3 skipped, 2 errors`** (up from `50 passed, 5 errors` on `faber 1.26.0`). MLX `0.32.4` device rows in the same session: `device-gemm-4096` `11.495 ms` (`11,956.4 GFLOP/s`), `device-stream-256mb` `0.992 ms` (`541.1 GB/s`). Nine passing cases flagged `NOT STRAIGHT` on pass 1 were each re-run once with `--repeat 3`; eight became straight (medians shown below with pass-1 values noted), while `looped-layer-backward-ad` remained superlinear at large `n`.

| Faber case | Faber ms | Rate | MLX ms | Faber / MLX | Note |
| --- | ---: | --- | ---: | ---: | --- |
| `gemm-layer-expr` | 0.857 | 5,873 GFLOP/s | 0.517 | 1.66 | Straight (`last_ms` 0.694 ms / 7,250 GFLOP/s) |
| `gemm-layer-reduce` | 0.723 | 6,964 GFLOP/s | 0.517 | 1.40 | `--repeat 3` straight (pass 1: 0.810 ms, `NOT STRAIGHT`) |
| `gemm-layer-lane` | 15.704 | 321 GFLOP/s | 0.517 | 30.37 | 1.88× faster than `1.26.0` (29.485 ms) |
| `gemm-layer-backward-hand` | 1.385 | 7,271 GFLOP/s | 0.984 | 1.41 | `--repeat 3` straight (pass 1: 1.713 ms, `NOT STRAIGHT`) |
| `gemm-layer-backward-ad` | 1.485 | 6,781 GFLOP/s | 0.984 | 1.51 | `--repeat 3` straight (pass 1: 1.887 ms); 1.07× off `-hand` |
| `sgd-layer-expr` | 0.276 | 427.1 GB/s (78%) | 0.234 | 1.18 | |
| `sgd-layer-lane` | 0.279 | 422.3 GB/s (77%) | 0.234 | 1.19 | |
| `adamw-layer-expr` | 0.611 | 450.8 GB/s (83%) | 0.544 | 1.12 | |
| `adamw-layer-lane` | 0.544 | 506.3 GB/s (93%) | 0.544 | 1.00 | 1.00× parity with MLX |
| `adamw-layer-mixed-expr` | 1.105 | 249.1 GB/s (46%) | 0.589 | 1.88 | |
| `adamw-layer-mixed-lane` | 0.569 | 483.7 GB/s (89%) | 0.589 | 0.97 | `--repeat 3` straight (pass 1: 0.417 ms, `NOT STRAIGHT`) |
| `bf16-native-adamw` | 0.524 | 525.4 GB/s (96%) | 0.589 | 0.89 | `--repeat 3` straight (pass 1: 0.828 ms, `NOT STRAIGHT`) |
| `bf16-native-gemm` | 0.793 | 6,347 GFLOP/s | 0.436 | 1.82 | |
| `gemm-layer-bf16-expr` | 0.830 | 6,064 GFLOP/s | 0.436 | 1.90 | |
| `gemm-layer-bf16-lane` | 5.139 | 979 GFLOP/s | 0.436 | 11.79 | 2.57× faster than `1.26.0` (13.225 ms) |
| `cross-entropy-hand` | 0.334 | 301.4 GB/s (55%) | 0.693 | 0.48 | `--repeat 3` straight (pass 1: 0.675 ms); 1.35× faster than `1.26.0` |
| `cross-entropy-ad` | error | — | 0.693 | — | Oracle mismatch at `n=1`: `loss_e3 11099` (expected `11108`), `loss_outside_tolerance 1` (`gradient_outside_tolerance 0`) |
| `softmax-wide-expr` | 0.419 | 240.1 GB/s (44%) | 0.211 | 1.98 | |
| `softmax-wide-lane` | 0.309 | 325.6 GB/s (60%) | 0.211 | 1.46 | 1.54× faster than `1.26.0` (0.477 ms) |
| `grad-clip-expr` | 0.503 | 234.5 GB/s (43%) | 0.374 | 1.35 | 2.03× faster than `1.26.0` (1.021 ms) and now straight |
| `grad-clip-lane` | 0.394 | 299.6 GB/s (55%) | 0.374 | 1.05 | |
| `softmax-backward-hand` | 0.0347 | 340.3 GB/s (62%) | 0.0451 | 0.77 | 1.92× faster than `1.26.0` (0.0666 ms) |
| `softmax-backward-ad` | 0.0700 | 168.4 GB/s (31%) | 0.0451 | 1.55 | |
| `rmsnorm-backward-hand` | 0.0205 | 144.5 GB/s (26%) | 0.0088 | 2.33 | 1.46× faster than `1.26.0` (0.0300 ms) |
| `rmsnorm-backward-ad` | 0.0337 | 87.6 GB/s (16%) | 0.0088 | 3.83 | Unblocked on `1.28.0` (errored in `1.26.0`); 1.64× off `-hand` |
| `swiglu-backward-hand` | 0.0155 | 846.6 GB/s *(cache)* | 0.0394 | 0.39 | |
| `swiglu-backward-ad` | 0.0193 | 679.3 GB/s *(cache)* | 0.0394 | 0.49 | |
| `rope-backward-hand` | 0.0051 | 518.6 GB/s (95%) | 0.0432 | 0.12 | |
| `rope-backward-ad` | 0.3368 | 7.8 GB/s (1%) | 0.0432 | 7.80 | Permutation matmul |
| `embedding-backward-hand` | 0.553 | 345.0 GB/s (63%) | 0.411 | 1.34 | |
| `embedding-backward-ad` | 11.197 | 17.0 GB/s (3%) | 0.411 | 27.24 | One-hot matmul |
| `attention-forward-expr` | 0.152 | 833 GFLOP/s | 0.0207 | 7.33 | |
| `attention-forward-lane` | 0.429 | 295 GFLOP/s | 0.0207 | 20.71 | 1.58× faster than `1.26.0` (0.676 ms) |
| `attention-backward-hand` | 1.269 | 249 GFLOP/s | 0.158 | 8.05 | 1.38× faster than `1.26.0` (1.745 ms) |
| `attention-backward-ad` | 0.856 | 369 GFLOP/s | 0.158 | 5.43 | 1.29× faster than `1.26.0` (1.103 ms); 1.48× faster than `-hand` |
| `muon-layer-expr` | 2.349 | 24.8 GFLOP/s | 0.417 | 5.64 | |
| `muon-layer-lane` | 0.855 | 68.2 GFLOP/s | 0.417 | 2.05 | |
| `chunked-ce-distill-hand` | 0.816 | — | 0.213 | 3.83 | 1.45× faster than `1.26.0` (1.185 ms) |
| `chunked-ce-distill-ad` | 1.340 | — | 0.213 | 6.29 | |
| `lora-frozen-base-hand` | 0.927 | 1,428 GFLOP/s | 0.234 | 3.97 | |
| `lora-frozen-base-ad` | 1.450 | 913 GFLOP/s | 0.234 | 6.21 | |
| `qat-ste-linear-hand` | 0.368 | 6,855 GFLOP/s | 0.484 | 0.76 | |
| `qat-ste-linear-ad` | 0.466 | 5,405 GFLOP/s | 0.484 | 0.96 | Ahead of MLX (0.96×) |
| `moe-routed-backward-hand` | 1.426 | 214.0 GFLOP/s | 1.847 | 0.77 | 1.91× faster than `1.26.0` (2.728 ms); beats MLX (0.77×) |
| `moe-routed-backward-ad` | 4.699 | 64.9 GFLOP/s | 1.847 | 2.54 | `--repeat 3` straight (pass 1: 3.102 ms); 1.20× faster than `1.26.0` |
| `mhc-residual-backward-hand` | 0.234 | 26.9 GB/s (5%) | 0.156 | 1.50 | 2.34× faster than `1.26.0` (0.547 ms) |
| `mhc-residual-backward-ad` | 40.891 | 0.2 GB/s | 0.156 | 262.62 | `--repeat 3` straight (`last_ms` 41.177 ms; pass 1 stopped at `n=128` `17.376 ms`, `NOT STRAIGHT`) |
| `looped-layer-backward-hand` | 0.428 | 4.3 GFLOP/s | 0.565 | 0.76 | Beats MLX (0.76×) |
| `looped-layer-backward-ad` | 5.576 | 0.3 GFLOP/s | 0.565 | 9.87 | Unblocked on `1.28.0`; `--repeat 3` still `NOT STRAIGHT` (`last_ms` 7.825 ms; pass 1: 6.903 ms) |
| `record-step-device-hand` | 0.0289 | — | 0.0453 | 0.64 | 1.53× faster than `1.26.0` (0.0442 ms) |
| `record-step-device-ad` | 0.3006 | — | 0.0453 | 6.64 | |
| `train-layer-hand` | 0.456 | 21.1 GFLOP/s | 0.251 | 1.82 | |
| `train-layer-ad` | error | — | 0.251 | — | Compiles & passes all tolerance checks (`loss_outside_tolerance 0`, `fd_grad_outside_tolerance 0`, `adamw_outside_tolerance 0`), but `dir_grad_e4 41482` differs by 1 from oracle `41483` |
| `train-step-hand` | 0.717 | 7.7 GFLOP/s | 0.581 | 1.23 | 1.51× faster than `1.26.0` (1.083 ms) |
| `train-step-ad` | 1.278 | 4.3 GFLOP/s | 0.581 | 2.20 | Unblocked on `1.28.0` (errored in `1.26.0`); 1.78× off `-hand` |

Key movements vs. `faber 1.26.0`:
- **RMSNorm AD validation blocker resolved:** All four rungs previously blocked by `tensor_intrinsic_receiver_is_not_tensor` now compile and run on CPU and Metal. `rmsnorm-backward-ad` (0.0337 ms), `looped-layer-backward-ad` (5.576 ms), and end-to-end `train-step-ad` (1.278 ms, 2.20× MLX) pass their oracles; `train-layer-ad` passes all three numerical tolerance checks (`0` misses) and misses only on the rounded `dir_grad_e4` integer line (`41482` vs. `41483`).
- **Broad lane-loop and composite speedups:** `gemm-layer-bf16-lane` (2.57×), `mhc-residual-backward-hand` (2.34×), `grad-clip-expr` (2.03×), `softmax-backward-hand` (1.92×), `moe-routed-backward-hand` (1.91×, now faster than MLX at 0.77×), `gemm-layer-lane` (1.88×), `attention-forward-lane` (1.58×), `softmax-wide-lane` (1.54×), `record-step-device-hand` (1.53×), and `train-step-hand` (1.51×).
- **LoRA and GEMM regression on single-run / warm ramps:** `lora-frozen-base-hand` (`0.244 → 0.927 ms`) and `lora-frozen-base-ad` (`0.573 → 1.450 ms`) slowed substantially compared to `1.26.0`, and forward `gemm-layer-expr` (`0.489 → 0.857 ms`, `last_ms` `0.694 ms`) / `bf16-native-gemm` (`0.513 → 0.793 ms`) ran slower than the `1.26.0` sweep.

## Candidate compiler changes (not admitted scope)

Each entry names its rungs, the evidence and the shape of the change. None is
admitted work.

- **Let the clif-jit host pass a void argument to a device call.** Rungs:
  every `-ad` case. Shape: accept `Rep::Unit` in `device_call`
  (`crates/radix-mir-clif/src/lower/calls.rs`, both call sites) and pass
  nothing for it. This unblocks the AD half of the ladder.
- **Several outputs per decomposed kernel.** Rung: `adamw-layer-expr`
  (21 launches) against `adamw-layer-lane` (7).
- **A row-statistics body for few, very wide rows.** Landed; see the
  fixed-order row folds finding (0.415 ms on AC, 1.62 times the hand form).
- **A launch of one workgroup per row for wide rows.** Rung:
  `softmax-wide-expr` against `softmax-wide-lane` (0.415 against 0.257 ms).
  The wide-row body dispatches the full element grid and most workgroups exit
  at once; size the grid to the row count instead.
- **AD device lowering.** Rungs: every `-ad` case. In order of reach: the
  element-wise companion's missing read resource (SwiGLU and every
  element-wise forward), `no producer for buffer` in the unit sequence (GEMM
  and RMSNorm backward), the `AxisReduction` launch geometry (softmax
  backward), a reshape kernel plan (RoPE), runtime gather ids in AIR
  (embedding), and dead-gradient elimination (embedding).
- **Reductions as kernel building blocks.** Rungs: `grad-clip-expr`,
  `rmsnorm-backward-hand`. Several reductions per kernel, a scalar `sqrt` on a
  reduced value, and a reduction stored into a kernel output.
- **Overlap independent launches.** Rungs: `gemm-layer-expr` and
  `gemm-layer-backward-hand` (seven and fourteen independent products per
  unit). Faber waits for each launch before the next; MLX lets independent
  dispatches overlap, which in the prototype took a forward layer from 1.13
  to 0.38 ms at the same body. With overlap, the larger 64 × 32 tile would
  pay again.
- **Views with symbolic extents.** Rung: `attention-forward-expr`, which
  stacks each KV group's heads by hand because no group can be sliced out of
  a rank-3 or rank-4 tensor; a rank-3/4 `.softmax()` now runs over its last
  axis. A view
  `x[[t, 0 ‥ K]]` gets a shape today only when every bound is a literal; with
  a size name it gets an unknown shape. Built for slicing, not as sugar for
  the range reduction (option C is not pursued, see the 2026-11-10 finding).
- **Half-precision tensors on the device.** Rungs: the mixed-precision
  cases, which store bf16 as bits. In order: the bf16 product body's output
  buffer type (an admitted form fails to compile), bf16 operands for `·`, lane
  conversions to and from bf16 and f16, f16 kernel parameters, and a clif-jit
  host dense kind for f16 and bf16. Store-time rounding for half-precision
  destinations belongs with it.
- **A transposed left operand for `·`.** Rung: `gemm-layer-backward-hand`
  (`dW = Xᵀ · dY` launches a transpose first). The body could stage A from
  a `[K][M]` buffer as it already stages an out-major B.
- **A wide-tile class for large products.** A 4096 square runs about 15%
  slower on the 32 × 16 tile than on 64 × 32. A matmul class picked by
  extents (the launch grid does not change) could carry the larger tile for
  products with many tiles.
