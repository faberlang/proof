# 10-lora-sft — Stateful multi-step frozen-base LoRA SFT fine-tuning

Measures `S` chained stateful AdamW fine-tuning steps of a frozen-base linear
head with rank-`R` LoRA adapters and prompt-masked next-token cross-entropy loss:

- Forward: `logits = X ⋅ W_base + 0.25 * ((X ⋅ A) ⋅ B)` (`[T, D] → [T, N]`)
- Masked loss: response tokens `t ∈ [T/2, T)` active; prompt tokens `t < T/2` masked `0`
- Frozen-base backward: `dA`, `dB` only (zero `dW_base` work or allocation)
- Stateful in-place AdamW (`lr = 0.002`, `decay = 0.01`, `β1 = 0.9`, `β2 = 0.999`, `ε = 1e-4`) with per-step bias correction across `S` chained steps

## Timed window boundary

All four implementations materialize the deterministic fixtures (`X`, `W_base`,
initial `A_0`, `B_0`, target tokens, and prompt mask) once during setup outside
timing. Each timed rep performs the equivalent per-rep state reset followed by
the `S` chained AdamW steps:

- **Faber Metal (`faber/lora-sft`)**: copies pre-materialized `a0 -> a` and `b0 -> b` (`copy_2d`) and zeroes `ma, va, mb, vb` (`zero_2d`), then runs `S` chained steps inside `do device`. Any device failure panics immediately instead of emitting a timing window.
- **MLX idiomatic / compiled (`twin/mlx_*.py`)**: rebinds `a = state["a0"]`, `b = state["b0"]` and initializes zero moments `ma, va, mb, vb`, then runs `S` chained steps.
- **PyTorch MPS (`twin/torch_mps.py`)**: clones `a0`/`b0` and initializes zero moments `ma, va, mb, vb`, then runs `S` chained steps.

## Verification & L23 tolerance derivation

Each candidate writes `[loss_0, ..., loss_{S-1}, A_final.flatten(), B_final.flatten()]`
as `<f4` bytes. `twin/numpy_oracle.py` independently runs the same `S` chained
steps in `f64`, and `perf_twin_adapter.py check 10-lora-sft allclose` checks
every loss and trained adapter element against the L23-derived tolerance in
[`../tolerances.toml`](../tolerances.toml) (`atol = rtol = 1e-2`):

- Worst observed `f32`-vs-`f64` error across all tiers and sizes: `R = 1.68e-4`
  (MLX fast-`f32` matmul on `medium`; Faber Metal and PyTorch MPS stay `< 1e-6`).
- L23 rule (`10 × R` rounded up to a power of ten): `10 × 1.68e-4 = 1.68e-3 → 1e-2`.
- Reproducible negative check: running `twin.py` with `"perturb": true` adds `+0.25`
  to `B_0`, and `perf_twin_adapter.py check 10-lora-sft allclose` rejects all
  three sizes with exit code `1` and `max_abs ≈ 0.25` (`~25×` flip distance).

## Recorded measurements

Raw per-rep samples, environment versions, verification verdicts, and negative
perturbation results are preserved in [`measurement.json`](measurement.json)
(Apple M5 Max, macOS 27.2.1 arm64, `faber 1.32.0`, `mlx 0.32.4`, `torch 2.8.0`,
`numpy 2.5.4`):

| Size | `mlx_idiomatic` (s) | `metal` (s) | Ratio | `mlx_compiled` (s) | `torch_mps` (s) | Check |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `smoke` (`32×64→128 r=8 S=8`) | 0.002567 | 0.005626 | 2.192 | 0.001534 | 0.006927 | PASS |
| `medium` (`128×256→512 r=16 S=12`) | 0.013731 | 0.038626 | 2.813 | 0.006789 | 0.056101 | PASS |
| `large` (`256×960→2560 r=16 S=8`) | 0.007273 | 0.054082 | 7.436 | 0.005478 | 0.026098 | PASS |

## Running

```bash
faber perf bench-gpu/10-lora-sft --size smoke
faber perf bench-gpu/10-lora-sft --size medium
faber perf bench-gpu/10-lora-sft --size large
```
