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
steps in `f64`, and `perf_twin_adapter.py check 10-lora-sft allclose` verifies
every loss and trained adapter element against the L23-derived tolerance in
[`../tolerances.toml`](../tolerances.toml) (`atol = rtol = 1e-2`):

- Unperturbed full-vector `max_abs` vs `f64` oracle across all sizes (`smoke`, `medium`, `large`):
  - PyTorch MPS: `4.56e-7` / `8.39e-7` / `5.46e-7`
  - Faber Metal: `4.98e-7` / `1.29e-6` / `1.76e-6`
  - MLX idiomatic & compiled: `8.40e-5` / `1.68e-4` / `1.56e-4` (`R = 1.679e-4`)
- L23 rule (`10 × R` rounded up to a power of ten): `10 × 1.679e-4 = 1.679e-3 → 1e-2`, giving worst unperturbed `max(|a - b| / (atol + rtol * |b|)) = 0.01534` (`~65×` margin below `1.0`).
- Negative perturbation check (`B_0 + 0.25` via `twin.py` with `"perturb": true`):
  every twin (`mlx_idiomatic`, `mlx_compiled`, `torch_mps`) on every size fails
  `perf_twin_adapter.py check 10-lora-sft allclose` with exit code `1` and full-vector
  `max(|a - b| / (atol + rtol * |b|)) ≥ 24.99×` (`max_abs ≥ 0.2499`).

Reproduce the full unperturbed error audit, L23 bound ratios, and negative
perturbation checks for all twins and sizes with one command:

```bash
bench-gpu/env/metal/.venv/bin/python bench-gpu/10-lora-sft/verify_tolerance.py --faber "$(which faber)"
```

## Recorded measurements

Clean-commit (`2c30e1587bab63cbc8c4521cfcda37c45f536d76`, `dirty: false`) raw
per-rep samples, SHA-256 hashes of all measured source files, environment
versions, full-vector oracle error metrics, and reproducible negative-check
results are preserved in [`measurement.json`](measurement.json) (Apple M5 Max,
macOS 27.2.1 arm64, `faber 1.32.0`, `mlx 0.32.4`, `torch 2.8.0`, `numpy 2.5.4`):

| Size | `mlx_idiomatic` (s) | `metal` (s) | Ratio | `mlx_compiled` (s) | `torch_mps` (s) | Check |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `smoke` (`32×64→128 r=8 S=8`) | 0.002399 | 0.005648 | 2.355 | 0.001768 | 0.006794 | PASS |
| `medium` (`128×256→512 r=16 S=12`) | 0.013939 | 0.038527 | 2.764 | 0.006512 | 0.051089 | PASS |
| `large` (`256×960→2560 r=16 S=8`) | 0.007752 | 0.053974 | 6.963 | 0.005486 | 0.025532 | PASS |

## Running

```bash
faber perf bench-gpu/10-lora-sft --size smoke
faber perf bench-gpu/10-lora-sft --size medium
faber perf bench-gpu/10-lora-sft --size large
```
