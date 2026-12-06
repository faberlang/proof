# 10-lora-sft — Stateful multi-step frozen-base LoRA SFT fine-tuning

Measures `S` chained stateful AdamW fine-tuning steps of a frozen-base linear
head with rank-`R` LoRA adapters and prompt-masked next-token cross-entropy loss:

- Forward: `logits = X ⋅ W_base + 0.25 * ((X ⋅ A) ⋅ B)` (`[T, D] → [T, N]`)
- Masked loss: response tokens `t ∈ [T/2, T)` active; prompt tokens `t < T/2` masked `0`
- Frozen-base backward: `dA`, `dB` only (zero `dW_base` work or allocation)
- Stateful in-place AdamW (`lr = 0.002`, `decay = 0.01`, `β1 = 0.9`, `β2 = 0.999`, `ε = 1e-4`) with per-step bias correction across `S` chained steps

## Verification

Each candidate (Faber Metal, MLX idiomatic, MLX compiled, PyTorch MPS) writes
`[loss_0, ..., loss_{S-1}, A_final.flatten(), B_final.flatten()]` as `<f4` bytes.
`twin/numpy_oracle.py` independently runs the same `S` chained steps in `f64`,
and `perf_twin_adapter.py check 10-lora-sft allclose` verifies every loss value
and every trained adapter entry within the derived tolerance in
[`../tolerances.toml`](../tolerances.toml).

## Running

```bash
faber perf bench-gpu/10-lora-sft --size smoke
faber perf bench-gpu/10-lora-sft --size medium
faber perf bench-gpu/10-lora-sft --size large
```
