"""MLX compiled (@mx.compile): S chained stateful frozen-base LoRA SFT AdamW steps."""

from __future__ import annotations

import mlx.core as mx
import numpy as np

NUMERIC_MODE = "fast"
NOTES = {"precision": "f32 operands and f32 accumulate", "steps": "compiled stateful chained AdamW over LoRA A/B only"}

LORA_SCALE = 0.25
LR = 0.002
DECAY = 0.01
B1 = 0.9
OMB1 = 0.1
B2 = 0.999
OMB2 = 0.001
ADAM_EPS = 1e-4


def versions() -> dict:
    return {"mlx": mx.__version__}


def setup(request: dict) -> dict:
    p = request["params"]
    t, d, n, r, steps = p["t"], p["d"], p["n"], p["r"], p["steps"]

    i_t = mx.arange(t, dtype=mx.int32)
    i_d = mx.arange(d, dtype=mx.int32)
    i_n = mx.arange(n, dtype=mx.int32)
    i_r = mx.arange(r, dtype=mx.int32)

    x = (((i_t[:, None] * 7 + i_d[None, :] * 3 + 1) % 11) - 5).astype(mx.float32) * 0.125
    w = (((i_d[:, None] * 5 + i_n[None, :] * 7 + 2) % 13) - 6).astype(mx.float32) * 0.03125
    a0 = (((i_d[:, None] * 3 + i_r[None, :] * 11 + 1) % 9) - 4).astype(mx.float32) * 0.0625
    b0 = (((i_r[:, None] * 7 + i_n[None, :] * 5 + 3) % 9) - 4).astype(mx.float32) * 0.0625
    if request["perturb"]:
        b0 = b0 + 0.05

    tgt = ((i_t * 17 + 5) % n).astype(mx.uint32)
    start = t // 2
    msk = (i_t >= start).astype(mx.float32)
    inv_valid = 1.0 / float(t - start)

    bcs = []
    b1p, b2p = 1.0, 1.0
    for _ in range(steps):
        b1p *= B1
        b2p *= B2
        bcs.append((mx.array(1.0 - b1p, dtype=mx.float32), mx.array(1.0 - b2p, dtype=mx.float32)))

    def loss_fn(a, b):
        logits = x @ w + LORA_SCALE * ((x @ a) @ b)
        picked = mx.take_along_axis(logits, tgt[:, None], axis=-1)[:, 0]
        return mx.sum(msk * (mx.logsumexp(logits, axis=-1) - picked)) * inv_valid

    vg = mx.value_and_grad(loss_fn, argnums=(0, 1))

    @mx.compile
    def one_step(a, b, ma, va, mb, vb, bc1, bc2):
        val, (da, db) = vg(a, b)
        ma = B1 * ma + OMB1 * da
        va = B2 * va + OMB2 * (da * da)
        a = a - LR * ((ma / bc1) / (mx.sqrt(va / bc2) + ADAM_EPS) + DECAY * a)
        mb = B1 * mb + OMB1 * db
        vb = B2 * vb + OMB2 * (db * db)
        b = b - LR * ((mb / bc1) / (mx.sqrt(vb / bc2) + ADAM_EPS) + DECAY * b)
        return val, a, b, ma, va, mb, vb

    mx.eval(x, w, a0, b0, tgt, msk, *[c for pair in bcs for c in pair])
    return {
        "a0": a0,
        "b0": b0,
        "bcs": bcs,
        "one_step": one_step,
        "losses": None,
        "a": None,
        "b": None,
    }


def step(state: dict) -> None:
    a = state["a0"]
    b = state["b0"]
    ma = mx.zeros_like(a)
    va = mx.zeros_like(a)
    mb = mx.zeros_like(b)
    vb = mx.zeros_like(b)
    one_step = state["one_step"]
    losses = []

    for bc1, bc2 in state["bcs"]:
        val, a, b, ma, va, mb, vb = one_step(a, b, ma, va, mb, vb, bc1, bc2)
        losses.append(val)

    loss_vec = mx.stack(losses)
    mx.async_eval(loss_vec, a, b)
    state["losses"] = loss_vec
    state["a"] = a
    state["b"] = b


def sync(state: dict) -> None:
    mx.eval(state["losses"], state["a"], state["b"])


def output(state: dict) -> bytes:
    losses = np.array(state["losses"], dtype="<f4").ravel()
    a = np.array(state["a"], dtype="<f4").ravel()
    b = np.array(state["b"], dtype="<f4").ravel()
    return np.concatenate([losses, a, b]).tobytes()
