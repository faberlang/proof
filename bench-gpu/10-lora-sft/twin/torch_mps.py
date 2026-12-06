"""PyTorch on MPS: S chained stateful frozen-base LoRA SFT AdamW steps."""

from __future__ import annotations

import numpy as np
import torch

NUMERIC_MODE = "fast"
NOTES = {"precision": "f32 operands; MPS has no TF32; torch.set_float32_matmul_precision('highest')"}

LORA_SCALE = 0.25
LR = 0.002
DECAY = 0.01
B1 = 0.9
OMB1 = 0.1
B2 = 0.999
OMB2 = 0.001
ADAM_EPS = 1e-4


def versions() -> dict:
    return {"torch": torch.__version__}


def setup(request: dict) -> dict:
    p = request["params"]
    t, d, n, r, steps = p["t"], p["d"], p["n"], p["r"], p["steps"]
    torch.set_float32_matmul_precision("highest")
    device = torch.device("mps")

    i_t = torch.arange(t, device=device, dtype=torch.int64)
    i_d = torch.arange(d, device=device, dtype=torch.int64)
    i_n = torch.arange(n, device=device, dtype=torch.int64)
    i_r = torch.arange(r, device=device, dtype=torch.int64)

    x = (((i_t[:, None] * 7 + i_d[None, :] * 3 + 1) % 11) - 5).to(torch.float32) * 0.125
    w = (((i_d[:, None] * 5 + i_n[None, :] * 7 + 2) % 13) - 6).to(torch.float32) * 0.03125
    a0 = (((i_d[:, None] * 3 + i_r[None, :] * 11 + 1) % 9) - 4).to(torch.float32) * 0.0625
    b0 = (((i_r[:, None] * 7 + i_n[None, :] * 5 + 3) % 9) - 4).to(torch.float32) * 0.0625
    if request["perturb"]:
        b0 = b0 + 0.25

    tgt = (i_t * 17 + 5) % n
    start = t // 2
    msk = (i_t >= start).to(torch.float32)
    inv_valid = 1.0 / float(t - start)

    bcs = []
    b1p, b2p = 1.0, 1.0
    for _ in range(steps):
        b1p *= B1
        b2p *= B2
        bcs.append((1.0 - b1p, 1.0 - b2p))

    torch.mps.synchronize()
    return {
        "x": x,
        "w": w,
        "a0": a0,
        "b0": b0,
        "i_t": i_t,
        "tgt": tgt,
        "msk": msk,
        "inv_valid": inv_valid,
        "bcs": bcs,
        "losses": None,
        "a": None,
        "b": None,
    }


def step(state: dict) -> None:
    x = state["x"]
    w = state["w"]
    i_t = state["i_t"]
    tgt = state["tgt"]
    msk = state["msk"]
    inv_valid = state["inv_valid"]

    a = state["a0"].clone().requires_grad_(True)
    b = state["b0"].clone().requires_grad_(True)
    ma = torch.zeros_like(a)
    va = torch.zeros_like(a)
    mb = torch.zeros_like(b)
    vb = torch.zeros_like(b)
    losses = []

    for bc1, bc2 in state["bcs"]:
        logits = x @ w + LORA_SCALE * ((x @ a) @ b)
        picked = logits[i_t, tgt]
        loss = torch.sum(msk * (torch.logsumexp(logits, dim=-1) - picked)) * inv_valid
        losses.append(loss.detach())
        da, db = torch.autograd.grad(loss, (a, b))
        with torch.no_grad():
            ma.mul_(B1).add_(da, alpha=OMB1)
            va.mul_(B2).addcmul_(da, da, value=OMB2)
            a.sub_((ma / bc1) / (torch.sqrt(va / bc2) + ADAM_EPS) + DECAY * a, alpha=LR)

            mb.mul_(B1).add_(db, alpha=OMB1)
            vb.mul_(B2).addcmul_(db, db, value=OMB2)
            b.sub_((mb / bc1) / (torch.sqrt(vb / bc2) + ADAM_EPS) + DECAY * b, alpha=LR)

    state["losses"] = torch.stack(losses)
    state["a"] = a.detach()
    state["b"] = b.detach()


def sync(state: dict) -> None:
    torch.mps.synchronize()


def output(state: dict) -> bytes:
    losses = state["losses"].cpu().numpy().astype("<f4").ravel()
    a = state["a"].cpu().numpy().astype("<f4").ravel()
    b = state["b"].cpu().numpy().astype("<f4").ravel()
    return np.concatenate([losses, a, b]).tobytes()
