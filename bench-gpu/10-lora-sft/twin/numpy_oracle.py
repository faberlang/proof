"""Independent NumPy f64 oracle for case 10-lora-sft: S chained frozen-base LoRA SFT AdamW steps."""

from __future__ import annotations

import numpy as np

LORA_SCALE = 0.25
LR = 0.002
DECAY = 0.01
B1 = 0.9
OMB1 = 0.1
B2 = 0.999
OMB2 = 0.001
ADAM_EPS = 1e-4


def oracle(request: dict) -> bytes:
    p = request["params"]
    t, d, n, r, steps = p["t"], p["d"], p["n"], p["r"], p["steps"]

    i_t = np.arange(t, dtype=np.int64)
    i_d = np.arange(d, dtype=np.int64)
    i_n = np.arange(n, dtype=np.int64)
    i_r = np.arange(r, dtype=np.int64)

    x = (((i_t[:, None] * 7 + i_d[None, :] * 3 + 1) % 11) - 5).astype(np.float64) * 0.125
    w = (((i_d[:, None] * 5 + i_n[None, :] * 7 + 2) % 13) - 6).astype(np.float64) * 0.03125
    a = (((i_d[:, None] * 3 + i_r[None, :] * 11 + 1) % 9) - 4).astype(np.float64) * 0.0625
    b = (((i_r[:, None] * 7 + i_n[None, :] * 5 + 3) % 9) - 4).astype(np.float64) * 0.0625
    tgt = (i_t * 17 + 5) % n
    start = t // 2
    msk = (i_t >= start).astype(np.float64)
    inv_valid = 1.0 / float(t - start)

    ma = np.zeros_like(a)
    va = np.zeros_like(a)
    mb = np.zeros_like(b)
    vb = np.zeros_like(b)

    losses = np.empty(steps, dtype=np.float64)
    b1p = 1.0
    b2p = 1.0
    for s in range(steps):
        b1p *= B1
        b2p *= B2
        bc1 = 1.0 - b1p
        bc2 = 1.0 - b2p

        base = x @ w
        h = x @ a
        logits = base + LORA_SCALE * (h @ b)

        mx = logits.max(axis=1, keepdims=True)
        ex = np.exp(logits - mx)
        se = ex.sum(axis=1, keepdims=True)
        lse = mx[:, 0] + np.log(se[:, 0])
        picked = logits[i_t, tgt]
        losses[s] = np.sum(msk * (lse - picked)) * inv_valid

        dlogits = ex / se
        dlogits[i_t, tgt] -= 1.0
        dlogits *= msk[:, None] * inv_valid

        dh = LORA_SCALE * (dlogits @ b.T)
        db = (LORA_SCALE * h).T @ dlogits
        da = x.T @ dh

        ma = B1 * ma + OMB1 * da
        va = B2 * va + OMB2 * (da * da)
        a = a - LR * ((ma / bc1) / (np.sqrt(va / bc2) + ADAM_EPS) + DECAY * a)

        mb = B1 * mb + OMB1 * db
        vb = B2 * vb + OMB2 * (db * db)
        b = b - LR * ((mb / bc1) / (np.sqrt(vb / bc2) + ADAM_EPS) + DECAY * b)

    return np.concatenate([losses, a.ravel(), b.ravel()]).astype("<f8").tobytes()
