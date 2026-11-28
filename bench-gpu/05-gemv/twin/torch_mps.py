"""py-idiomatic / torch on MPS: matrix-vector product `w @ x` (the vendor-library ceiling)."""

import numpy as np
import torch

NUMERIC_MODE = "fast"
NOTES = {"precision": "f32 operands; MPS has no TF32", "kernels_per_rep": "1 (library GEMV)"}


def versions():
    return {"torch": torch.__version__}


def setup(request):
    p = request["params"]
    m, k = p["m"], p["k"]
    device = torch.device("mps")
    i = torch.arange(m, device=device, dtype=torch.int64)[:, None]
    j = torch.arange(k, device=device, dtype=torch.int64)[None, :]
    w = ((i * 7 + j * 3) % 11).to(torch.float32) * 0.25 - 1.0
    x = ((torch.arange(k, device=device, dtype=torch.int64) * 5 + 1) % 13).to(torch.float32) * 0.125 - 0.75
    if request["perturb"]:
        x = x + 0.01
    torch.mps.synchronize()
    return {"w": w, "x": x, "y": None}


def step(state):
    state["y"] = torch.mv(state["w"], state["x"])


def sync(state):
    torch.mps.synchronize()


def output(state):
    return state["y"].cpu().numpy().astype("<f4").tobytes()
