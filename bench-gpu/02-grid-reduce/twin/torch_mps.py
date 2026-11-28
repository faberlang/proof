"""py-idiomatic / torch on MPS: torch.amax and torch.sum over the whole grid."""

import numpy as np
import torch

NUMERIC_MODE = "fast"
NOTES = {"precision": "f32 throughout; MPS has no TF32; torch default MPS math", "kernels_per_rep": "2 (amax, sum)"}


def versions():
    return {"torch": torch.__version__}


def setup(request):
    p = request["params"]
    rows, cols = p["rows"], p["cols"]
    device = torch.device("mps")
    i = torch.arange(rows, device=device, dtype=torch.int64)[:, None]
    j = torch.arange(cols, device=device, dtype=torch.int64)[None, :]
    zero = torch.zeros((), device=device, dtype=torch.float32)
    g = torch.where((i * 7 + j * 3) % 13 == 0, ((i + j) % 5 + 1).to(torch.float32), zero)
    g[(rows * 3) // 4, cols // 3] = 1000.0
    if request["perturb"]:
        g = g * 1.01
    torch.mps.synchronize()
    return {"g": g, "m": None, "s": None}


def step(state):
    state["m"] = torch.amax(state["g"])
    state["s"] = torch.sum(state["g"])


def sync(state):
    torch.mps.synchronize()


def output(state):
    return np.array([state["m"].item(), state["s"].item()], dtype="<f4").tobytes()
