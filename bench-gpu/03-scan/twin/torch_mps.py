"""py-idiomatic / torch on MPS: torch.cumsum over a vector."""

import numpy as np
import torch

NUMERIC_MODE = "fast"
NOTES = {"precision": "f32 throughout; MPS has no TF32; torch default MPS math", "kernels_per_rep": "1 (cumsum)"}


def versions():
    return {"torch": torch.__version__}


def setup(request):
    n = request["params"]["n"]
    device = torch.device("mps")
    i = torch.arange(n, device=device, dtype=torch.int64)
    x = (i % 3 == 0).to(torch.float32) + (i % 7 == 0).to(torch.float32)
    if request["perturb"]:
        x = x + (i == 5).to(torch.float32)
    torch.mps.synchronize()
    return {"x": x, "y": None}


def step(state):
    state["y"] = torch.cumsum(state["x"], dim=0)


def sync(state):
    torch.mps.synchronize()


def output(state):
    return state["y"].cpu().numpy().astype("<f4").tobytes()
