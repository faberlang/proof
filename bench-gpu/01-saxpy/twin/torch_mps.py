"""py-idiomatic / torch on MPS: o = a * x + y as eager tensor expressions."""

import numpy as np
import torch

NUMERIC_MODE = "fast"
NOTES = {"precision": "f32 throughout; MPS has no TF32; torch default MPS math", "kernels_per_rep": "2 (multiply, add)"}


def versions():
    return {"torch": torch.__version__}


def setup(request):
    n = request["params"]["n"]
    a = 2.02 if request["perturb"] else 2.0
    device = torch.device("mps")
    i = torch.arange(n, device=device, dtype=torch.int64)
    x = (i % 7).to(torch.float32) * 0.25
    y = (i % 5).to(torch.float32) * 0.5
    torch.mps.synchronize()
    return {"a": a, "x": x, "y": y, "o": None}


def step(state):
    state["o"] = state["a"] * state["x"] + state["y"]


def sync(state):
    torch.mps.synchronize()


def output(state):
    return state["o"].cpu().numpy().astype("<f4").tobytes()
