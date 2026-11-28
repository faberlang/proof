"""py-idiomatic / torch on MPS: torch.softmax and torch.nn.functional.rms_norm."""

import numpy as np
import torch

NUMERIC_MODE = "fast"
NOTES = {"precision": "f32 throughout; torch default MPS math", "kernels_per_rep": "softmax kernel plus rms_norm (kernel count as dispatched by torch 2.8)"}
EPS = 1e-5


def versions():
    return {"torch": torch.__version__}


def setup(request):
    p = request["params"]
    t, d = p["t"], p["d"]
    device = torch.device("mps")
    i = torch.arange(t, device=device, dtype=torch.int64)[:, None]
    j = torch.arange(d, device=device, dtype=torch.int64)[None, :]
    x = ((i * 7 + j * 3) % 13).to(torch.float32) * 0.25 - 1.5
    w = ((torch.arange(d, device=device, dtype=torch.int64) * 5) % 9).to(torch.float32) * 0.125 + 0.5
    if request["perturb"]:
        w = w * 1.01
    torch.mps.synchronize()
    return {"x": x, "w": w, "p": None, "n": None, "d": d}


def step(state):
    state["p"] = torch.softmax(state["x"], dim=-1)
    state["n"] = torch.nn.functional.rms_norm(state["x"], (state["d"],), state["w"], EPS)


def sync(state):
    torch.mps.synchronize()


def output(state):
    both = np.concatenate([state["p"].cpu().numpy().ravel(), state["n"].cpu().numpy().ravel()])
    return both.astype("<f4").tobytes()
