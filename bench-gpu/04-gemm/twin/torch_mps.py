"""py-idiomatic / torch on MPS: torch.matmul on f32 operands (the vendor-library ceiling)."""

import numpy as np
import torch

NUMERIC_MODE = "fast"
NOTES = {"precision": "f32 operands; MPS has no TF32; torch.set_float32_matmul_precision('highest')", "kernels_per_rep": "1 (library GEMM)"}


def versions():
    return {"torch": torch.__version__}


def setup(request):
    p = request["params"]
    m, k, n = p["m"], p["k"], p["n"]
    torch.set_float32_matmul_precision("highest")
    device = torch.device("mps")
    i = torch.arange(m, device=device, dtype=torch.int64)[:, None]
    j = torch.arange(k, device=device, dtype=torch.int64)[None, :]
    a = ((i * 7 + j * 3) % 11).to(torch.float32) * 0.25 - 1.0
    i = torch.arange(k, device=device, dtype=torch.int64)[:, None]
    j = torch.arange(n, device=device, dtype=torch.int64)[None, :]
    b = ((i * 5 + j * 2 + 1) % 13).to(torch.float32) * 0.125 - 0.75
    if request["perturb"]:
        b = b + 0.01
    torch.mps.synchronize()
    return {"a": a, "b": b, "c": None}


def step(state):
    state["c"] = torch.matmul(state["a"], state["b"])


def sync(state):
    torch.mps.synchronize()


def output(state):
    return state["c"].cpu().numpy().astype("<f4").tobytes()
