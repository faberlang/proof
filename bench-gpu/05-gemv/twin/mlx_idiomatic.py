"""py-idiomatic / MLX: matrix-vector product `w @ x` (the vendor-library ceiling)."""

import mlx.core as mx
import numpy as np

NUMERIC_MODE = "fast"
NOTES = {"precision": "f32 operands and f32 accumulate", "kernels_per_rep": "1 (library GEMV)"}


def versions():
    return {"mlx": mx.__version__}


def setup(request):
    p = request["params"]
    m, k = p["m"], p["k"]
    i = mx.arange(m, dtype=mx.int32)[:, None]
    j = mx.arange(k, dtype=mx.int32)[None, :]
    w = ((i * 7 + j * 3) % 11).astype(mx.float32) * 0.25 - 1.0
    x = ((mx.arange(k, dtype=mx.int32) * 5 + 1) % 13).astype(mx.float32) * 0.125 - 0.75
    if request["perturb"]:
        x = x + 0.01
    mx.eval(w, x)
    return {"w": w, "x": x, "y": None}


def step(state):
    y = state["w"] @ state["x"]
    mx.async_eval(y)
    state["y"] = y


def sync(state):
    mx.eval(state["y"])


def output(state):
    return np.array(state["y"], dtype="<f4").tobytes()
