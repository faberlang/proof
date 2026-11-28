"""py-compiled / MLX: the same expression under mx.compile (one fused kernel)."""

import mlx.core as mx
import numpy as np

NUMERIC_MODE = "fast"
NOTES = {"precision": "f32 throughout, no TF32/bf16; MLX default (fast-math) compilation", "kernels_per_rep": "1 (fused by mx.compile)"}


def versions():
    return {"mlx": mx.__version__}


def setup(request):
    n = request["params"]["n"]
    a = 2.02 if request["perturb"] else 2.0
    i = mx.arange(n, dtype=mx.int32)
    x = (i % 7).astype(mx.float32) * 0.25
    y = (i % 5).astype(mx.float32) * 0.5
    mx.eval(x, y)
    return {"fn": mx.compile(lambda u, v: a * u + v), "x": x, "y": y, "o": None}


def step(state):
    o = state["fn"](state["x"], state["y"])
    mx.async_eval(o)
    state["o"] = o


def sync(state):
    mx.eval(state["o"])


def output(state):
    return np.array(state["o"], dtype="<f4").tobytes()
