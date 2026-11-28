"""py-idiomatic / MLX: mx.cumsum over a vector, queued per rep."""

import mlx.core as mx
import numpy as np

NUMERIC_MODE = "fast"
NOTES = {"precision": "f32 throughout; MLX default (fast-math) compilation", "kernels_per_rep": "1 (cumsum, scan primitive)"}


def versions():
    return {"mlx": mx.__version__}


def setup(request):
    n = request["params"]["n"]
    i = mx.arange(n, dtype=mx.int32)
    x = (i % 3 == 0).astype(mx.float32) + (i % 7 == 0).astype(mx.float32)
    if request["perturb"]:
        x = x + (i == 5).astype(mx.float32)
    mx.eval(x)
    return {"x": x, "y": None}


def step(state):
    y = mx.cumsum(state["x"])
    mx.async_eval(y)
    state["y"] = y


def sync(state):
    mx.eval(state["y"])


def output(state):
    return np.array(state["y"], dtype="<f4").tobytes()
