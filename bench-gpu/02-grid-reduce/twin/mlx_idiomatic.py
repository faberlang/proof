"""py-idiomatic / MLX: mx.max and mx.sum over the whole grid, queued per rep."""

import mlx.core as mx
import numpy as np

NUMERIC_MODE = "fast"
NOTES = {"precision": "f32 throughout; MLX default (fast-math) compilation", "kernels_per_rep": "2 (max, sum)"}


def versions():
    return {"mlx": mx.__version__}


def setup(request):
    p = request["params"]
    rows, cols = p["rows"], p["cols"]
    i = mx.arange(rows, dtype=mx.int32)[:, None]
    j = mx.arange(cols, dtype=mx.int32)[None, :]
    g = mx.where((i * 7 + j * 3) % 13 == 0, ((i + j) % 5 + 1).astype(mx.float32), mx.array(0.0))
    g[(rows * 3) // 4, cols // 3] = 1000.0
    if request["perturb"]:
        g = g * 1.01
    mx.eval(g)
    return {"g": g, "m": None, "s": None}


def step(state):
    m = mx.max(state["g"])
    s = mx.sum(state["g"])
    mx.async_eval(m, s)
    state["m"], state["s"] = m, s


def sync(state):
    mx.eval(state["m"], state["s"])


def output(state):
    return np.array([state["m"].item(), state["s"].item()], dtype="<f4").tobytes()
