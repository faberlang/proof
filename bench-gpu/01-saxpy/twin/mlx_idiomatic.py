"""py-idiomatic / MLX: o = a * x + y as plain array expressions, evaluated lazily.

Each rep builds the expression and queues it with async_eval; sync blocks on the
last one. Eager MLX runs the multiply and the add as two kernels.
"""

import mlx.core as mx
import numpy as np

NUMERIC_MODE = "fast"
NOTES = {"precision": "f32 throughout, no TF32/bf16; MLX default (fast-math) compilation", "kernels_per_rep": "2 (multiply, add)"}


def versions():
    return {"mlx": mx.__version__}


def setup(request):
    n = request["params"]["n"]
    a = 2.02 if request["perturb"] else 2.0
    i = mx.arange(n, dtype=mx.int32)
    x = (i % 7).astype(mx.float32) * 0.25
    y = (i % 5).astype(mx.float32) * 0.5
    mx.eval(x, y)
    return {"a": a, "x": x, "y": y, "o": None}


def step(state):
    o = state["a"] * state["x"] + state["y"]
    mx.async_eval(o)
    state["o"] = o


def sync(state):
    mx.eval(state["o"])


def output(state):
    return np.array(state["o"], dtype="<f4").tobytes()
