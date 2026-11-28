"""py-idiomatic / MLX: mx.matmul on f32 operands (the vendor-library ceiling)."""

import mlx.core as mx
import numpy as np

NUMERIC_MODE = "fast"
NOTES = {"precision": "f32 operands and f32 accumulate (no TF32/bf16/f16 path in this call)", "kernels_per_rep": "1 (library GEMM)"}


def versions():
    return {"mlx": mx.__version__}


def setup(request):
    p = request["params"]
    m, k, n = p["m"], p["k"], p["n"]
    i = mx.arange(m, dtype=mx.int32)[:, None]
    j = mx.arange(k, dtype=mx.int32)[None, :]
    a = ((i * 7 + j * 3) % 11).astype(mx.float32) * 0.25 - 1.0
    i = mx.arange(k, dtype=mx.int32)[:, None]
    j = mx.arange(n, dtype=mx.int32)[None, :]
    b = ((i * 5 + j * 2 + 1) % 13).astype(mx.float32) * 0.125 - 0.75
    if request["perturb"]:
        b = b + 0.01
    mx.eval(a, b)
    return {"a": a, "b": b, "c": None}


def step(state):
    c = mx.matmul(state["a"], state["b"])
    mx.async_eval(c)
    state["c"] = c


def sync(state):
    mx.eval(state["c"])


def output(state):
    return np.array(state["c"], dtype="<f4").tobytes()
