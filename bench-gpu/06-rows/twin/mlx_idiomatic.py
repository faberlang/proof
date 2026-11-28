"""py-idiomatic / MLX: mx.softmax and the fused mx.fast.rms_norm, queued per rep."""

import mlx.core as mx
import numpy as np

NUMERIC_MODE = "fast"
NOTES = {"precision": "f32 throughout; MLX default (fast-math) compilation; rms_norm is MLX's fused kernel", "kernels_per_rep": "2 (softmax, fast.rms_norm)"}
EPS = 1e-5


def versions():
    return {"mlx": mx.__version__}


def setup(request):
    p = request["params"]
    t, d = p["t"], p["d"]
    i = mx.arange(t, dtype=mx.int32)[:, None]
    j = mx.arange(d, dtype=mx.int32)[None, :]
    x = ((i * 7 + j * 3) % 13).astype(mx.float32) * 0.25 - 1.5
    w = ((mx.arange(d, dtype=mx.int32) * 5) % 9).astype(mx.float32) * 0.125 + 0.5
    if request["perturb"]:
        w = w * 1.01
    mx.eval(x, w)
    return {"x": x, "w": w, "p": None, "n": None}


def step(state):
    p = mx.softmax(state["x"], axis=-1)
    n = mx.fast.rms_norm(state["x"], state["w"], EPS)
    mx.async_eval(p, n)
    state["p"], state["n"] = p, n


def sync(state):
    mx.eval(state["p"], state["n"])


def output(state):
    return np.concatenate([np.array(state["p"]).ravel(), np.array(state["n"]).ravel()]).astype("<f4").tobytes()
