"""py-compiled / MLX: the same step under mx.compile, one compiled call per step."""

import mlx.core as mx
import numpy as np

NUMERIC_MODE = "fast"
NOTES = {"precision": "f32 throughout; MLX default (fast-math) compilation", "kernels_per_rep_step": "compiled step function (fused by mx.compile)"}


def versions():
    return {"mlx": mx.__version__}


def laplace(s):
    p = mx.pad(s, [(1, 1), (1, 1)], mode="edge")
    return p[1:-1, 2:] + p[1:-1, :-2] + p[2:, 1:-1] + p[:-2, 1:-1] - 4.0 * s


def initial(h, w):
    i = mx.arange(h, dtype=mx.int32)[:, None]
    j = mx.arange(w, dtype=mx.int32)[None, :]
    return ((i * 7 + j * 3) % 16).astype(mx.float32) / 16.0


def setup(request):
    p = request["params"]
    k = 0.11 if request["perturb"] else 0.1

    def advance(u, m):
        dt = 0.2 - k * m
        b = u + dt * laplace(u)
        u = 0.5 * (u + b + dt * laplace(b))
        return u, mx.max(u), dt

    mx.eval(initial(p["h"], p["w"]))
    return {"h": p["h"], "w": p["w"], "steps": p["steps"], "advance": mx.compile(advance), "u": None, "m": None, "dt": None}


def step(state):
    u = initial(state["h"], state["w"])
    m = mx.max(u)
    dt = m
    for _ in range(state["steps"]):
        u, m, dt = state["advance"](u, m)
        mx.async_eval(u, m)
    state["u"], state["m"], state["dt"] = u, m, dt


def sync(state):
    mx.eval(state["u"], state["m"], state["dt"])


def output(state):
    out = np.concatenate([np.array(state["u"]).ravel(), [float(state["dt"].item()), float(state["m"].item())]])
    return out.astype("<f4").tobytes()
