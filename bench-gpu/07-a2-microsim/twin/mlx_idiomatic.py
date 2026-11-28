"""py-idiomatic / MLX: the microsim as a Python loop of array expressions.

Every step is a handful of framework ops (pad, slices, adds, a max reduction)
queued with async_eval, with no host read between steps. dt is a device scalar.
"""

import mlx.core as mx
import numpy as np

NUMERIC_MODE = "fast"
NOTES = {"precision": "f32 throughout; MLX default (fast-math) compilation", "kernels_per_rep_step": "about 20 framework ops per step, eager"}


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
    state = {"h": p["h"], "w": p["w"], "steps": p["steps"], "k": 0.11 if request["perturb"] else 0.1}
    state["u"], state["m"], state["dt"] = None, None, None
    mx.eval(initial(p["h"], p["w"]))
    return state


def step(state):
    u = initial(state["h"], state["w"])
    m = mx.max(u)
    dt = m
    for _ in range(state["steps"]):
        dt = 0.2 - state["k"] * m
        b = u + dt * laplace(u)
        u = 0.5 * (u + b + dt * laplace(b))
        m = mx.max(u)
        mx.async_eval(u, m)
    state["u"], state["m"], state["dt"] = u, m, dt


def sync(state):
    mx.eval(state["u"], state["m"], state["dt"])


def output(state):
    out = np.concatenate([np.array(state["u"]).ravel(), [float(state["dt"].item()), float(state["m"].item())]])
    return out.astype("<f4").tobytes()
