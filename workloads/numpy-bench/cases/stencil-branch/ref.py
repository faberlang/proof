"""stencil-branch: a diffusion step with a per-cell branch on the neighbourhood, on a periodic
2048 x 2048 f32 grid, 100 steps.  With avg = ((up + down) + (left + right)) * 0.25 and c the centre:
    avg > 0.5:  new = c + (avg - c) * 0.25      else:  new = c * 0.9 + avg * 0.1
(all convex combinations, so the grid stays in [0, 1)).  Expected to favour Faber: natural NumPy
builds four rolled copies per step and evaluates both branches over the whole grid (about a dozen
passes over 16 MB arrays per step); a fused cell update touches the grid once.
Input: uniform [0, 1) (stream 61).  Reference: the same f32 recurrence as a Numba scalar loop in the
same operation order (a float64 reference would flip the threshold branch on a few cells over 100
steps and fail every f32 variant, as in `particles`)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import nbcommon as C  # noqa: E402

NAME = "stencil-branch"
FULL = dict(n=2048, steps=100)
SANITY = dict(n=64, steps=100)
FABER_REWRITE = {"2048": "64"}
FABER_TAGS = {"S": "o"}
FILES = ["a"]
PY_REPS = 2
Q, HALF, C9, C1 = np.float32(0.25), np.float32(0.5), np.float32(0.9), np.float32(0.1)


def inputs(n, steps):
    return {"a": (C.uniform(n * n, 61, -1) + np.float32(0.5)).reshape(n, n), "_steps": steps}


def step_np(a):
    u, d = np.roll(a, 1, 0), np.roll(a, -1, 0)
    l, r = np.roll(a, 1, 1), np.roll(a, -1, 1)
    avg = ((u + d) + (l + r)) * Q
    return np.where(avg > HALF, a + (avg - a) * Q, a * C9 + avg * C1)


def natural(inp):
    a = inp["a"]
    for _ in range(inp["_steps"]):
        a = step_np(a)
    return {"o": a}


def reference64(inp):
    import numba

    @numba.njit
    def run(a0, steps):
        n = a0.shape[0]
        a = a0.copy()
        b = np.empty_like(a)
        q, half, c9, c1 = np.float32(0.25), np.float32(0.5), np.float32(0.9), np.float32(0.1)
        for _ in range(steps):
            for i in range(n):
                for j in range(n):
                    c = a[i, j]
                    avg = ((a[(i - 1) % n, j] + a[(i + 1) % n, j]) + (a[i, (j - 1) % n] + a[i, (j + 1) % n])) * q
                    if avg > half:
                        b[i, j] = c + (avg - c) * q
                    else:
                        b[i, j] = c * c9 + avg * c1
            a, b = b, a
        return a

    return {"o": run(inp["a"], inp["_steps"]).astype(np.float64)}
