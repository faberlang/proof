"""NumPy f64 oracle for case 07: the A2-shape microsim.

State u is an H x W field, u0(i, j) = ((7 i + 3 j) mod 16) / 16. With m = max(u):

    repeat S times:
        dt = 0.2 - 0.1 m
        b  = u + dt L(u)                    L(s) = 5-point Laplacian, edge cells repeat
        u  = 0.5 (u + b + dt L(b))                (neighbours clamp at the border)
        m  = max(u)

Output vector: u row-major (H x W), then the last dt, then the final m, in f64.
"""

import numpy as np


def laplace(s):
    p = np.pad(s, 1, mode="edge")
    return p[1:-1, 2:] + p[1:-1, :-2] + p[2:, 1:-1] + p[:-2, 1:-1] - 4.0 * s


def oracle(request):
    p = request["params"]
    h, w, steps = p["h"], p["w"], p["steps"]
    i = np.arange(h, dtype=np.int64)[:, None]
    j = np.arange(w, dtype=np.int64)[None, :]
    u = ((i * 7 + j * 3) % 16) / 16.0
    m = u.max()
    dt = 0.0
    for _ in range(steps):
        dt = 0.2 - 0.1 * m
        b = u + dt * laplace(u)
        u = 0.5 * (u + b + dt * laplace(b))
        m = u.max()
    return np.concatenate([u.ravel(), [dt, m]]).astype("<f8").tobytes()
