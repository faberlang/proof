"""stencil-branch expert routes: Numba (parallel over rows, the whole time loop inside), and
scipy.ndimage for the neighbour sum (`convolve` with a 4-neighbour kernel, wrap mode) followed by the
NumPy select.  The ndimage sum accumulates in double and rounds once, so it is not bit-identical to the
f32 order of the recurrence; the harness reports whether that matters."""
import numba
import numpy as np
from scipy import ndimage

BASELINES = {"": ("numpy", "numba-parallel")}
Q, HALF, C9, C1 = np.float32(0.25), np.float32(0.5), np.float32(0.9), np.float32(0.1)


@numba.njit(parallel=True, cache=False)
def _run(a0, steps, a, b):
    n = a0.shape[0]
    q, half, c9, c1 = np.float32(0.25), np.float32(0.5), np.float32(0.9), np.float32(0.1)
    for i in numba.prange(n):
        for j in range(n):
            a[i, j] = a0[i, j]
    for _ in range(steps):
        for i in numba.prange(n):
            for j in range(n):
                c = a[i, j]
                avg = ((a[(i - 1) % n, j] + a[(i + 1) % n, j]) + (a[i, (j - 1) % n] + a[i, (j + 1) % n])) * q
                if avg > half:
                    b[i, j] = c + (avg - c) * q
                else:
                    b[i, j] = c * c9 + avg * c1
        a, b = b, a
    return a


@numba.njit(cache=False)
def _run_serial(a0, steps, a, b):
    n = a0.shape[0]
    q, half, c9, c1 = np.float32(0.25), np.float32(0.5), np.float32(0.9), np.float32(0.1)
    a[:] = a0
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


def prepare(inp):
    inp["_b1"] = np.empty_like(inp["a"])
    inp["_b2"] = np.empty_like(inp["a"])


def variants(inp):
    a0, steps, b1, b2 = inp["a"], inp["_steps"], inp["_b1"], inp["_b2"]
    k = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.float32)

    def nb_par():
        return {"o": _run(a0, steps, b1, b2)}

    def nb_ser():
        return {"o": _run_serial(a0, steps, b1, b2)}

    def nd():
        a = a0
        for _ in range(steps):
            avg = ndimage.convolve(a, k, mode="wrap") * Q
            a = np.where(avg > HALF, a + (avg - a) * Q, a * C9 + avg * C1)
        return {"o": a}

    return {"numba": ("", nb_ser), "numba-parallel": ("", nb_par), "ndimage": ("", nd)}
