"""sum-reduce routes: NumPy's own `sum` is the expert (pairwise, f32); also NumPy with an f64
accumulator (`dtype=float64`), math.fsum (the exact reference, as a timed variant), and Numba
sequential f32 and f64 accumulation (what a naive compiled loop does)."""
import math

import numba
import numpy as np

BASELINES = {"": ("numpy", "numpy"), "noreset": ("numpy", "numpy")}


@numba.njit(cache=False)
def _seq32(x):
    s = np.float32(0.0)
    for i in range(x.size):
        s += x[i]
    return s


@numba.njit(cache=False)
def _seq64(x):
    s = 0.0
    for i in range(x.size):
        s += x[i]
    return s


def variants(inp):
    x = inp["x"]

    return {
        "numpy-f64acc": ("", lambda: {"s": np.array([np.sum(x, dtype=np.float64)])}),
        "fsum": ("", lambda: {"s": np.array([math.fsum(x)])}),
        "numba-seq-f32": ("", lambda: {"s": np.array([_seq32(x)], dtype=np.float32)}),
        "numba-seq-f64": ("", lambda: {"s": np.array([_seq64(x)])}),
    }
