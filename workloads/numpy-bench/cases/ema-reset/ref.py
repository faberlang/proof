"""ema-reset: exponential moving average (alpha = 1/8) over 10^7 f32 that restarts at the current
sample whenever |x| exceeds 2.0.  Expected to favour Faber: natural NumPy has no vector form and needs a
Python loop.  Input: base noise in [-1, 1) (stream 11), x4 on about 1 sample in 1024 (stream 12).
The recurrence is y[i] = x[i] if |x[i]| > thr else y[i-1] + 0.125 * (x[i] - y[i-1]), y[-1] = 0, in f32.
The no-reset variant (thr = 1e30) is the reference point for scipy.signal.lfilter."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import nbcommon as C  # noqa: E402

NAME = "ema-reset"
FULL = dict(n=10_000_000)
SANITY = dict(n=4096)
FABER_REWRITE = {"10000000": "4096"}
FABER_TAGS = {"S": "y", "SN": "yn"}
FILES = ["x"]
PY_REPS = 3
THR = 2.0


def inputs(n):
    base = C.uniform(n, 11, 0)
    spike = ((C.hash_stream(n, 12) >> np.uint32(8)) % np.uint32(1024)) == 0
    return {"x": np.where(spike, base * np.float32(4.0), base).astype(np.float32)}


def natural(inp):
    """The loop a NumPy user writes: scalar indexing, float32 scalars."""
    x = inp["x"]
    y = np.empty_like(x)
    prev = np.float32(0.0)
    alpha = np.float32(0.125)
    thr = np.float32(THR)
    for i in range(x.size):
        xi = x[i]
        if abs(xi) > thr:
            prev = xi
        else:
            prev = prev + alpha * (xi - prev)
        y[i] = prev
    return {"y": y}


def _ema64(x, thr):
    y = np.empty(x.size, dtype=np.float64)
    prev = 0.0
    for i in range(x.size):
        xi = float(x[i])
        prev = xi if abs(xi) > thr else prev + 0.125 * (xi - prev)
        y[i] = prev
    return y


def reference64(inp):
    """float64 recurrence in Numba (the same loop in float64); `selfcheck` ties it to pure Python."""
    import numba

    @numba.njit
    def run(x, thr):
        y = np.empty(x.size, dtype=np.float64)
        prev = 0.0
        for i in range(x.size):
            xi = float(x[i])
            if abs(xi) > thr:
                prev = xi
            else:
                prev = prev + 0.125 * (xi - prev)
            y[i] = prev
        return y

    x = inp["x"]
    return {"y": run(x, THR), "yn": run(x, 1e30)}


def selfcheck(inp, ref64):
    """Pure-Python float64 on a prefix against the Numba float64 reference."""
    k = min(200_000, inp["x"].size)
    p = _ema64(inp["x"][:k], THR)
    return bool(np.array_equal(p, ref64["y"][:k]))
