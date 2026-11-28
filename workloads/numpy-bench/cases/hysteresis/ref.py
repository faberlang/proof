"""hysteresis: an event detector with hysteresis over 10^7 f32 samples in [-1, 1).  The state is
off at the start; it turns on when x > HI (0.9), turns off when x < LO (-0.9), and each turn-on is
an event whose start index is recorded.  Expected to favour Faber: the natural NumPy form is a
Python loop (the state depends on the previous state).  The outputs are integers, compared
exactly: the event count `c`, the sum of the start indices `sum`, and the start-index array `st`.
(A vectorised NumPy form exists: because HI > LO the on and off conditions are exclusive, so the
state is the last set-or-reset marker forward-filled with a running maximum; it is the
`numpy-ffill` expert variant.)"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import nbcommon as C  # noqa: E402

NAME = "hysteresis"
FULL = dict(n=10_000_000)
SANITY = dict(n=4096)
FABER_REWRITE = {"10000000": "4096"}
FABER_TAGS = {"C": "c", "SUM": "sum", "ST": "st"}
FILES = ["x"]
PY_REPS = 3
HI, LO = 0.9, -0.9


def inputs(n):
    return {"x": C.uniform(n, 41, 0)}


def _pack(starts):
    starts = np.asarray(starts, dtype=np.int64)
    return {"c": np.array([starts.size], dtype=np.int64), "sum": np.array([starts.sum()], dtype=np.int64), "st": starts}


def natural(inp):
    x = inp["x"]
    hi, lo = np.float32(HI), np.float32(LO)
    starts = []
    on = False
    for i in range(x.size):
        xi = x[i]
        if on:
            if xi < lo:
                on = False
        elif xi > hi:
            on = True
            starts.append(i)
    return _pack(starts)


def reference64(inp):
    """The exact answer by the vectorised forward-fill form (integers; selfcheck ties it to the loop)."""
    x = inp["x"]
    return _pack(_ffill(x))


def _ffill(x):
    n = x.size
    hi, lo = np.float32(HI), np.float32(LO)
    setm = x > hi
    mark = setm | (x < lo)
    idx = np.where(mark, np.arange(n, dtype=np.int64), -1)
    np.maximum.accumulate(idx, out=idx)
    state = np.zeros(n, dtype=bool)
    ok = idx >= 0
    state[ok] = setm[idx[ok]]
    prev = np.empty(n, dtype=bool)
    prev[0] = False
    prev[1:] = state[:-1]
    return np.flatnonzero(state & ~prev)


def selfcheck(inp, ref64):
    """The plain Python loop on a prefix against the forward-fill reference on the same prefix."""
    k = min(300_000, inp["x"].size)
    p = natural({"x": inp["x"][:k]})
    return bool(np.array_equal(p["st"], _pack(_ffill(inp["x"][:k]))["st"]))
