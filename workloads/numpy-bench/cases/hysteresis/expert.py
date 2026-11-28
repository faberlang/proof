"""hysteresis expert routes: a Numba loop (the named expert), and the vectorised NumPy form built
from a running maximum (forward-fill of the last set-or-reset marker)."""
import numba
import numpy as np

BASELINES = {"": ("numpy", "numba")}


@numba.njit(cache=False)
def _detect(x, hi, lo, starts):
    on = False
    c = 0
    for i in range(x.size):
        xi = x[i]
        if on:
            if xi < lo:
                on = False
        elif xi > hi:
            on = True
            starts[c] = i
            c += 1
    return c


def prepare(inp):
    inp["_starts"] = np.empty(inp["x"].size // 2 + 1, dtype=np.int64)


def variants(inp):
    x = inp["x"]
    hi, lo = np.float32(0.9), np.float32(-0.9)
    buf = inp["_starts"]

    def nb():
        c = _detect(x, hi, lo, buf)
        s = buf[:c]
        return {"c": np.array([c], dtype=np.int64), "sum": np.array([s.sum()], dtype=np.int64), "st": s}

    def ffill():
        n = x.size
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
        s = np.flatnonzero(state & ~prev)
        return {"c": np.array([s.size], dtype=np.int64), "sum": np.array([s.sum()], dtype=np.int64), "st": s}

    return {"numba": ("", nb), "numpy-ffill": ("", ffill)}
