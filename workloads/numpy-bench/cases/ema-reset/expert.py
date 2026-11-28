"""ema-reset expert routes: a Numba f32 loop (reset), and for the no-reset reference point a Numba
loop plus scipy.signal.lfilter (the filter has no reset, so it has no reset form)."""
import numba
import numpy as np
from scipy.signal import lfilter

BASELINES = {"": ("numpy", "numba"), "noreset": (None, "lfilter-noreset")}


@numba.njit(cache=False)
def _ema(x, y, thr):
    prev = np.float32(0.0)
    alpha = np.float32(0.125)
    for i in range(x.size):
        xi = x[i]
        if abs(xi) > thr:
            prev = xi
        else:
            prev = prev + alpha * (xi - prev)
        y[i] = prev


def prepare(inp):
    inp["_y"] = np.empty_like(inp["x"])
    inp["_yn"] = np.empty_like(inp["x"])


def variants(inp):
    x = inp["x"]
    thr = np.float32(2.0)
    big = np.float32(1e30)

    def nb():
        _ema(x, inp["_y"], thr)
        return {"y": inp["_y"]}

    def nb_nr():
        _ema(x, inp["_yn"], big)
        return {"yn": inp["_yn"]}

    def lf():
        return {"yn": lfilter(np.array([0.125], dtype=np.float32),
                              np.array([1.0, -0.875], dtype=np.float32), x)}

    return {"numba": ("", nb), "numba-noreset": ("noreset", nb_nr), "lfilter-noreset": ("noreset", lf)}
