"""particles expert route: Numba, one particle per iteration with the time loop inside (serial, and
parallel over particles with prange)."""
import numba
import numpy as np

BASELINES = {"": ("numpy", "numba")}


@numba.njit(cache=False)
def _run(x0, v0, k, xo, vo, steps):
    dt = np.float32(2.0 ** -10)
    hdt = np.float32(2.0 ** -11)
    hdt2 = np.float32(2.0 ** -21)
    half, one, two, zero = np.float32(0.5), np.float32(1.0), np.float32(2.0), np.float32(0.0)
    for p in range(x0.size):
        x, v, kp = x0[p], v0[p], k[p]
        for _ in range(steps):
            a = kp * (half - x)
            x = x + v * dt + a * hdt2
            a2 = kp * (half - x)
            v = v + (a + a2) * hdt
            if x < zero:
                x = -x
                v = -v
            elif x > one:
                x = two - x
                v = -v
        xo[p] = x
        vo[p] = v


@numba.njit(parallel=True, cache=False)
def _run_par(x0, v0, k, xo, vo, steps):
    dt = np.float32(2.0 ** -10)
    hdt = np.float32(2.0 ** -11)
    hdt2 = np.float32(2.0 ** -21)
    half, one, two, zero = np.float32(0.5), np.float32(1.0), np.float32(2.0), np.float32(0.0)
    for p in numba.prange(x0.size):
        x, v, kp = x0[p], v0[p], k[p]
        for _ in range(steps):
            a = kp * (half - x)
            x = x + v * dt + a * hdt2
            a2 = kp * (half - x)
            v = v + (a + a2) * hdt
            if x < zero:
                x = -x
                v = -v
            elif x > one:
                x = two - x
                v = -v
        xo[p] = x
        vo[p] = v


def prepare(inp):
    inp["_xo"] = np.empty_like(inp["x0"])
    inp["_vo"] = np.empty_like(inp["x0"])


def variants(inp):
    x0, v0, k, xo, vo, steps = inp["x0"], inp["v0"], inp["k"], inp["_xo"], inp["_vo"], inp["_steps"]

    def nb():
        _run(x0, v0, k, xo, vo, steps)
        return {"x": xo, "v": vo}

    def nb_par():
        _run_par(x0, v0, k, xo, vo, steps)
        return {"x": xo, "v": vo}

    return {"numba": ("", nb), "numba-parallel": ("", nb_par)}
