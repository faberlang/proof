"""particles: 128 independent particles, 100,000 velocity-Verlet steps (dt = 2^-10) in a harmonic
well a = k * (0.5 - x) with reflecting walls at 0 and 1.  Expected to favour Faber: each step is a
handful of operations on a 128-element array, so natural NumPy pays the per-call overhead of about a
dozen array operations 100,000 times; a compiled loop (or one device lane per particle with the time
loop inside the lane) pays none of it.

Per step, in f32 with exactly this operation order (all constants are powers of two):
    a  = k * (0.5 - x);   x = (x + v * dt) + a * (dt*dt/2);   a2 = k * (0.5 - x)
    v  = v + (a + a2) * (dt/2)
    if x < 0:  x = -x, v = -v     elif x > 1:  x = 2 - x, v = -v
Inputs: x0 in [0, 1) (stream 31), v0 in [-1, 1) (stream 32), k in [1, 3) (stream 33).  Output: final
x and v.  Correctness: the reference is the f32 recurrence itself in Numba (see `reference64` for why a
float64 version cannot be the reference), at the repo tolerance."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import nbcommon as C  # noqa: E402

NAME = "particles"
FULL = dict(n=128, steps=100_000)
SANITY = dict(n=128, steps=200)
FABER_REWRITE = {"100000": "200"}
FABER_TAGS = {"SX": "x", "SV": "v"}
FILES = ["x0", "v0", "k"]
PY_REPS = 3
DT = np.float32(2.0 ** -10)
HDT = np.float32(2.0 ** -11)
HDT2 = np.float32(2.0 ** -21)


def inputs(n, steps):
    return {"x0": C.uniform(n, 31, -1) + np.float32(0.5), "v0": C.uniform(n, 32, 0),
            "k": C.uniform(n, 33, 0) + np.float32(2.0), "_steps": steps}


def natural(inp):
    """What a NumPy user writes: arrays of 128, one NumPy call per operation, a Python time loop."""
    x, v, k = inp["x0"].copy(), inp["v0"].copy(), inp["k"]
    half = np.float32(0.5)
    one, two, zero = np.float32(1.0), np.float32(2.0), np.float32(0.0)
    for _ in range(inp["_steps"]):
        a = k * (half - x)
        x = x + v * DT + a * HDT2
        a2 = k * (half - x)
        v = v + (a + a2) * HDT
        lo = x < zero
        x = np.where(lo, -x, x)
        v = np.where(lo, -v, v)
        hi = x > one
        x = np.where(hi, two - x, x)
        v = np.where(hi, -v, v)
    return {"x": x, "v": v}


def reference64(inp):
    """The reference is the f32 recurrence itself, written as a scalar loop per particle in Numba
    (the same operations in the same order, no fused multiply-add).  A float64 version is NOT the
    reference: the wall-bounce decisions make the trajectory sensitive to the last bit of rounding
    (see `f64_deviation`, which the README reports), so after 10^5 steps f32 and f64 differ by O(0.1)
    on some particles, for every variant including NumPy itself."""
    import numba

    @numba.njit
    def run(x0, v0, k, xo, vo, steps):
        dt, hdt, hdt2 = np.float32(2.0 ** -10), np.float32(2.0 ** -11), np.float32(2.0 ** -21)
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

    xo = np.empty_like(inp["x0"])
    vo = np.empty_like(inp["x0"])
    run(inp["x0"], inp["v0"], inp["k"], xo, vo, inp["_steps"])
    return {"x": xo.astype(np.float64), "v": vo.astype(np.float64)}


def f64_deviation(inp):
    """The float64 recurrence (Numba) and the number of particles it disagrees with the f32 result on."""
    import numba

    @numba.njit
    def run(x0, v0, k, steps):
        n = x0.size
        xo = np.empty(n)
        vo = np.empty(n)
        dt, hdt, hdt2 = 2.0 ** -10, 2.0 ** -11, 2.0 ** -21
        for p in range(n):
            x, v, kp = float(x0[p]), float(v0[p]), float(k[p])
            for _ in range(steps):
                a = kp * (0.5 - x)
                x = x + v * dt + a * hdt2
                a2 = kp * (0.5 - x)
                v = v + (a + a2) * hdt
                if x < 0.0:
                    x = -x
                    v = -v
                elif x > 1.0:
                    x = 2.0 - x
                    v = -v
            xo[p] = x
            vo[p] = v
        return xo, vo

    xo, vo = run(inp["x0"], inp["v0"], inp["k"], inp["_steps"])
    r = reference64(inp)
    d = np.abs(xo - r["x"])
    return dict(max_abs_x=float(d.max()), n_over_1e3=int((d > 1e-3).sum()), n_over_1e5=int((d > 1e-5).sum()), n=int(d.size))
