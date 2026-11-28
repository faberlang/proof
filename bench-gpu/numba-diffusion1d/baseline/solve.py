"""Serial fused production baseline: compiled loops, fastmath disabled.

The numba-heat2d baseline pattern transplanted to one dimension: the update
and the per-step sum are fused in one pass (a permitted schedule difference
from the Faber implementation's two-pass stencil/sum, recorded in the README).
"""
import numba
import numpy as np


@numba.njit(fastmath=False, parallel=False, cache=False)
def advance(a, steps):
    b = np.zeros_like(a)
    sums = np.empty(steps, dtype=np.int64)
    for step in range(steps):
        total = 0
        for i in range(1, a.shape[0] - 1):
            value = (a[i - 1] + a[i + 1]) // 2
            b[i] = value
            total += value
        sums[step] = total
        a, b = b, a
    return a, sums


@numba.njit(fastmath=False, parallel=False, cache=False)
def solve(initial_field, steps):
    return advance(initial_field.copy(), steps)


@numba.njit(fastmath=False, parallel=False, cache=False)
def complete(cells, steps):
    a = np.zeros(cells, dtype=np.int32)
    for i in range(1, cells - 1):
        a[i] = (31 * i + 7 * i * i + 19) % 256
    field, sums = advance(a, steps)
    output = np.empty(steps + cells, dtype=np.int64)
    output[:steps] = sums
    output[steps:] = field
    return output
