"""Serial fused production baseline: compiled loops, fastmath disabled."""
import numba
import numpy as np


@numba.njit(fastmath=False, parallel=False, cache=False)
def advance(a, steps):
    b = np.zeros_like(a)
    sums = np.empty(steps, dtype=np.int64)
    for step in range(steps):
        total = 0
        for r in range(1, a.shape[0] - 1):
            for c in range(1, a.shape[1] - 1):
                value = (a[r-1, c] + a[r+1, c] + a[r, c-1] + a[r, c+1]) // 4
                b[r, c] = value
                total += value
        sums[step] = total
        a, b = b, a
    return a, sums


@numba.njit(fastmath=False, parallel=False, cache=False)
def solve(initial, steps):
    return advance(initial.copy(), steps)


@numba.njit(fastmath=False, parallel=False, cache=False)
def complete(rows, cols, steps):
    a = np.zeros((rows, cols), dtype=np.int32)
    for r in range(1, rows - 1):
        for c in range(1, cols - 1):
            a[r, c] = (r*17+c*31+r*c*7+19) % 256
    field, sums = advance(a, steps)
    output = np.empty(steps + rows*cols, dtype=np.int64)
    output[:steps] = sums
    output[steps:] = field.ravel()
    return output
