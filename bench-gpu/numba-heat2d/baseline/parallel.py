"""Parallel Numba heat solver with deterministic exact row reductions."""
import numba
import numpy as np


@numba.njit(fastmath=False, parallel=True, cache=False)
def initialize(field):
    for row in numba.prange(1, field.shape[0] - 1):
        for col in range(1, field.shape[1] - 1):
            field[row, col] = (row*17 + col*31 + row*col*7 + 19) % 256


@numba.njit(fastmath=False, parallel=True, cache=False)
def advance(field, steps):
    next_field = np.zeros_like(field)
    sums = np.empty(steps, dtype=np.int64)
    row_totals = np.empty(field.shape[0], dtype=np.int64)

    for _ in range(steps):
        for row in numba.prange(1, field.shape[0] - 1):
            row_total = np.int64(0)
            for col in range(1, field.shape[1] - 1):
                north = np.int64(field[row - 1, col])
                south = np.int64(field[row + 1, col])
                west = np.int64(field[row, col - 1])
                east = np.int64(field[row, col + 1])
                value = (north + south + west + east) // 4
                next_field[row, col] = value
                row_total += value
            row_totals[row] = row_total

        total = np.int64(0)
        for row in range(1, field.shape[0] - 1):
            total += row_totals[row]
        sums[_] = total
        field, next_field = next_field, field

    return field, sums


@numba.njit(fastmath=False, parallel=True, cache=False)
def complete(rows, cols, steps):
    field = np.zeros((rows, cols), dtype=np.int32)
    initialize(field)
    field, sums = advance(field, steps)

    output = np.empty(steps + rows*cols, dtype=np.int64)
    output[:steps] = sums
    output[steps:] = field.ravel()
    return output
