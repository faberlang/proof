"""Independent O(N²) DFT oracle and strict complete-output validation."""
import math
import sys


def direct_dft(rows):
    n = len(rows[0])
    return [[complex(math.fsum(x * math.cos(-math.tau * k * j / n)
                              for j, x in enumerate(row)),
                     math.fsum(x * math.sin(-math.tau * k * j / n)
                               for j, x in enumerate(row)))
             for k in range(n)] for row in rows]


def bounds(rows):
    # Conservative absolute forward-error envelope at small N: DFT phase
    # formation/trig plus summation and log2(N) butterfly roundoff. No relative
    # tolerance hides near-zero bins. This is NOT qualified for large N yet.
    n = len(rows[0])
    return [128 * sys.float_info.epsilon * n * max(1, math.fsum(map(abs, row)))
            for row in rows]


def check(actual, expected, rows):
    if len(actual) != len(expected):
        raise ValueError('batch count')
    maximum = 0.0
    for arow, erow, bound in zip(actual, expected, bounds(rows), strict=True):
        if len(arow) != len(erow):
            raise ValueError('coefficient count')
        for a, e in zip(arow, erow, strict=True):
            if not (math.isfinite(a.real) and math.isfinite(a.imag)):
                raise ValueError('non-finite output')
            error = max(abs(a.real - e.real), abs(a.imag - e.imag))
            if error > bound:
                raise ValueError(f'coefficient error {error} exceeds {bound}')
            maximum = max(maximum, error)
    return maximum


def parse_faber(text, batch, n):
    lines = text.splitlines()
    if len(lines) != batch * n:
        raise ValueError('output count')
    result = [[0j] * n for _ in range(batch)]
    for index, line in enumerate(lines):
        r, k, real, imag = line.split(',')
        row, coefficient = divmod(index, n)
        if (int(r), int(k)) != (row, coefficient):
            raise ValueError('ordering or duplicate coefficient')
        result[row][coefficient] = complex(float(real), float(imag))
    return result
