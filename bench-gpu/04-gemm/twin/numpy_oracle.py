"""NumPy f64 oracle for case 04: C = A B, row-major M x N.

Data: A(i, j) = ((7 i + 3 j) mod 11) / 4 - 1 and B(i, j) = ((5 i + 2 j + 1) mod 13) / 8 - 3/4.
Entries are multiples of 1/4 and 1/8 of magnitude below 2, so every product and
every partial sum for K up to 2048 is an exact f32 and the product does not depend
on the summation order.
"""

import numpy as np


def operands(m, k, n):
    i = np.arange(m, dtype=np.int64)[:, None]
    j = np.arange(k, dtype=np.int64)[None, :]
    a = ((i * 7 + j * 3) % 11) * 0.25 - 1.0
    i = np.arange(k, dtype=np.int64)[:, None]
    j = np.arange(n, dtype=np.int64)[None, :]
    b = ((i * 5 + j * 2 + 1) % 13) * 0.125 - 0.75
    return a, b


def oracle(request):
    p = request["params"]
    a, b = operands(p["m"], p["k"], p["n"])
    return (a @ b).astype("<f8").tobytes()
