"""NumPy f64 oracle for case 05: y = W x, W is M x K.

Data: W(i, j) = ((7 i + 3 j) mod 11) / 4 - 1 and x(j) = ((5 j + 1) mod 13) / 8 - 3/4.
Entries are multiples of 1/4 and 1/8 of magnitude below 2, so every product and
partial sum (K up to a few thousand) is an exact f32 in any order.
"""

import numpy as np


def operands(m, k):
    i = np.arange(m, dtype=np.int64)[:, None]
    j = np.arange(k, dtype=np.int64)[None, :]
    w = ((i * 7 + j * 3) % 11) * 0.25 - 1.0
    x = ((np.arange(k, dtype=np.int64) * 5 + 1) % 13) * 0.125 - 0.75
    return w, x


def oracle(request):
    p = request["params"]
    w, x = operands(p["m"], p["k"])
    return (w @ x).astype("<f8").tobytes()
