"""NumPy f64 oracle for case 09: a three-point clamped stencil of a copied vector.

Data: src(i) = (3 i + 1) mod 17. The program copies src, then writes
dst(i) = dup(i - 1) + dup(i) + dup(i + 1) with the neighbours clamped at both
ends. Values are small whole numbers, so f32 equals f64 exactly and the output
is byte-identical for every partition count.
"""

import numpy as np


def oracle(request):
    n = request["params"]["n"]
    src = ((np.arange(n, dtype=np.int64) * 3 + 1) % 17).astype(np.float64)
    padded = np.pad(src, 1, mode="edge")
    return (padded[:-2] + padded[1:-1] + padded[2:]).astype("<f8").tobytes()
