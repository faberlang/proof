"""NumPy f64 oracle for case 02: [max, sum] of an R x C grid.

Data: cell (i, j) is ((i + j) mod 5) + 1 when (7 i + 3 j) mod 13 is 0, else 0;
cell (3 R // 4, C // 3) is 1000. Cell values are whole numbers and the sum stays
below 2^24 (checked by the verify and perf sizes), so f32 reduction is exact in
any association order.
"""

import numpy as np


def grid(rows, cols):
    i = np.arange(rows, dtype=np.int64)[:, None]
    j = np.arange(cols, dtype=np.int64)[None, :]
    g = np.where((i * 7 + j * 3) % 13 == 0, ((i + j) % 5 + 1).astype(np.float64), 0.0)
    g[(rows * 3) // 4, cols // 3] = 1000.0
    return g


def oracle(request):
    p = request["params"]
    g = grid(p["rows"], p["cols"])
    assert g.sum() < 2**24
    return np.array([g.max(), g.sum()], dtype="<f8").tobytes()
