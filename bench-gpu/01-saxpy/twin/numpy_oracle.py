"""NumPy f64 oracle for case 01: o = 2 x + y.

Data: x(i) = (i mod 7) / 4 and y(i) = (i mod 5) / 2, for i in [0, n). Both are
exact in f32, and so is every result, in any evaluation order.
"""

import numpy as np


def oracle(request):
    n = request["params"]["n"]
    i = np.arange(n, dtype=np.int64)
    x = (i % 7) * 0.25
    y = (i % 5) * 0.5
    return (2.0 * x + y).astype("<f8").tobytes()
