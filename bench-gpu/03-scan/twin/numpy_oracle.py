"""NumPy f64 oracle for case 03: inclusive prefix sum of n values.

Data: x(i) = [i mod 3 == 0] + [i mod 7 == 0], so 0, 1 or 2. Every prefix sum is a
whole number below 2^24 (about 0.48 n), so f32 scan is exact in any association
order for n up to 2^24.
"""

import numpy as np


def oracle(request):
    n = request["params"]["n"]
    i = np.arange(n, dtype=np.int64)
    x = (i % 3 == 0).astype(np.float64) + (i % 7 == 0).astype(np.float64)
    return np.cumsum(x).astype("<f8").tobytes()
