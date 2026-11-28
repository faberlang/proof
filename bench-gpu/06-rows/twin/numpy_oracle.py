"""NumPy f64 oracle for case 06: row softmax and rmsnorm of a T x D activation.

Data: x(i, j) = ((7 i + 3 j) mod 13) / 4 - 3/2 and the scale w(j) = ((5 j) mod 9) / 8 + 1/2.
Output vector: softmax(x) row-major (T x D) followed by rmsnorm(x) * w row-major
(T x D), where softmax is exp(x - rowmax) / rowsum and rmsnorm is
x / sqrt(mean(x^2) + 1e-5), all in f64.
"""

import numpy as np

EPS = 1e-5


def operands(t, d):
    i = np.arange(t, dtype=np.int64)[:, None]
    j = np.arange(d, dtype=np.int64)[None, :]
    x = ((i * 7 + j * 3) % 13) * 0.25 - 1.5
    w = ((np.arange(d, dtype=np.int64) * 5) % 9) * 0.125 + 0.5
    return x, w


def oracle(request):
    p = request["params"]
    x, w = operands(p["t"], p["d"])
    e = np.exp(x - x.max(axis=1, keepdims=True))
    softmax = e / e.sum(axis=1, keepdims=True)
    rms = x / np.sqrt((x * x).mean(axis=1, keepdims=True) + EPS) * w
    return np.concatenate([softmax.ravel(), rms.ravel()]).astype("<f8").tobytes()
