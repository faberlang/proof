"""Idiomatic NumPy baseline: `np.dot`, the BLAS ddot path."""
import numpy as np


def make_inputs(n):
    """Deterministic shared inputs, constructed exactly as the contract states."""
    i = np.arange(n, dtype=np.int64)
    a = ((i * 1103515245 + 12345) % 16 - 8) / 4.0
    b = ((i * 2654435761 + 987654321) % 16 - 8) / 4.0
    return a.astype(np.float64), b.astype(np.float64)


def dot(a, b):
    """The timed workload: one complete float64 dot product."""
    return np.dot(a, b)


def complete(n):
    """One complete solve returning the scalar as a Python float."""
    a, b = make_inputs(n)
    return float(dot(a, b))
