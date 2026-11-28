"""Idiomatic NumPy baseline: the vectorised `a + b` with a fresh output."""
import numpy as np


def make_inputs(n):
    """Deterministic shared inputs, constructed exactly as the contract states."""
    i = np.arange(n, dtype=np.int64)
    a = ((i * 1103515245 + 12345) % 8192 - 4096).astype(np.float32)
    b = ((i * 2654435761 + 987654321) % 8192 - 4096).astype(np.float32)
    return a, b


def add(a, b):
    """The timed workload: one fresh-output vectorised addition."""
    return a + b


def complete(n):
    """One complete solve returning the full output as Python floats."""
    a, b = make_inputs(n)
    return add(a, b).tolist()
