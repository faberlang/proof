"""Independent arbitrary-precision oracle; no NumPy or competitor imports."""
from pathlib import Path
import re


def expected(fixture):
    fields = Path(fixture).read_text().splitlines()
    if any(re.fullmatch(r"-?(0|[1-9][0-9]*)", v) is None for v in fields):
        raise ValueError("noncanonical integer fixture")
    values = list(map(int, fields))
    batch, length = values[:2]
    if batch < 1 or length < 1 or len(values) != 2 + (batch + 1) * length:
        raise ValueError("fixture shape mismatch")
    b, flat = values[2:2 + length], values[2 + length:]
    if any(abs(v) > 1000 for v in b + flat):
        raise ValueError("fixture exceeds value contract")
    rows = [flat[i:i + length] for i in range(0, len(flat), length)]
    if len(set(map(tuple, rows))) != batch:
        raise ValueError("rows must be distinct")
    # Python sum and arbitrary-precision multiplication are independent of
    # both compiled fused loops and their fixed-width accumulators.
    result = [sum(x * y for x, y in zip(row, b, strict=True)) for row in rows]
    if any(abs(v) > (1 << 63) - 1 for v in result):
        raise ValueError("result outside signed int64")
    return result


def check(fixture, output):
    lines = Path(output).read_text().splitlines()
    if any(re.fullmatch(r"-?(0|[1-9][0-9]*)", v) is None for v in lines):
        raise ValueError("noncanonical output")
    actual = list(map(int, lines))
    oracle = expected(fixture)
    if actual != oracle:
        raise ValueError(f"full output mismatch: expected {oracle}, got {actual}")
    return len(oracle)
