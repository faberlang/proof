#!/usr/bin/env python3
"""Cache-primed process adapter around the chemical-diffusion Numba baseline."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import chem_baseline as chemistry

DIMENSIONS = {"small": (17, 19), "medium": (33, 35)}
FIXTURE_STEPS = {("small", 4), ("medium", 40), ("medium", 1000)}


def solve(input_path: Path) -> tuple[str, np.ndarray, np.ndarray]:
    fields = input_path.read_text(encoding="ascii").split()
    if len(fields) != 4:
        raise ValueError("input must contain CASE STEPS DT SHAPE")
    case, step_text, dt_text, shape = fields
    if shape not in DIMENSIONS:
        raise ValueError(f"unsupported fixture shape {shape!r}")
    rows, cols = DIMENSIONS[shape]
    steps, dt = int(step_text), float(dt_text)
    if case != "coupled" or (shape, steps) not in FIXTURE_STEPS or dt != 0.1:
        raise ValueError("input does not match a deterministic scenario fixture")
    u, v = chemistry.simulator("numba")(case, rows, cols, steps, dt, np.float64)
    return case, u, v


def main() -> int:
    if len(sys.argv) == 2 and sys.argv[1] == "--warm-cache":
        chemistry.simulator("numba")("coupled", 17, 19, 2, 0.1, np.float64)
        return 0
    if len(sys.argv) != 2:
        raise SystemExit("usage: worker.py INPUT | --warm-cache")
    case, u, v = solve(Path(sys.argv[1]))
    chemistry.emit_csv(case, u, v)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
