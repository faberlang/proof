#!/usr/bin/env python3
"""Binary64 Gray–Scott oracle and complete CSV checker, including refined grids."""
import argparse
import csv
import math

SHAPES = {"small": (17, 19, 2, 1), "medium": (33, 35, 2, 1),
          "refine1": (66, 70, 4, 2), "refine2": (132, 140, 8, 4)}
CASES = ("coupled", "diffusion", "equilibrium", "reaction")


def oracle(case, shape, steps, dt):
    rows, cols, center, corner = SHAPES[shape]
    u, v = [], []
    for row in range(rows):
        for col in range(cols):
            dr, dc = abs(row - rows // 2), abs(col - cols // 2)
            seed = ((min(dr, rows - dr) <= center and min(dc, cols - dc) <= center)
                    or (min(row, rows - row) <= corner and min(col, cols - col) <= corner))
            u.append(0.5 if case == "reaction" or (seed and case != "equilibrium") else 1.0)
            v.append(0.25 if seed and case not in ("reaction", "equilibrium") else 0.0)
    for _ in range(steps):
        if case != "diffusion":
            ru, rv = [], []
            for x, y in zip(u, v):
                product = x * y * y
                ru.append(x + dt * (-product + 0.04 * (1.0 - x)))
                rv.append(y + dt * (product - 0.10 * y))
        else:
            ru, rv = u, v
        if case == "reaction":
            u, v = ru, rv
            continue
        u, v = [], []
        for row in range(rows):
            north, south = (row - 1) % rows * cols, (row + 1) % rows * cols
            base = row * cols
            for col in range(cols):
                i = base + col
                left, right = base + (col - 1) % cols, base + (col + 1) % cols
                lu = ru[north + col] + ru[south + col] + ru[left] + ru[right] - 4.0 * ru[i]
                lv = rv[north + col] + rv[south + col] + rv[left] + rv[right] - 4.0 * rv[i]
                u.append(ru[i] + dt * 0.16 * lu)
                v.append(rv[i] + dt * 0.08 * lv)
    return u, v


def check(path, case, shape, steps, dt):
    rows, cols, _, _ = SHAPES[shape]
    u, v = oracle(case, shape, steps, dt)
    seen = set()
    with open(path, newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["case", "row", "col", "u", "v"]:
            raise ValueError("invalid CSV header")
        for record in reader:
            if None in record or record["case"] != case:
                raise ValueError("invalid CSV row or case")
            row, col = int(record["row"]), int(record["col"])
            if not (0 <= row < rows and 0 <= col < cols) or (row, col) in seen:
                raise ValueError("duplicate or out-of-range coordinate")
            seen.add((row, col))
            i = row * cols + col
            for field, expected in (("u", u[i]), ("v", v[i])):
                actual = float(record[field])
                if not math.isfinite(actual) or abs(actual - expected) > 2e-5 + 2e-5 * abs(expected):
                    raise ValueError(f"{field} at {(row, col)}: {actual} != {expected}")
    if len(seen) != rows * cols:
        raise ValueError("incomplete CSV")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--shape", choices=SHAPES, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--dt", type=float, required=True)
    args = parser.parse_args()
    if args.steps < 0 or not math.isfinite(args.dt) or args.dt <= 0:
        parser.error("steps must be nonnegative and dt must be finite and positive")
    check(args.csv, args.case, args.shape, args.steps, args.dt)
    print("oracle check passed")


if __name__ == "__main__":
    main()
