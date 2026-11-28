#!/usr/bin/env python3
"""Independent binary64 oracle and complete-output checker for the frozen workload.

The oracle uses coordinate-keyed Python dictionaries, independently of the Numba
array loops and Faber tensor kernels. It implements the published reaction-then-
diffusion equations, not either competitor's source or its temporary layout.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
from pathlib import Path

SIZES = {
    "small": (17, 19),
    "medium": (33, 35),
}
FIXTURES = {("small", 4), ("medium", 40), ("medium", 1000)}
DT = 0.1
TOL_ABS = 2e-5
TOL_REL = 2e-5
HEADER = ("case", "row", "col", "u", "v")


def read_input(path: Path) -> dict[str, object]:
    fields = path.read_text(encoding="ascii").split()
    if len(fields) != 4:
        raise ValueError("input must contain CASE STEPS DT SHAPE")
    case, step_text, dt_text, shape = fields
    if case != "coupled":
        raise ValueError(f"unsupported case: {case}")
    if shape not in SIZES:
        raise ValueError(f"unsupported shape: {shape}")
    rows, cols = SIZES[shape]
    steps = int(step_text)
    dt = float(dt_text)
    if (shape, steps) not in FIXTURES or dt != DT:
        raise ValueError("input does not match the frozen deterministic fixture")
    return {"case": case, "steps": steps, "dt": dt, "shape": shape, "rows": rows, "cols": cols}


def _distance_on_torus(a: int, b: int, extent: int) -> int:
    distance = abs(a - b)
    return min(distance, extent - distance)


def _initial(rows: int, cols: int) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int], float]]:
    u: dict[tuple[int, int], float] = {}
    v: dict[tuple[int, int], float] = {}
    center = (rows // 2, cols // 2)
    for row in range(rows):
        for col in range(cols):
            seed = (
                _distance_on_torus(row, center[0], rows) <= 2
                and _distance_on_torus(col, center[1], cols) <= 2
            ) or (
                _distance_on_torus(row, 0, rows) <= 1
                and _distance_on_torus(col, 0, cols) <= 1
            )
            u[row, col] = 0.5 if seed else 1.0
            v[row, col] = 0.25 if seed else 0.0
    return u, v


def oracle(config: dict[str, object]) -> dict[tuple[int, int], tuple[float, float]]:
    """Return the complete final field from the independent coordinate oracle."""
    rows, cols = int(config["rows"]), int(config["cols"])
    steps, dt = int(config["steps"]), float(config["dt"])
    u, v = _initial(rows, cols)
    for _ in range(steps):
        reacted_u: dict[tuple[int, int], float] = {}
        reacted_v: dict[tuple[int, int], float] = {}
        for row in range(rows):
            for col in range(cols):
                position = (row, col)
                old_u, old_v = u[position], v[position]
                product = old_u * old_v * old_v
                reacted_u[position] = old_u + dt * (-product + 0.04 * (1.0 - old_u))
                reacted_v[position] = old_v + dt * (product - 0.10 * old_v)

        next_u: dict[tuple[int, int], float] = {}
        next_v: dict[tuple[int, int], float] = {}
        for row in range(rows):
            north = (row - 1) % rows
            south = (row + 1) % rows
            for col in range(cols):
                west = (col - 1) % cols
                east = (col + 1) % cols
                position = (row, col)
                center_u = reacted_u[position]
                center_v = reacted_v[position]
                lap_u = (
                    reacted_u[north, col] + reacted_u[south, col]
                    + reacted_u[row, west] + reacted_u[row, east] - 4.0 * center_u
                )
                lap_v = (
                    reacted_v[north, col] + reacted_v[south, col]
                    + reacted_v[row, west] + reacted_v[row, east] - 4.0 * center_v
                )
                next_u[position] = center_u + dt * 0.16 * lap_u
                next_v[position] = center_v + dt * 0.08 * lap_v
        u, v = next_u, next_v
    return {position: (u[position], v[position]) for position in u}


def parse_output(path: Path, config: dict[str, object]) -> dict[tuple[int, int], tuple[float, float]]:
    rows, cols = int(config["rows"]), int(config["cols"])
    values: dict[tuple[int, int], tuple[float, float]] = {}
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != HEADER:
            raise ValueError(f"CSV header must be {','.join(HEADER)}")
        for line, record in enumerate(reader, start=2):
            if None in record or any(record.get(name) is None for name in HEADER):
                raise ValueError(f"malformed CSV row at line {line}")
            if record["case"] != config["case"]:
                raise ValueError(f"wrong case at line {line}")
            try:
                row, col = int(record["row"]), int(record["col"])
                u_value, v_value = float(record["u"]), float(record["v"])
            except (TypeError, ValueError) as error:
                raise ValueError(f"invalid numeric field at line {line}") from error
            position = (row, col)
            if not (0 <= row < rows and 0 <= col < cols):
                raise ValueError(f"out-of-range coordinate {position}")
            if position in values:
                raise ValueError(f"duplicate coordinate {position}")
            for species, value in (("u", u_value), ("v", v_value)):
                if not math.isfinite(value) or value < -1e-7:
                    raise ValueError(f"invalid {species} concentration at {position}: {value}")
            values[position] = (u_value, v_value)
    expected_count = rows * cols
    if len(values) != expected_count:
        raise ValueError(f"expected {expected_count} cells, found {len(values)}")
    return values


def compare(
    values: dict[tuple[int, int], tuple[float, float]],
    expected: dict[tuple[int, int], tuple[float, float]],
    label: str,
) -> float:
    if values.keys() != expected.keys():
        raise ValueError(f"{label} coordinate set differs from oracle")
    max_abs = 0.0
    for position, (wanted_u, wanted_v) in expected.items():
        for got, wanted in zip(values[position], (wanted_u, wanted_v)):
            error = abs(got - wanted)
            max_abs = max(max_abs, error)
            if error > TOL_ABS + TOL_REL * abs(wanted):
                raise ValueError(
                    f"{label} value at {position} differs: got {got:.17g}, "
                    f"expected {wanted:.17g}, error {error:.3g}"
                )
    return max_abs


def check_files(actual_path: Path, reference_path: Path | None, input_path: Path) -> dict[str, float]:
    config = read_input(input_path)
    cached_oracle = oracle_cache_path(input_path)
    expected = parse_output(cached_oracle, config) if cached_oracle.is_file() else oracle(config)
    actual = parse_output(actual_path, config)
    errors = {"actual_max_abs_error": compare(actual, expected, "candidate")}
    if reference_path is not None:
        reference = parse_output(reference_path, config)
        errors["reference_max_abs_error"] = compare(reference, expected, "baseline")
        errors["candidate_vs_baseline_max_abs_error"] = compare(actual, reference, "candidate/baseline")
    return errors


def oracle_cache_path(input_path: Path) -> Path:
    digest = hashlib.sha256(input_path.read_bytes() + Path(__file__).read_bytes()).hexdigest()
    root = Path(__file__).resolve().parents[3]
    return root / "target" / "numba-grayscott2d" / "oracles" / f"{digest}.csv"


def _write_oracle(path: Path, config: dict[str, object]) -> None:
    fields = oracle(config)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(HEADER)
        for row in range(int(config["rows"])):
            for col in range(int(config["cols"])):
                u_value, v_value = fields[row, col]
                writer.writerow((config["case"], row, col, repr(u_value), repr(v_value)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="check candidate and baseline against the oracle")
    check.add_argument("output", type=Path)
    check.add_argument("reference", type=Path)
    check.add_argument("input", type=Path)
    make = commands.add_parser("oracle", help="write deterministic oracle CSV")
    make.add_argument("input", type=Path)
    make.add_argument("output", type=Path)
    prime = commands.add_parser("prime", help="write the content-addressed oracle cache under target/")
    prime.add_argument("input", type=Path)
    args = parser.parse_args()
    if args.command == "check":
        results = check_files(args.output, args.reference, args.input)
        print("PASS " + " ".join(f"{key}={value:.3e}" for key, value in results.items()))
    elif args.command == "oracle":
        _write_oracle(args.output, read_input(args.input))
        print(f"wrote {args.output}")
    else:
        destination = oracle_cache_path(args.input)
        destination.parent.mkdir(parents=True, exist_ok=True)
        _write_oracle(destination, read_input(args.input))
        print(f"primed {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
