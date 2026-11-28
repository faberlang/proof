#!/usr/bin/env python3
"""Adapt the Numba particle worker and Faber transcript for `faber perf`."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(HERE))
from checker import check, check_samples, normalize_numba, parse_faber  # noqa: E402
from oracle import solve, solve_samples  # noqa: E402


def input_values(path: Path) -> tuple[int, int, int]:
    values = [int(value) for value in path.read_text(encoding="utf-8").split()]
    if len(values) != 3:
        raise ValueError("input must contain PARTICLES BATCHES FIRST_ID")
    particles, batches, first_id = values
    if batches != 1:
        raise ValueError("the independent checker currently requires one batch")
    return particles, batches, first_id


def run_baseline(input_path: Path, output_path: Path) -> None:
    particles, _batches, first_id = input_values(input_path)
    python = Path(sys.executable)
    command = [
        str(python), str(HERE / "baseline/orbit_baseline.py"), "numba",
        str(particles), str(first_id), "--samples", "--threads", "18", "--warmup", "1",
    ]
    result = subprocess.run(command, cwd=HERE, text=True, capture_output=True, check=True)
    record = json.loads(result.stdout)
    output_path.write_text(json.dumps(record, sort_keys=True) + "\n", encoding="utf-8")


def parsed_output(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    if text.lstrip().startswith("{"):
        return normalize_numba(json.loads(text))
    return parse_faber(text)


def check_output(output_path: Path, reference_path: Path, input_path: Path, size: str) -> None:
    particles, _batches, first_id = input_values(input_path)
    actual = parsed_output(output_path)
    identical_reference = output_path.read_bytes() == reference_path.read_bytes()
    if size == "smoke":
        notes = check(actual, solve(particles, first_id), f"{size} performance output")
    else:
        notes = check_samples(actual["samples"], solve_samples(particles, first_id),
                              f"{size} performance output")
        if not identical_reference:
            reference = parsed_output(reference_path)
            notes.extend(check(actual, reference, f"{size} Numba comparison"))
    if sum(int(actual[name]) for name in ("m0", "m1", "m2", "m3", "m4")) != particles:
        raise ValueError("wall-class counts do not cover every particle")
    for note in notes:
        print(note, file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    baseline = subparsers.add_parser("baseline")
    baseline.add_argument("input", type=Path)
    baseline.add_argument("output", type=Path)
    check_parser = subparsers.add_parser("check")
    check_parser.add_argument("output", type=Path)
    check_parser.add_argument("reference", type=Path)
    check_parser.add_argument("input", type=Path)
    check_parser.add_argument("size")
    args = parser.parse_args()
    if args.command == "baseline":
        run_baseline(args.input, args.output)
    else:
        check_output(args.output, args.reference, args.input, args.size)


if __name__ == "__main__":
    main()
