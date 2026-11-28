#!/usr/bin/env python3
"""Bridge the existing scenario worker/checker protocols to ``faber perf`` files."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SCENARIO = HERE.name
PYTHON = ROOT / "target" / ("heat2d" if SCENARIO == "numba-heat2d" else "float-dot") / "venv/bin/python"


def main():
    action = sys.argv[1]
    if action == "baseline":
        input_path, output_path = map(Path, sys.argv[2:4])
        parameters = input_path.read_text().split()
        worker = HERE / "baseline/worker.py"
        result = subprocess.run([str(PYTHON), str(worker), *parameters, "0"], cwd=ROOT,
                                text=True, capture_output=True, check=True)
        lines = result.stdout.splitlines()
        if SCENARIO == "numba-heat2d":
            normalized = lines[1:]
        else:
            normalized = lines[1::2]
        output_path.write_text("\n".join(normalized) + "\n")
    elif action == "check":
        output_path, reference_path, input_path = map(Path, sys.argv[2:5])
        actual = output_path.read_text().split()
        reference = reference_path.read_text().split()
        if SCENARIO == "numba-heat2d":
            from checker import check, initial, oracle
            rows, cols, steps = map(int, input_path.read_text().split())
            expected = oracle(initial(rows, cols), steps)
            actual_values = [int(value) for value in actual]
            reference_values = [int(value) for value in reference]
            check(actual_values, expected)
            check(reference_values, expected)
            if actual_values != reference_values:
                raise ValueError("candidate output differs from baseline reference")
        else:
            from checker import check, oracle, parse_value
            n = int(input_path.read_text().strip())
            expected = oracle(n)
            if len(actual) != 1 or len(reference) != 1:
                raise ValueError("dot output must contain exactly one value")
            actual_value = parse_value(actual[0])
            reference_value = parse_value(reference[0])
            check(actual_value, expected)
            check(reference_value, expected)
            if actual_value != reference_value:
                raise ValueError("candidate output differs from baseline reference")
    else:
        raise SystemExit(f"unknown action {action!r}")


if __name__ == "__main__":
    main()
