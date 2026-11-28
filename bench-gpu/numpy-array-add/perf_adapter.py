#!/usr/bin/env python3
"""Normalize the array-add timed worker and check every element exactly."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PYTHON = ROOT / "target/array-add/venv/bin/python"


def main():
    action = sys.argv[1]
    if action == "baseline":
        args_path, output_path = map(Path, sys.argv[2:4])
        n = int(args_path.read_text().split()[0])
        result = subprocess.run([str(PYTHON), str(HERE / "baseline/worker.py"), str(n), "0"],
                                cwd=HERE, text=True, capture_output=True, check=True)
        lines = result.stdout.splitlines()
        output_path.write_text("\n".join(lines[1:-1]) + "\n")
    elif action == "check":
        from checker import check, oracle, parse_values
        output_path, reference_path, args_path = map(Path, sys.argv[2:5])
        n = int(args_path.read_text().split()[0])
        actual = parse_values(output_path.read_text(), n)
        reference = parse_values(reference_path.read_text(), n)
        expected = oracle(n)
        check(actual, expected)
        check(reference, expected)
        if actual != reference:
            raise ValueError("candidate output differs from baseline")
    else:
        raise SystemExit(f"unknown action {action}")


if __name__ == "__main__":
    main()
