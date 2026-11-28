#!/usr/bin/env python3
"""Normalize diffusion worker output and apply its independent exact oracle."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PYTHON = ROOT / "target/diffusion1d/venv/bin/python"


def main():
    action = sys.argv[1]
    if action == "baseline":
        args_path, output_path = map(Path, sys.argv[2:4])
        cells, steps = map(int, args_path.read_text().split())
        worker = HERE / "baseline/worker.py"
        result = subprocess.run([str(PYTHON), str(worker), str(cells), str(steps), "0"],
                                cwd=HERE, text=True, capture_output=True, check=True)
        output_path.write_text("\n".join(result.stdout.splitlines()[1:]) + "\n")
    elif action == "check":
        from checker import check, initial, oracle
        output_path, reference_path, args_path = map(Path, sys.argv[2:5])
        cells, steps = map(int, args_path.read_text().split())
        expected = oracle(initial(cells), steps)
        actual = list(map(int, output_path.read_text().split()))
        reference = list(map(int, reference_path.read_text().split()))
        check(actual, expected)
        check(reference, expected)
        if actual != reference:
            raise ValueError("candidate differs from baseline")
    else:
        raise SystemExit(f"unknown action {action}")


if __name__ == "__main__":
    main()
