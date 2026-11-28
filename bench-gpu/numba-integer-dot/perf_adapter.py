#!/usr/bin/env python3
"""Adapt the Numba dot worker to normalized outputs for faber perf."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PYTHON = ROOT / "target/performance/numba-integer-dot/venv/bin/python"


def main():
    action = sys.argv[1]
    if action == "generate":
        from common import fixture
        size, destination = sys.argv[2], Path(sys.argv[3])
        batch, length = map(int, size.split())
        data = destination.with_suffix(".data")
        fixture(data, batch, length)
        destination.write_text(f"{data} 0\n")
    elif action == "baseline":
        args_path, output_path = map(Path, sys.argv[2:4])
        data = args_path.read_text().split()[0]
        result = subprocess.run([str(PYTHON), str(HERE / "baseline/run.py"), data,
                                 str(output_path.with_suffix(".metadata.json")), "0"],
                                cwd=HERE, text=True, capture_output=True, check=True)
        output_path.write_text(result.stdout)
    elif action == "check":
        from check import check
        output_path, reference_path, args_path = map(Path, sys.argv[2:5])
        data = args_path.read_text().split()[0]
        check(data, output_path)
        check(data, reference_path)
        if output_path.read_text() != reference_path.read_text():
            raise ValueError("candidate output differs from baseline")
    else:
        raise SystemExit(f"unknown action {action}")


if __name__ == "__main__":
    main()
