#!/usr/bin/env python3
"""Check every element of a counted zero-fill against the exact fixture oracle."""
from pathlib import Path
import sys


def main():
    if sys.argv[1] != "check":
        raise SystemExit(f"unknown action {sys.argv[1]}")
    actual_path, reference_path, input_path = map(Path, sys.argv[2:5])
    count = int(input_path.read_text().split()[0])
    actual = [float(value) for value in actual_path.read_text().split()]
    reference = [float(value) for value in reference_path.read_text().split()]
    expected = [0.0] * count
    if actual != expected or reference != expected or actual != reference:
        raise ValueError("complete list-fill output differs from all-zero oracle")


if __name__ == "__main__":
    main()
