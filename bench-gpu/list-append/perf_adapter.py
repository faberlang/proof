#!/usr/bin/env python3
"""Check the complete counted append sequence against its deterministic oracle."""
from pathlib import Path
import sys


def main():
    action = sys.argv[1]
    if action == "check":
        actual_path, reference_path, input_path = map(Path, sys.argv[2:5])
        count = int(input_path.read_text().split()[0])
        expected = list(range(count))
        actual = [int(value) for value in actual_path.read_text().split()]
        reference = [int(value) for value in reference_path.read_text().split()]
        if actual != expected or reference != expected or actual != reference:
            raise ValueError("complete append output differs from range oracle")
    else:
        raise SystemExit(f"unknown action {action}")


if __name__ == "__main__":
    main()
