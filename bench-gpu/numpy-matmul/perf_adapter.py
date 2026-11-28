#!/usr/bin/env python3
"""Adapt the fixed smoke matrix package and pinned NumPy worker to normalized JSON."""
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def load_worker():
    path = HERE / "baseline/matmul.py"
    spec = importlib.util.spec_from_file_location("perf_matmul_worker", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture():
    return json.loads((HERE / "inputs.json").read_text())


def faber_output(path):
    text = Path(path).read_text()
    try:
        structured = json.loads(text)
    except json.JSONDecodeError:
        structured = None
    if isinstance(structured, dict) and {"shape", "dtype", "values"} <= structured.keys():
        return structured
    lines = text.splitlines()
    if not lines:
        raise ValueError("empty matrix result")
    shape = json.loads(lines[0])
    return {"shape": shape, "dtype": "float32", "values": [float(value) for value in lines[1:]]}


def main():
    action = sys.argv[1]
    if action == "generate":
        Path(sys.argv[2]).write_text("")
    elif action == "baseline":
        output_path = Path(sys.argv[2])
        result = load_worker().compute(fixture())
        output_path.write_text(json.dumps(result, allow_nan=False) + "\n")
    elif action == "check":
        from check import check
        output_path, reference_path = map(Path, sys.argv[2:4])
        data = fixture()
        actual = faber_output(output_path)
        reference = json.loads(reference_path.read_text())
        if actual["shape"] != [data["m"], data["n"]]:
            raise ValueError(f"wrong Faber shape {actual['shape']!r}, expected {[data['m'], data['n']]!r}")
        if reference.get("shape") != [data["m"], data["n"]]:
            raise ValueError(f"wrong baseline shape {reference.get('shape')!r}, expected {[data['m'], data['n']]!r}")
        check(data, actual)
        check(data, reference)
        if actual["values"] != reference["values"]:
            raise ValueError("candidate output differs from baseline")
    else:
        raise SystemExit(f"unknown action {action}")


if __name__ == "__main__":
    main()
