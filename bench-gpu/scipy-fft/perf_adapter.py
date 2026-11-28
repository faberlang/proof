#!/usr/bin/env python3
"""Generate and validate deterministic SciPy FFT fixtures for faber perf."""
from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PYTHON = ROOT / "target/scipy-fft/venv/bin/python"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    action = sys.argv[1]
    if action == "generate":
        import numpy as np
        from analytic import make_input
        batch, length = map(int, sys.argv[2].split())
        args_path = Path(sys.argv[3])
        fixture = args_path.with_suffix(".data")
        values = make_input(batch, length)
        with fixture.open("w") as stream:
            stream.write(f"{batch}\n{length}\n")
            np.savetxt(stream, values.ravel(), fmt="%.17g")
        args_path.write_text(f"{fixture} 0 1 1\n")
    elif action == "baseline":
        args_path, output_path = map(Path, sys.argv[2:4])
        fixture = args_path.read_text().split()[0]
        sys.path.insert(0, str(HERE / "baseline"))
        worker = load_module("perf_scipy_worker", HERE / "baseline/worker.py")
        sys.argv = [str(HERE / "baseline/worker.py"), fixture, "0", "1", "1"]
        output = io.StringIO()
        with redirect_stdout(output):
            worker.main()
        output_path.write_text(output.getvalue())
    elif action == "check":
        import numpy as np
        from analytic import check_output, make_input, reference
        from check import parse_faber
        output_path, reference_path, args_path = map(Path, sys.argv[2:5])
        fixture = args_path.read_text().split()[0]
        raw = np.loadtxt(fixture, dtype=np.float64, ndmin=1)
        batch, length = map(int, raw[:2])
        rows = np.ascontiguousarray(raw[2:].reshape(batch, length))
        expected = reference(batch, length)
        actual = np.asarray(parse_faber(output_path.read_text(), batch, length), dtype=np.complex128)
        baseline = np.asarray(parse_faber(reference_path.read_text(), batch, length), dtype=np.complex128)
        check_output(actual, expected, rows)
        check_output(baseline, expected, rows)
        if np.max(np.abs(actual - baseline)) > 2.0 * np.max(np.abs(actual - expected)) + 1e-12:
            raise ValueError("candidate differs materially from baseline")
    else:
        raise SystemExit(f"unknown action {action}")


if __name__ == "__main__":
    main()
