#!/usr/bin/env python3
"""Adapter to run gpu-perf twin scripts and vector oracle checks from `faber perf`."""
from __future__ import annotations

import json
import math
import struct
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH_GPU = HERE.parent
TWIN_HOST = HERE / "twin.py"
TOLERANCES = BENCH_GPU / "tolerances.toml"


def _load_tolerance(case_id: str) -> tuple[float, float]:
    if not TOLERANCES.is_file():
        return 1e-6, 1e-6
    data = tomllib.loads(TOLERANCES.read_text(encoding="utf-8"))
    row = data.get("case", {}).get(case_id, {})
    return float(row.get("atol", 1e-6)), float(row.get("rtol", 1e-6))


def _parse_params(tokens: list[str]) -> tuple[int, int, int, dict[str, int]]:
    # The Faber variant needs its output path as argv[0]. Its parameter file
    # carries the `{output}` marker, which the runner substitutes for each
    # candidate; the Python reference consumes only benchmark parameters.
    if tokens and tokens[0] in ("{output}", "{out}"):
        tokens = tokens[1:]
    # Format: reps windows warmup key=val ...
    reps = int(tokens[0])
    windows = int(tokens[1])
    warmup = int(tokens[2])
    params: dict[str, int] = {}
    for tok in tokens[3:]:
        k, v = tok.split("=", 1)
        params[k] = int(v)
    return reps, windows, warmup, params


def _venv_python() -> str:
    venv_py = HERE / "metal" / ".venv" / "bin" / "python"
    if venv_py.is_file():
        return str(venv_py)
    return sys.executable


def cmd_baseline(script: str, input_path: str, output_path: str) -> int:
    tokens = Path(input_path).read_text(encoding="utf-8").split()
    reps, windows, warmup, params = _parse_params(tokens)
    py = _venv_python()
    with tempfile.TemporaryDirectory() as tmp:
        req_time = Path(tmp) / "req_time.json"
        req_verify = Path(tmp) / "req_verify.json"
        req_time.write_text(
            json.dumps(
                {
                    "mode": "time",
                    "params": params,
                    "dtype": "f32",
                    "perturb": False,
                    "reps": reps,
                    "windows": windows,
                    "warmup": warmup,
                }
            ),
            encoding="utf-8",
        )
        req_verify.write_text(
            json.dumps(
                {
                    "mode": "verify",
                    "params": params,
                    "dtype": "f32",
                    "perturb": False,
                    "out_path": output_path,
                }
            ),
            encoding="utf-8",
        )
        done_time = subprocess.run(
            [py, "-P", str(TWIN_HOST), script, str(req_time)],
            capture_output=True,
            text=True,
            check=False,
        )
        if done_time.returncode != 0:
            sys.stderr.write(done_time.stderr)
            return done_time.returncode
        sys.stdout.write(done_time.stdout)
        done_verify = subprocess.run(
            [py, "-P", str(TWIN_HOST), script, str(req_verify)],
            capture_output=True,
            text=True,
            check=False,
        )
        if done_verify.returncode != 0:
            sys.stderr.write(done_verify.stderr)
            return done_verify.returncode
    return 0


def cmd_oracle(script: str, input_path: str, output_path: str) -> int:
    tokens = Path(input_path).read_text(encoding="utf-8").split()
    _reps, _windows, _warmup, params = _parse_params(tokens)
    py = _venv_python()
    with tempfile.TemporaryDirectory() as tmp:
        raw_out = Path(tmp) / "oracle.f64"
        req = Path(tmp) / "req_oracle.json"
        req.write_text(
            json.dumps({"mode": "oracle", "params": params, "out_path": str(raw_out)}),
            encoding="utf-8",
        )
        done = subprocess.run(
            [py, "-P", str(TWIN_HOST), script, str(req)],
            capture_output=True,
            text=True,
            check=False,
        )
        if done.returncode != 0:
            sys.stderr.write(done.stderr)
            return done.returncode
        sys.stdout.write(done.stdout)
        ref_bytes = raw_out.read_bytes()
        n_ref = len(ref_bytes) // 8
        ref_vals = struct.unpack(f"<{n_ref}d", ref_bytes)
        Path(output_path).write_bytes(struct.pack(f"<{n_ref}f", *ref_vals))
    return 0


def cmd_check(case_id: str, comparison: str, oracle_script: str, candidate_path: str, input_path: str) -> int:
    tokens = Path(input_path).read_text(encoding="utf-8").split()
    _reps, _windows, _warmup, params = _parse_params(tokens)
    py = _venv_python()
    with tempfile.TemporaryDirectory() as tmp:
        oracle_out = Path(tmp) / "oracle.f64"
        req = Path(tmp) / "req_oracle.json"
        req.write_text(
            json.dumps({"mode": "oracle", "params": params, "out_path": str(oracle_out)}),
            encoding="utf-8",
        )
        done = subprocess.run(
            [py, "-P", str(TWIN_HOST), oracle_script, str(req)],
            capture_output=True,
            text=True,
            check=False,
        )
        if done.returncode != 0:
            sys.stderr.write(done.stderr)
            return done.returncode
        ref_bytes = oracle_out.read_bytes()
    cand_bytes = Path(candidate_path).read_bytes()
    n_ref = len(ref_bytes) // 8
    n_cand = len(cand_bytes) // 4
    if n_ref != n_cand:
        print(f"vector length mismatch: candidate {n_cand} vs oracle {n_ref}", file=sys.stderr)
        return 1
    ref_vals = struct.unpack(f"<{n_ref}d", ref_bytes)
    if comparison == "exact-f32":
        expected_bytes = struct.pack(f"<{n_ref}f", *ref_vals)
        if cand_bytes != expected_bytes:
            print("exact-f32 byte comparison failed", file=sys.stderr)
            return 1
        return 0
    cand_vals = struct.unpack(f"<{n_cand}f", cand_bytes)
    atol, rtol = _load_tolerance(case_id)
    for idx, (a, b) in enumerate(zip(cand_vals, ref_vals)):
        if not math.isfinite(a) or not math.isfinite(b):
            print(f"non-finite value at index {idx}: {a} vs {b}", file=sys.stderr)
            return 1
        if abs(a - b) > atol + rtol * abs(b):
            print(f"tolerance exceeded at index {idx}: |{a} - {b}| > {atol} + {rtol}*|{b}|", file=sys.stderr)
            return 1
    return 0


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        return 2
    action = argv[1]
    if action == "baseline":
        return cmd_baseline(argv[2], argv[3], argv[4])
    if action == "oracle":
        return cmd_oracle(argv[2], argv[3], argv[4])
    if action == "check":
        return cmd_check(argv[2], argv[3], argv[4], argv[5], argv[6])
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
