#!/usr/bin/env python3
"""Reproducible L23 tolerance derivation and negative-perturbation check for 10-lora-sft.

Runs the independent NumPy f64 oracle, each GPU twin (with perturb=false and
perturb=true), and optionally Faber Metal across smoke/medium/large. Reports
both the full-vector max_abs / allclose-bound ratio and the exact exit status
and diagnostic of `perf_twin_adapter.py check 10-lora-sft allclose`.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

import numpy as np

CASE_DIR = Path(__file__).resolve().parent
BENCH_GPU = CASE_DIR.parent
TWIN_HOST = BENCH_GPU / "env" / "twin.py"
ADAPTER = BENCH_GPU / "env" / "perf_twin_adapter.py"
TOLERANCES = BENCH_GPU / "tolerances.toml"
ORACLE_SCRIPT = CASE_DIR / "twin" / "numpy_oracle.py"

SIZES: dict[str, tuple[str, dict[str, int]]] = {
    "smoke": (
        "1 1 0 t=32 d=64 n=128 r=8 steps=8",
        {"t": 32, "d": 64, "n": 128, "r": 8, "steps": 8},
    ),
    "medium": (
        "10 5 2 t=128 d=256 n=512 r=16 steps=12",
        {"t": 128, "d": 256, "n": 512, "r": 16, "steps": 12},
    ),
    "large": (
        "5 5 2 t=256 d=960 n=2560 r=16 steps=8",
        {"t": 256, "d": 960, "n": 2560, "r": 16, "steps": 8},
    ),
}

TWINS: dict[str, Path] = {
    "mlx_idiomatic": CASE_DIR / "twin" / "mlx_idiomatic.py",
    "mlx_compiled": CASE_DIR / "twin" / "mlx_compiled.py",
    "torch_mps": CASE_DIR / "twin" / "torch_mps.py",
}


def load_tolerance() -> tuple[float, float]:
    data = tomllib.loads(TOLERANCES.read_text(encoding="utf-8"))
    row = data["case"]["10-lora-sft"]
    return float(row["atol"]), float(row["rtol"])


MIN_L23_FLIP_RATIO = 10.0


def vector_metrics(got: np.ndarray, ref: np.ndarray, atol: float, rtol: float) -> dict:
    diff = np.abs(got.astype(np.float64) - ref)
    bound = atol + rtol * np.abs(ref)
    ratio = diff / bound
    i_abs = int(np.argmax(diff))
    i_rat = int(np.argmax(ratio))
    return {
        "all_finite": bool(np.all(np.isfinite(got))),
        "max_abs": float(diff[i_abs]),
        "max_abs_index": i_abs,
        "max_abs_bound": float(bound[i_abs]),
        "max_bound_ratio": float(ratio[i_rat]),
        "max_bound_ratio_index": i_rat,
        "max_bound_ratio_got": float(got[i_rat]),
        "max_bound_ratio_ref": float(ref[i_rat]),
        "max_bound_ratio_bound": float(bound[i_rat]),
    }


def is_valid_perturbed_rejection(chk: dict, metrics: dict) -> bool:
    if chk.get("exit_code") != 1:
        return False
    msg = str(chk.get("message") or "").lower()
    if "tolerance exceeded" not in msg:
        return False
    if not metrics.get("all_finite", False):
        return False
    ratio = metrics.get("max_bound_ratio")
    return isinstance(ratio, (int, float)) and math.isfinite(ratio) and ratio >= MIN_L23_FLIP_RATIO


def run_adapter_check(out_path: Path, inp_path: Path) -> dict:
    proc = subprocess.run(
        [
            sys.executable,
            str(ADAPTER),
            "check",
            "10-lora-sft",
            "allclose",
            str(ORACLE_SCRIPT),
            str(out_path),
            str(inp_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    msg = (proc.stderr.strip() or proc.stdout.strip())
    return {
        "exit_code": proc.returncode,
        "message": msg,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--faber",
        help="Optional path to faber binary to include Faber Metal unperturbed error metrics",
    )
    args = parser.parse_args()

    atol, rtol = load_tolerance()
    report: dict = {
        "case": "10-lora-sft",
        "atol": atol,
        "rtol": rtol,
        "command_template": {
            "twin_verify": "bench-gpu/env/metal/.venv/bin/python -P bench-gpu/env/twin.py bench-gpu/10-lora-sft/twin/<twin>.py <req.json>",
            "adapter_check": "bench-gpu/env/metal/.venv/bin/python bench-gpu/env/perf_twin_adapter.py check 10-lora-sft allclose bench-gpu/10-lora-sft/twin/numpy_oracle.py <out.bin> <input.txt>",
            "reproduce_all": "bench-gpu/env/metal/.venv/bin/python bench-gpu/10-lora-sft/verify_tolerance.py",
        },
        "sizes": {},
    }

    failed = False
    with tempfile.TemporaryDirectory() as tmp_s:
        tmp = Path(tmp_s)
        for size_name, (spec, params) in SIZES.items():
            inp_path = tmp / f"{size_name}.in"
            inp_path.write_text(f"{{out}} {spec}\n", encoding="utf-8")

            oracle_out = tmp / f"{size_name}.oracle.f64"
            oracle_req = tmp / f"{size_name}.oracle.json"
            oracle_req.write_text(
                json.dumps({"mode": "oracle", "params": params, "out_path": str(oracle_out)}),
                encoding="utf-8",
            )
            r_orc = subprocess.run(
                [sys.executable, "-P", str(TWIN_HOST), str(ORACLE_SCRIPT), str(oracle_req)],
                capture_output=True,
                text=True,
                check=True,
            )
            _ = r_orc
            ref = np.frombuffer(oracle_out.read_bytes(), dtype="<f8")

            size_entry: dict = {"params": params, "unperturbed": {}, "perturbed": {}}

            if args.faber:
                fab_out = tmp / f"{size_name}.faber.f32"
                argv = [
                    args.faber,
                    "run",
                    "--device",
                    "metal",
                    str(CASE_DIR / "faber" / "lora-sft"),
                    "--",
                    str(fab_out),
                    "1",
                    "1",
                    "0",
                    str(params["t"]),
                    str(params["d"]),
                    str(params["n"]),
                    str(params["r"]),
                    str(params["steps"]),
                ]
                subprocess.run(argv, capture_output=True, text=True, check=True)
                got = np.frombuffer(fab_out.read_bytes(), dtype="<f4")
                chk = run_adapter_check(fab_out, inp_path)
                metrics = vector_metrics(got, ref, atol, rtol)
                size_entry["unperturbed"]["faber_metal"] = {**metrics, "adapter_check": chk}
                if chk["exit_code"] != 0:
                    failed = True

            for twin_name, script in TWINS.items():
                for perturb in (False, True):
                    out_bin = tmp / f"{size_name}_{twin_name}_{perturb}.f32"
                    req_obj = {
                        "mode": "verify",
                        "params": params,
                        "dtype": "f32",
                        "perturb": perturb,
                        "out_path": str(out_bin),
                    }
                    req_path = tmp / f"{size_name}_{twin_name}_{perturb}.json"
                    req_path.write_text(json.dumps(req_obj), encoding="utf-8")
                    subprocess.run(
                        [sys.executable, "-P", str(TWIN_HOST), str(script), str(req_path)],
                        capture_output=True,
                        text=True,
                        check=True,
                    )
                    got = np.frombuffer(out_bin.read_bytes(), dtype="<f4")
                    chk = run_adapter_check(out_bin, inp_path)
                    metrics = vector_metrics(got, ref, atol, rtol)
                    bucket = "perturbed" if perturb else "unperturbed"
                    size_entry[bucket][twin_name] = {
                        "request": {
                            "mode": "verify",
                            "params": params,
                            "dtype": "f32",
                            "perturb": perturb,
                        },
                        **metrics,
                        "adapter_check": chk,
                    }
                    if not perturb and chk["exit_code"] != 0:
                        failed = True
                    if perturb and not is_valid_perturbed_rejection(chk, metrics):
                        failed = True

            report["sizes"][size_name] = size_entry

    print(json.dumps(report, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
