#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from verify_lib import make_verifier_from_args

v = make_verifier_from_args()
v.check_manifest()

fab_src = "\n".join(
    p.read_text(encoding="utf-8", errors="replace")
    for p in Path(v.workspace, "src").rglob("*.fab")
) if Path(v.workspace, "src").is_dir() else ""
v.record(
    "uses_shaped_tensor_matmul",
    ("tf64" in fab_src or "tensor<f64" in fab_src) and "⋅" in fab_src,
    "expected tf64/tensor<f64, ...> and ⋅ matmul operator in src/*.fab",
)

v.check_faber_check()
v.check_faber_test(min_passed=2)

v.check_run_exact("sample_10_7", ["10", "7"], "total: 125\ndiag: -16")
v.check_run_exact("hidden_25_19", ["25", "19"], "total: 865\ndiag: 25")
v.check_run_exact("hidden_40_101", ["40", "101"], "total: -457\ndiag: -57")
v.check_run_exact("hidden_zero_rounds", ["0", "7"], "total: 0\ndiag: 0")
v.check_run_nonzero("err_missing_args", ["10"])
v.check_run_nonzero("err_bad_seed", ["10", "0"])
v.check_run_nonzero("err_negative_rounds", ["-1", "7"])

print(json.dumps(v.summary(), indent=2))
