#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from verify_lib import make_verifier_from_args

v = make_verifier_from_args()
v.check_manifest()

# Verify d64 is genuinely used in source
fab_src = "\n".join(
    p.read_text(encoding="utf-8", errors="replace")
    for p in Path(v.workspace, "src").rglob("*.fab")
) if Path(v.workspace, "src").is_dir() else ""
v.record("uses_d64_type", "d64" in fab_src or "decimal" in fab_src, "expected d64/decimal type in src/*.fab")

v.check_faber_check()
v.check_faber_test(min_passed=2)

v.check_run_exact(
    "sample_100_7",
    ["100", "7", "250000"],
    "total: 262278.61\nbig: 211626.08\nbulk: 47",
)
v.check_run_exact(
    "hidden_250_42",
    ["250", "42", "150000"],
    "total: 655440.34\nbig: 591207.08\nbulk: 154",
)
v.check_run_exact(
    "hidden_1000_13",
    ["1000", "13", "300000"],
    "total: 2471840.3\nbig: 1659628.82\nbulk: 334",
)
v.check_run_exact(
    "hidden_zero_lines",
    ["0", "7", "100"],
    "total: 0\nbig: 0\nbulk: 0",
)
v.check_run_nonzero("err_missing_args", ["100", "7"])
v.check_run_nonzero("err_bad_seed", ["100", "0", "250000"])
v.check_run_nonzero("err_negative_lines", ["-5", "7", "250000"])

print(json.dumps(v.summary(), indent=2))
