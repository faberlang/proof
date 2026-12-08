#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from verify_lib import make_verifier_from_args

v = make_verifier_from_args()
v.check_manifest()

src_dir = Path(v.workspace, "src")
fab_files = sorted(str(p.relative_to(v.workspace)) for p in src_dir.rglob("*.fab")) if src_dir.is_dir() else []
v.record("multi_file_src", len(fab_files) >= 2, f"found {len(fab_files)} .fab files: {fab_files}")

fab_src = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in src_dir.rglob("*.fab")) if src_dir.is_dir() else ""
v.record("uses_error_channel", "⇥" in fab_src, "expected typed error channel ⇥ in src/*.fab")

v.check_faber_check()
v.check_faber_test(min_passed=3)

# (10 + 5) * 3 = 45, 6 steps
v.check_run_exact("vm_arith", ["run", "0", "0,10,0,5,1,0,3,3,8"], "top: 45\nsteps: 6")

# Sum 1..arg0 loop: 5 -> 15 (52 steps), 10 -> 55 (102 steps)
sum_prog = "5,0,5,1,1,6,1,5,0,0,1,2,4,6,0,7,0,5,1,8"
v.check_run_exact("vm_loop_5", ["run", "5", sum_prog], "top: 15\nsteps: 52")
v.check_run_exact("vm_loop_10", ["run", "10", sum_prog], "top: 55\nsteps: 102")

# MOD: 29 % 6 = 5, 4 steps
v.check_run_exact("vm_mod", ["run", "29", "5,0,0,6,9,8"], "top: 5\nsteps: 4")

# Error cases in `run` mode must exit non-zero
v.check_run_nonzero("err_unknown_opcode", ["run", "0", "0,1,99,8"])
v.check_run_nonzero("err_mod_zero", ["run", "0", "0,10,0,0,9,8"])
v.check_run_nonzero("err_stack_underflow", ["run", "0", "0,1,1,8"])

# Safe mode fallback
v.check_run_exact("safe_ok", ["safe", "-1", "5", sum_prog], "15")
v.check_run_exact("safe_fallback_opcode", ["safe", "-999", "0", "0,1,99,8"], "-999")
v.check_run_exact("safe_fallback_mod_zero", ["safe", "42", "0", "0,10,0,0,9,8"], "42")

print(json.dumps(v.summary(), indent=2))
