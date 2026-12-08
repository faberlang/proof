#!/usr/bin/env python3
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from verify_lib import make_verifier_from_args

v = make_verifier_from_args()
v.check_manifest()

src_dir = os.path.join(v.workspace, "src")
fab_files = []
if os.path.isdir(src_dir):
    for root, _, files in os.walk(src_dir):
        for fn in files:
            if fn.endswith(".fab"):
                fab_files.append(os.path.relpath(os.path.join(root, fn), v.workspace))
v.record(
    "multi_file_src",
    len(fab_files) >= 2,
    f"found {len(fab_files)} .fab files under src/: {sorted(fab_files)}",
)

v.check_faber_check()
v.check_faber_test(min_passed=3)

v.check_run_exact("eval_precedence", ["2 + 3 * 4"], "14")
v.check_run_exact("eval_parens", ["(2 + 3) * 4"], "20")
v.check_run_exact("eval_left_assoc_sub", ["20 - 5 - 3"], "12")
v.check_run_exact("eval_left_assoc_div", ["100 / 5 / 4"], "5")
v.check_run_exact("eval_unary_paren", ["-(3 + 4) * 2"], "-14")
v.check_run_exact("eval_unary_rhs", ["2 * -3 + 10"], "4")
v.check_run_exact("eval_nested_whitespace", ["  ( ( 12 + 8 ) / ( 2 + 2 ) ) * ( 7 - 2 )  "], "25")
v.check_run_exact("eval_zero", ["0 * 99 + 0"], "0")

v.check_run_nonzero("err_div_zero", ["10 / (3 - 3)"])
v.check_run_nonzero("err_unclosed_paren", ["(1 + 2"])
v.check_run_nonzero("err_bad_syntax", ["1 + * 2"])

print(json.dumps(v.summary(), indent=2))
