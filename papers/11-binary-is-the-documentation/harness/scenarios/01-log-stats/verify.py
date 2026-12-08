#!/usr/bin/env python3
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from verify_lib import make_verifier_from_args

v = make_verifier_from_args()
v.check_manifest()
v.check_faber_check()
v.check_faber_test(min_passed=3)

v.check_run_exact(
    "sample_summary",
    ["sample.log"],
    "total: 6\nINFO: 3\nWARN: 1\nERROR: 2\ntop_service: auth (3)",
)
v.check_run_exact(
    "sample_filter_error",
    ["--level", "ERROR", "sample.log"],
    "auth: invalid token\nsearch: query timeout",
)
v.check_run_exact(
    "sample_filter_warn",
    ["--level", "WARN", "sample.log"],
    "billing: retry payment",
)

hidden_log = os.path.join(v.workspace, "_hidden_verify.log")
with open(hidden_log, "w", encoding="utf-8") as f:
    f.write(
        "  # indented comment\n"
        "\n"
        "2026-01-11T00:00:01Z WARN zeta slow response time 420ms\n"
        "2026-01-11T00:00:02Z INFO alpha started worker pool\n"
        "2026-01-11T00:00:03Z ERROR zeta disk full\n"
        "2026-01-11T00:00:04Z INFO alpha accepted connection\n"
        "   \n"
    )

v.check_run_exact(
    "hidden_tiebreak_summary",
    ["_hidden_verify.log"],
    "total: 4\nINFO: 2\nWARN: 1\nERROR: 1\ntop_service: alpha (2)",
)
v.check_run_exact(
    "hidden_filter_info",
    ["--level", "INFO", "_hidden_verify.log"],
    "alpha: started worker pool\nalpha: accepted connection",
)
v.check_run_nonzero("missing_file_error", ["does_not_exist_999.log"])

try:
    os.remove(hidden_log)
except OSError:
    pass

print(json.dumps(v.summary(), indent=2))
