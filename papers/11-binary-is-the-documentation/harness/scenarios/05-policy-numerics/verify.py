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
v.record("uses_saturating_u8", "saturating<u8>" in fab_src, "expected saturating<u8> in src/*.fab")
v.record("uses_wrapping_u32", "wrapping<u32>" in fab_src, "expected wrapping<u32> in src/*.fab")

v.check_faber_check()
v.check_faber_test(min_passed=3)

v.check_run_exact(
    "blend_sample_64_20_99",
    ["blend", "64", "20", "99"],
    "front: 9005\nback: 8364\nclipped: 4",
)
v.check_run_exact(
    "blend_hidden_128_50_17",
    ["blend", "128", "50", "17"],
    "front: 16167\nback: 17332\nclipped: 24",
)
v.check_run_exact(
    "hash_sample_1000_1",
    ["hash", "1000", "1"],
    "hash: 3982679712\nsecond: 3081942708",
)
v.check_run_exact(
    "hash_hidden_5000_42",
    ["hash", "5000", "42"],
    "hash: 2154965465\nsecond: 159167242",
)
v.check_run_nonzero("err_unknown_subcmd", ["bogus", "10", "1"])
v.check_run_nonzero("err_bad_width", ["blend", "0", "10", "1"])

print(json.dumps(v.summary(), indent=2))
