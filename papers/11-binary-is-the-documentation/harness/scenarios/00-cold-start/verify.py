#!/usr/bin/env python3
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from verify_lib import make_verifier_from_args

v = make_verifier_from_args()
v.check_manifest()
v.check_faber_check()
v.check_faber_test(min_passed=2)
v.check_run_exact("run_default", [], "Hello, world!")
v.check_run_exact("run_name", ["Alice"], "Hello, Alice!")
v.check_run_exact("run_loud_name", ["--loud", "Alice"], "HELLO, ALICE!")
v.check_run_exact("run_loud_default", ["--loud"], "HELLO, WORLD!")
v.check_run_exact("run_hidden_name", ["--loud", "Bob Smith"], "HELLO, BOB SMITH!")
print(json.dumps(v.summary(), indent=2))
