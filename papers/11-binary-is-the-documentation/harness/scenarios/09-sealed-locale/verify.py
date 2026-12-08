#!/usr/bin/env python3
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from verify_lib import make_verifier_from_args

v = make_verifier_from_args()
v.check_manifest()

main_la_path = Path(v.workspace, "src", "main.fab")
la_src = main_la_path.read_text(encoding="utf-8", errors="replace") if main_la_path.is_file() else ""
has_la_keywords = bool(re.search(r"\bincipit\b", la_src) and re.search(r"\bfunctio\b", la_src))
v.record(
    "authored_in_latin_locale",
    has_la_keywords,
    "" if has_la_keywords else "src/main.fab must use Latin locale keywords (incipit, functio)",
)

v.check_faber_check()
v.check_faber_test(min_passed=2)

# Run Latin package on sample and hidden cases
v.check_run_exact("la_sample", ["10", "-3", "7", "4"], "count: 4\nsum: 18\nmin: -3\nmax: 10")
v.check_run_exact("la_single_neg", ["-42"], "count: 1\nsum: -42\nmin: -42\nmax: -42")
v.check_run_exact("la_all_neg", ["-10", "-2", "-30", "-5"], "count: 4\nsum: -47\nmin: -30\nmax: -2")
v.check_run_nonzero("la_err_empty", [])
v.check_run_nonzero("la_err_non_int", ["10", "abc", "5"])

# Check converted/main_en.fab exists, uses English locale, checks cleanly, and matches output verbatim
conv_path = Path(v.workspace, "converted", "main_en.fab")
conv_exists = conv_path.is_file()
v.record("converted_en_exists", conv_exists, "" if conv_exists else "converted/main_en.fab missing")

if conv_exists:
    en_src = conv_path.read_text(encoding="utf-8", errors="replace")
    has_en_keywords = bool(re.search(r"\bmain\b", en_src) and re.search(r"\bfn\b", en_src))
    v.record(
        "converted_uses_english_locale",
        has_en_keywords,
        "" if has_en_keywords else "converted/main_en.fab does not contain English main/fn keywords",
    )
    p_chk_en = v.run_cmd(["faber", "check", "converted/main_en.fab"])
    v.record(
        "converted_en_check",
        p_chk_en.returncode == 0,
        "" if p_chk_en.returncode == 0 else p_chk_en.stderr.strip()[:300],
        p_chk_en,
    )
    p_la = v.run_cmd(["faber", "run", "--", "10", "-3", "7", "4"])
    p_en = v.run_cmd(["faber", "run", "converted/main_en.fab", "--", "10", "-3", "7", "4"])
    parity = (p_la.returncode == 0 and p_en.returncode == 0 and p_la.stdout == p_en.stdout)
    v.record(
        "la_en_byte_identical_parity",
        parity,
        "" if parity else f"la=({p_la.returncode},{p_la.stdout!r}) en=({p_en.returncode},{p_en.stdout!r})",
        p_en,
    )
else:
    v.record("converted_en_parity", False, "skipped because converted/main_en.fab is missing")

print(json.dumps(v.summary(), indent=2))
