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
v.record("uses_norma_json", "norma:json" in fab_src, "expected norma:json import in src/*.fab")

v.check_faber_check()
v.check_faber_test(min_passed=3)

v.check_run_exact(
    "sample_summary",
    ["summary", "records.jsonl"],
    "records: 4\nscore_sum: 309\nparts_sum: 31\ntop_record: beta (id=2, score=92)",
)

# Verify filter mode structurally by parsing emitted JSON lines
p_flt = v.run_cmd(["faber", "run", "--", "filter", "90", "records.jsonl"])
flt_ok = False
flt_detail = ""
if p_flt.returncode == 0:
    raw_lines = [ln.strip() for ln in p_flt.stdout.splitlines() if ln.strip()]
    try:
        parsed = [json.loads(ln) for ln in raw_lines]
        expected = [
            {"id": 2, "name": "beta", "score": 92, "parts": [4, 5]},
            {"id": 3, "name": "gamma", "score": 92, "parts": [10]},
        ]
        flt_ok = parsed == expected
        if not flt_ok:
            flt_detail = f"expected {expected}, got {parsed}"
    except json.JSONDecodeError as exc:
        flt_detail = f"invalid JSON output: {exc}"
else:
    flt_detail = f"rc={p_flt.returncode} stderr={p_flt.stderr[:200]}"
v.record("sample_filter_90", flt_ok, flt_detail, p_flt)

# Hidden valid file with tie-breaking where smaller id appears LATER
hidden_ok = os.path.join(v.workspace, "_hidden_records.jsonl")
with open(hidden_ok, "w", encoding="utf-8") as f:
    f.write(
        '\n{"id":10,"name":"zeta","score":50,"parts":[7,3]}\n'
        '{"id":5,"name":"omega","score":50,"parts":[1]}\n'
        '{"id":8,"name":"mid","score":20,"parts":[]}\n'
    )
v.check_run_exact(
    "hidden_tiebreak_summary",
    ["summary", "_hidden_records.jsonl"],
    "records: 3\nscore_sum: 120\nparts_sum: 11\ntop_record: omega (id=5, score=50)",
)

# Hidden malformed JSON file must exit non-zero
hidden_bad = os.path.join(v.workspace, "_hidden_bad.jsonl")
with open(hidden_bad, "w", encoding="utf-8") as f:
    f.write('{"id":1,"name":"ok","score":10,"parts":[1]}\n{"id":2,"name":broken}\n')
v.check_run_nonzero("err_malformed_json", ["summary", "_hidden_bad.jsonl"])
v.check_run_nonzero("err_missing_file", ["summary", "no_such_file_999.jsonl"])

for fp in (hidden_ok, hidden_bad):
    try:
        os.remove(fp)
    except OSError:
        pass

print(json.dumps(v.summary(), indent=2))
