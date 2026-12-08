#!/usr/bin/env python3
"""Verify Paper 11 permanent receipts (SHA-256 digests, cross-file reconciliation,
and exact table/figure empirical invariants cited in the manuscript).
"""

from __future__ import annotations

import hashlib
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} <runs-snapshot-dir>", file=sys.stderr)
        return 64

    runs_dir = Path(sys.argv[1])
    sums_path = runs_dir / "SHA256SUMS.txt"
    if not sums_path.is_file():
        print(f"error: missing {sums_path}", file=sys.stderr)
        return 1

    # 1. Verify SHA256SUMS.txt byte-for-byte
    checked = 0
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected_hash, rel = line.split(None, 1)
        rel = rel.lstrip("*")
        target = runs_dir / rel
        if not target.is_file():
            print(f"error: missing file listed in SHA256SUMS.txt: {target}", file=sys.stderr)
            return 1
        actual_hash = sha256_file(target)
        if actual_hash != expected_hash:
            print(f"error: SHA-256 mismatch for {rel}: expected {expected_hash}, got {actual_hash}", file=sys.stderr)
            return 1
        checked += 1

    if checked < 6:
        print(f"error: expected at least 6 files in SHA256SUMS.txt, got {checked}", file=sys.stderr)
        return 1

    # 2. Load and reconcile JSONL tables
    main_rows = load_jsonl(runs_dir / "main_25x10_full.jsonl")
    abl_rows = load_jsonl(runs_dir / "ablations_5x5x3_hardened.jsonl")
    fac_rows = load_jsonl(runs_dir / "factorial_4arm_5x5.jsonl")

    assert len(main_rows) == 250, f"expected 250 main rows, got {len(main_rows)}"
    assert len(abl_rows) == 75, f"expected 75 ablation rows, got {len(abl_rows)}"
    assert len(fac_rows) == 100, f"expected 100 factorial rows, got {len(fac_rows)}"

    # Exact reconciliation of factorial_4arm_5x5.jsonl against source JSONLs across all 52 data columns
    main_by_slug = {r["trial_slug"]: r for r in main_rows}
    abl_by_slug = {r["trial_slug"]: r for r in abl_rows}
    for row in fac_rows:
        slug = row["trial_slug"]
        src = main_by_slug[slug] if row["ablation_arm"] == "full" else abl_by_slug[slug]
        assert len(row) - 1 == 52, f"expected 52 data columns excluding study_split, got {len(row) - 1}"
        for k, v in row.items():
            if k == "study_split":
                continue
            assert src.get(k) == v, f"factorial mismatch on {slug}.{k}: {v!r} != {src.get(k)!r}"

    # Verify api_latency_s <= wall_s holds on exactly 324/325 trials
    all_unique = main_rows + abl_rows
    lat_le_wall = sum(1 for r in all_unique if r["api_latency_s"] <= r["wall_s"])
    assert lat_le_wall == 324, f"expected 324/325 api_latency_s <= wall_s, got {lat_le_wall}"

    # 3. Verify Study 1 headline, tier, and Pareto invariants
    s1_pass = sum(r["passed"] for r in main_rows)
    s1_cal = sum(r["passed"] for r in main_rows if r["task_split"] == "calibration")
    s1_held = sum(r["passed"] for r in main_rows if r["task_split"] == "held-out")
    s1_warn = sum(r["warnings_clean"] for r in main_rows)
    s1_fmt = sum(r["format_clean"] for r in main_rows)
    s1_iso = sum(r["isolation_verified"] for r in main_rows)
    s1_cost = round(sum(r["cost_usd"] for r in main_rows), 2)
    assert (s1_pass, s1_cal, s1_held, s1_warn, s1_fmt, s1_iso, s1_cost) == (163, 71, 92, 180, 80, 250, 81.96)

    # Tier pass counts
    by_tier = defaultdict(list)
    for r in main_rows:
        by_tier[r["model_tier"]].append(r)
    expected_tiers = {
        "small-open": 12,
        "large-open": 22,
        "heavy-open": 41,
        "fast-frontier": 22,
        "mid-frontier": 30,
        "flagship-frontier": 36,
    }
    for tier, exp_p in expected_tiers.items():
        assert sum(r["passed"] for r in by_tier[tier]) == exp_p, f"tier {tier} mismatch"

    # Key Pareto coordinates cited in Figure 4
    by_model = defaultdict(list)
    for r in main_rows:
        by_model[r["model_id"]].append(r)
    assert round(sum(r["cost_usd"] for r in by_model["openai/gpt-6-luna"]), 4) == 0.1638
    assert round(sum(r["cost_usd"] for r in by_model["anthropic/claude-haiku-5.5"]), 4) == 0.2383
    assert round(sum(r["cost_usd"] for r in by_model["deepseek/deepseek-v4.1-flash"]), 4) == 0.3220

    # Code-writing discovery subset (n=228: 163/226 vs 0/2)
    code_writers = [r for r in main_rows if r["first_write_step"] != -1]
    assert len(code_writers) == 228, f"expected 228 code-writing trials, got {len(code_writers)}"

    # 4. Verify Study 2 per-arm, common-passer, and N=20 sensitivity invariants
    expected_arms = {
        "full": (23, 30.0, 124.0, 7.2, 3.09, 0.070),
        "no-help-banner": (22, 43.0, 139.0, 10.4, 4.70, 0.149),
        "no-skills": (19, 42.0, 151.0, 14.8, 6.23, 0.251),
        "diagnostics-only": (18, 57.0, 247.0, 26.3, 7.36, 0.204),
    }
    for arm, exp in expected_arms.items():
        rs = [r for r in fac_rows if r["ablation_arm"] == arm]
        assert len(rs) == 25, f"expected 25 rows for {arm}"
        got = (
            sum(r["passed"] for r in rs),
            float(statistics.median(r["turns_total"] for r in rs)),
            float(statistics.median(r["wall_s"] for r in rs)),
            round(sum(r["faber_failed_cmds"] for r in rs) / len(rs), 1),
            round(sum(r["cost_usd"] for r in rs), 2),
            round(float(statistics.median(r["cost_usd"] for r in rs)), 3),
        )
        assert got == exp, f"Study 2 arm {arm} mismatch: got {got}, expected {exp}"

    # Verify exact 3.66x error ratio (unrounded 26.32 / 7.20)
    f_rows = {(r["model_id"], r["task_id"]): r for r in fac_rows if r["ablation_arm"] == "full"}
    d_rows = {(r["model_id"], r["task_id"]): r for r in fac_rows if r["ablation_arm"] == "diagnostics-only"}
    err_ratio = (sum(r["faber_failed_cmds"] for r in d_rows.values()) / 25.0) / (
        sum(r["faber_failed_cmds"] for r in f_rows.values()) / 25.0
    )
    assert round(err_ratio, 2) == 3.66, f"expected 3.66x error ratio, got {err_ratio:.4f}"

    # Verify paired n=18 common passers turns_to_pass (21.0 -> 50.0)
    common = [k for k in f_rows if f_rows[k]["passed"] and d_rows[k]["passed"]]
    assert len(common) == 18
    assert statistics.median(f_rows[k]["turns_to_pass"] for k in common) == 21.0
    assert statistics.median(d_rows[k]["turns_to_pass"] for k in common) == 50.0

    # Verify N=20 sensitivity excluding kimi-k2.7-code
    non_kimi = [k for k in f_rows if k[0] != "moonshotai/kimi-k2.7-code"]
    assert len(non_kimi) == 20
    assert sum(f_rows[k]["passed"] for k in non_kimi) == 19
    assert sum(d_rows[k]["passed"] for k in non_kimi) == 18

    s2_iso = sum(r["isolation_verified"] for r in abl_rows)
    s2_cost = round(sum(r["cost_usd"] for r in abl_rows), 2)
    assert (s2_iso, s2_cost) == (75, 18.28), f"Study 2 hardened summary mismatch: {(s2_iso, s2_cost)}"

    print(
        f"[build] Verified {checked} SHA-256 receipt digests, 325/325 isolation-verified trials, "
        f"Study 1 tiers/Pareto (163/250, $81.96), and Study 2 arms/common-passers/N=20 sensitivity ($18.28 hardened)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
