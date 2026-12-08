#!/usr/bin/env python3
"""Verify Paper 11 permanent receipts (SHA-256 digests, cross-file reconciliation,
and exact headline empirical invariants cited in the manuscript).
"""

from __future__ import annotations

import hashlib
import json
import statistics
import sys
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

    # Exact reconciliation of factorial_4arm_5x5.jsonl against source JSONLs
    main_by_slug = {r["trial_slug"]: r for r in main_rows}
    abl_by_slug = {r["trial_slug"]: r for r in abl_rows}
    for row in fac_rows:
        slug = row["trial_slug"]
        src = main_by_slug[slug] if row["ablation_arm"] == "full" else abl_by_slug[slug]
        for k, v in row.items():
            if k == "study_split":
                continue
            assert src.get(k) == v, f"factorial mismatch on {slug}.{k}: {v!r} != {src.get(k)!r}"

    # 3. Verify Study 1 headline aggregates
    s1_pass = sum(r["passed"] for r in main_rows)
    s1_cal = sum(r["passed"] for r in main_rows if r["task_split"] == "calibration")
    s1_held = sum(r["passed"] for r in main_rows if r["task_split"] == "held-out")
    s1_warn = sum(r["warnings_clean"] for r in main_rows)
    s1_iso = sum(r["isolation_verified"] for r in main_rows)
    s1_cost = round(sum(r["cost_usd"] for r in main_rows), 2)

    assert (s1_pass, s1_cal, s1_held, s1_warn, s1_iso, s1_cost) == (163, 71, 92, 180, 250, 81.96), (
        f"Study 1 headline mismatch: {(s1_pass, s1_cal, s1_held, s1_warn, s1_iso, s1_cost)}"
    )

    # 4. Verify Study 2 headline per-arm aggregates
    expected_arms = {
        "full": (23, 30.0, 124.0, 7.2, 3.09),
        "no-help-banner": (22, 43.0, 139.0, 10.4, 4.70),
        "no-skills": (19, 42.0, 151.0, 14.8, 6.23),
        "diagnostics-only": (18, 57.0, 247.0, 26.3, 7.36),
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
        )
        assert got == exp, f"Study 2 arm {arm} mismatch: got {got}, expected {exp}"

    s2_iso = sum(r["isolation_verified"] for r in abl_rows)
    s2_cost = round(sum(r["cost_usd"] for r in abl_rows), 2)
    assert (s2_iso, s2_cost) == (75, 18.28), f"Study 2 hardened summary mismatch: {(s2_iso, s2_cost)}"

    print(
        f"[build] Verified {checked} SHA-256 receipt digests, 325/325 isolation-verified trials, "
        f"and exact Study 1 (163/250, $81.96) & Study 2 (23->22->19->18/25, $18.28 hardened) invariants."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
