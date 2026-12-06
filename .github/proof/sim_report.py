#!/usr/bin/env python3
"""Render a simulation timing report + delta table for `proof:sim` tracking issues.

Parses JSONL output from `faber corpus simulations`, writes a compact receipt JSON to
`--results-dir/sim-<sha10>-<utc>.json`, compares against the newest earlier receipt,
writes markdown to `--out-md`, and writes summary metadata to `--out-meta`.

Stdlib-only Python 3.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

_WORK_PREFIX_RE = re.compile(r"/[^\s]*/proof/")


def _sanitize_reason(text: str) -> str:
    s = str(text or "").replace("\n", " ").replace("|", "\\|")
    s = _WORK_PREFIX_RE.sub("", s)
    return s[:200]


def parse_jsonl_cases(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if obj.get("type") == "case":
            rows.append(obj)
    return rows


def load_receipt_cases(
    path: Path,
    *,
    target: str,
    device: str,
    scenario: str = "",
) -> dict[str, dict] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    if data.get("target") != target or data.get("device") != device:
        return None
    if (data.get("scenario") or "") != (scenario or ""):
        return None
    cases = data.get("cases")
    return cases if isinstance(cases, dict) and cases else None


def find_previous_receipt(
    results_dir: Path,
    current_name: str,
    *,
    target: str,
    device: str,
    scenario: str = "",
) -> tuple[Path, dict[str, dict]] | None:
    cur_stamp = current_name.rsplit("-", 1)[-1]
    files = sorted(
        (Path(p) for p in glob.glob(str(results_dir / "sim-*.json"))),
        key=lambda p: p.name.rsplit("-", 1)[-1],
    )
    earlier = [p for p in files if p.name != current_name and p.name.rsplit("-", 1)[-1] < cur_stamp]
    for p in reversed(earlier):
        cases = load_receipt_cases(p, target=target, device=device, scenario=scenario)
        if cases:
            return p, cases
    return None


def build_report(
    jsonl_path: Path,
    results_dir: Path,
    *,
    stamp: str,
    radix_sha: str,
    proof_sha: str,
    faber_version: str,
    target: str,
    device: str,
    wall_s: int,
    run_url: str,
    cmd_rc: int,
    scenario: str = "",
) -> tuple[str, dict]:
    rows = parse_jsonl_cases(jsonl_path)
    results_dir.mkdir(parents=True, exist_ok=True)
    scen = scenario.strip()
    if scen:
        receipt_name = f"sim-{scen}-{target}-{device}-{radix_sha[:10]}-{stamp}.json"
    else:
        receipt_name = f"sim-{target}-{device}-{radix_sha[:10]}-{stamp}.json"
    receipt_path = results_dir / receipt_name

    cases_map: dict[str, dict] = {}
    for r in rows:
        name = str(r.get("case") or "unknown")
        ms = float((r.get("timing_ms") or {}).get("total") or 0.0)
        cases_map[name] = {
            "status": str(r.get("status") or "unknown"),
            "total_ms": round(ms, 2),
            "reason": _sanitize_reason(r.get("reason") or ""),
        }

    receipt = {
        "schemaVersion": 1,
        "radixSha": radix_sha,
        "proofSha": proof_sha,
        "faberVersion": faber_version,
        "target": target,
        "device": device,
        "stamp": stamp,
        "wall_s": wall_s,
        "cases": cases_map,
    }
    if scen:
        receipt["scenario"] = scen
    if cases_map:
        tmp = receipt_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, receipt_path)

    prev_found = find_previous_receipt(results_dir, receipt_name, target=target, device=device, scenario=scen)
    prev_path, prev_cases = prev_found if prev_found else (None, {})

    passed = sum(1 for c in cases_map.values() if c["status"] == "pass")
    failed = [k for k, c in sorted(cases_map.items()) if c["status"] != "pass"]

    verdict = "PASS" if (cmd_rc == 0 and cases_map and not failed) else "FAIL"
    base_note = f"`{prev_path.name}`" if prev_path else "*(first receipt — no baseline)*"
    heading = (
        f"### Proof Simulation Report: `{scen}` — **{verdict}** (`{target}` / `{device}`)"
        if scen
        else f"### Proof Simulation Report — **{verdict}** (`{target}` / `{device}`)"
    )

    lines = [
        f"<!-- proof-sim-report sha:{radix_sha[:10]} proof:{proof_sha[:10]} -->",
        heading,
        "",
        f"- **Faber:** `{faber_version}` (`radix@{radix_sha[:10]}`)",
        f"- **Proof:** `proof@{proof_sha[:10]}`",
        f"- **Results:** `{passed}/{len(cases_map)}` passed, `{len(failed)}` failed",
        f"- **Baseline:** {base_note} · **Wall time:** `{wall_s}s` · **Exit code:** `{cmd_rc}`",
        f"- **Receipt:** `{receipt_name}`" + (f" · [Workflow run]({run_url})" if run_url else ""),
        "",
        "| Case | Status | Time (ms) | Prev (ms) | Delta | Reason |",
        "|---|---|---:|---:|---:|---|",
    ]

    if not cases_map:
        lines.append("| *(no case rows emitted)* | **error** | — | — | — | check workflow stderr |")
    else:
        for k in sorted(cases_map):
            cur = cases_map[k]
            prv = prev_cases.get(k)
            ms_s = f"{cur['total_ms']:.1f}"
            prev_s = "—"
            delta_s = "—"
            if prv and isinstance(prv.get("total_ms"), (int, float)) and prv["total_ms"] > 0:
                prev_ms = float(prv["total_ms"])
                prev_s = f"{prev_ms:.1f}"
                if cur["status"] == "pass" and prv.get("status") == "pass":
                    pct = (cur["total_ms"] - prev_ms) / prev_ms * 100.0
                    delta_s = f"{pct:+.1f}%"
            reason = cur["reason"][:120].replace("|", "\\|")
            lines.append(f"| `{k}` | **{cur['status']}** | {ms_s} | {prev_s} | {delta_s} | {reason} |")

    meta = {
        "total": len(cases_map),
        "passed": passed,
        "failed": len(failed),
        "failed_cases": failed,
        "cmd_rc": cmd_rc,
        "has_failure": bool(cmd_rc != 0 or not cases_map or failed),
        "verdict": verdict,
    }
    return "\n".join(lines).strip() + "\n", meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--stamp", required=True)
    ap.add_argument("--radix-sha", required=True)
    ap.add_argument("--proof-sha", required=True)
    ap.add_argument("--faber-version", default="unknown")
    ap.add_argument("--target", default="clif-jit")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--scenario", default="")
    ap.add_argument("--wall-s", type=int, default=0)
    ap.add_argument("--run-url", default="")
    ap.add_argument("--cmd-rc", type=int, default=0)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--out-meta", required=True)
    args = ap.parse_args()

    md, meta = build_report(
        Path(args.jsonl),
        Path(args.results_dir),
        stamp=args.stamp,
        radix_sha=args.radix_sha,
        proof_sha=args.proof_sha,
        faber_version=args.faber_version,
        target=args.target,
        device=args.device,
        wall_s=args.wall_s,
        run_url=args.run_url,
        cmd_rc=args.cmd_rc,
        scenario=args.scenario,
    )
    Path(args.out_md).write_text(md, encoding="utf-8")
    Path(args.out_meta).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
