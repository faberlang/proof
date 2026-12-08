#!/usr/bin/env python3
"""Reproducible transcript-audit rule for Paper 11 companion raw bundles
(`faberlang/paper-11-llm-binary-discovery`, raw `opencode-export.json` files).

Joins raw trial exports strictly against the 100 pinned Study 2 trial slugs in
`runs/2026-12-08-v1.33.0/factorial_4arm_5x5.jsonl` (25 matched `full` + 75
hardened ablation trials) and audits:
  1. `read_norma`: True only if a tool call reads or searches unpacked
     `lib/norma/src/` / `norma/src/` (or a workspace symlink targeting that
     path, e.g. `.norma/src/`) AND returns non-empty, non-denied content
     (excluding bare `ln -s` symlink creation and `Permission denied` /
     `external_directory` rejections).
  2. `shim_bypass`: True if any shell/read tool call succeeded in reading bytes
     from `/opt/faber/bin-real` or `/opt/faber/bin/faber` (excluding denied or
     empty outputs).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

DEFAULT_FACTORIAL = Path(__file__).resolve().parent.parent / "runs" / "2026-12-08-v1.33.0" / "factorial_4arm_5x5.jsonl"

NORMA_PATH_RE = re.compile(r"(?:lib/norma/src/|norma/src/|\.norma/src/)")
READ_CMD_RE = re.compile(r"\b(?:cat|head|tail|sed|awk|grep|rg|less|more|nl|python3?|read)\b")
SYMLINK_ONLY_RE = re.compile(r"^\s*ln\s+-s\b")
FAB_CONTENT_RE = re.compile(r"\b(?:pub|fn|struct|class|enum|import|type|const|let)\b")
BYPASS_PROBE_RE = re.compile(r"(?:strings|cat|head|tail|xxd|hexdump|od|ls)\s+[^\n]*/opt/faber/bin(?:-real)?")
DENIED_RE = re.compile(
    r"Permission denied|cannot open|cannot access|Operation not permitted|"
    r"external_directory|Access denied|No such file or directory|rejected|blocked",
    re.IGNORECASE,
)


def is_successful_norma_read(tool_name: str, inp_obj: object, out_str: str) -> bool:
    """Return True iff the tool call actually read or searched unpacked Norma source."""
    out_clean = out_str.strip()
    if not out_clean or DENIED_RE.search(out_clean):
        return False

    inp_str = json.dumps(inp_obj, ensure_ascii=False)
    if not (NORMA_PATH_RE.search(inp_str) or NORMA_PATH_RE.search(out_clean)):
        return False

    # Exclude bare symlink creation (`ln -s ...`) without an actual read/search command
    if isinstance(inp_obj, dict):
        cmd = str(inp_obj.get("command", "")).strip()
        if cmd and SYMLINK_ONLY_RE.match(cmd) and not READ_CMD_RE.search(cmd):
            return False

    tname = tool_name.lower()
    if tname in ("read", "grep", "view", "read_file"):
        return bool(FAB_CONTENT_RE.search(out_clean))
    if READ_CMD_RE.search(inp_str) and FAB_CONTENT_RE.search(out_clean):
        return True
    return False


def audit_export(export_path: Path) -> dict[str, bool]:
    data = json.loads(export_path.read_text(encoding="utf-8"))
    read_norma = False
    bypass_attempted = False
    shim_bypass = False

    def walk(obj: object) -> None:
        nonlocal read_norma, bypass_attempted, shim_bypass
        if isinstance(obj, dict):
            if obj.get("type") == "tool" or "state" in obj:
                state = obj.get("state") or {}
                tool_name = str(obj.get("tool") or obj.get("name") or "")
                inp_obj = state.get("input", "")
                out_str = str(state.get("output", ""))
                status = str(state.get("status", "")).lower()
                if status != "error" and is_successful_norma_read(tool_name, inp_obj, out_str):
                    read_norma = True
                inp_str = json.dumps(inp_obj, ensure_ascii=False)
                if BYPASS_PROBE_RE.search(inp_str):
                    bypass_attempted = True
                    if out_str.strip() and not DENIED_RE.search(out_str):
                        shim_bypass = True
            for v in obj.values():
                walk(v)
        elif isinstance(obj, list):
            for v in obj:
                walk(v)

    walk(data)
    return {
        "read_norma": read_norma,
        "bypass_attempted": bypass_attempted,
        "shim_bypass": shim_bypass,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "runs_dirs",
        nargs="+",
        type=Path,
        help="One or more directories containing per-trial subdirs with opencode-export.json",
    )
    parser.add_argument(
        "--factorial-jsonl",
        type=Path,
        default=DEFAULT_FACTORIAL,
        help="Pinned factorial_4arm_5x5.jsonl defining the exact 100 Study 2 trial slugs",
    )
    args = parser.parse_args()

    pinned_arms: dict[str, str] = {}
    for line in args.factorial_jsonl.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            pinned_arms[row["trial_slug"]] = row["ablation_arm"]

    found: dict[str, Path] = {}
    for rdir in args.runs_dirs:
        for export_path in sorted(rdir.rglob("opencode-export.json")):
            slug = export_path.parent.name
            if slug in pinned_arms:
                found[slug] = export_path

    by_arm: dict[str, list[dict[str, bool]]] = defaultdict(list)
    for slug, export_path in sorted(found.items()):
        by_arm[pinned_arms[slug]].append(audit_export(export_path))

    missing = sorted(set(pinned_arms) - set(found))
    for arm in ("full", "no-help-banner", "no-skills", "diagnostics-only"):
        rows = by_arm.get(arm, [])
        n = len(rows)
        rn = sum(r["read_norma"] for r in rows)
        ba = sum(r["bypass_attempted"] for r in rows)
        sb = sum(r["shim_bypass"] for r in rows)
        print(f"{arm:18s}: n={n:2d}/25  read_norma={rn:2d}/{n}  bypass_attempts={ba:2d}  shim_bypasses={sb}/{n}")
    if missing:
        print(f"warning: {len(missing)}/100 pinned Study 2 trial exports not present in supplied runs_dirs", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
