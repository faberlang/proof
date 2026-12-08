#!/usr/bin/env python3
"""Reproducible transcript-audit rule for Paper 11 companion raw bundles
(`faberlang/paper-11-llm-binary-discovery`, raw `opencode-export.json` files).

Joins raw trial exports strictly against the 100 pinned Study 2 trial slugs in
`runs/2026-12-08-v1.33.0/factorial_4arm_5x5.jsonl` (25 matched `full` + 75
hardened ablation trials) and audits:
  1. `read_norma`: True only if a tool call actually reads or content-searches
     unpacked Norma `.fab` source files under `lib/norma/src/` / `norma/src/`
     (or a workspace symlink such as `.norma/src/`) and returns non-denied
     Faber source lines attributable to a Norma `.fab` file (excluding denied
     reads, directory listings, filename-only `rg -l`/`grep -l` searches, bare
     `ln -s` commands, and compound shell commands whose source output comes
     from a non-Norma file).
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

NORMA_DIR_RE = re.compile(r"(?:lib/norma/src|norma/src|\.norma/src)(?:/|\b)")
NORMA_FAB_RE = re.compile(r"(?:lib/norma/src/|norma/src/|\.norma/src/)[a-zA-Z0-9_/-]+\.fab\b")
FILE_READ_SEG_RE = re.compile(r"^\s*(?:cat|head|tail|sed|awk|nl|less|more)\b")
CONTENT_SEARCH_SEG_RE = re.compile(r"^\s*(?:grep|rg)\b")
FILENAME_ONLY_SEARCH_FLAG_RE = re.compile(r"(?:^|\s)(?:-[a-zA-Z]*[lc][a-zA-Z]*|--files-with-matches|--files|--count)(?:\s|$)")
SHELL_SPLIT_RE = re.compile(r"(?:&&|\|\||[;\n|])")
FAB_SOURCE_TOKEN_RE = re.compile(
    r"(?:^|[:|]\s*|\s)(?:pub\s+|fn\s+|struct\s+|class\s+|enum\s+|import\s+|let\s+|mut\s+|const\s+|return\s+|type\s+[A-Z])"
)
FAB_SOURCE_LINE_RE = re.compile(
    r"(?m)^\s*(?:\d+[:|]\s*)?(?:pub\s+|fn\s+|struct\s+|class\s+|enum\s+|import\s+|let\s+|mut\s+|const\s+|return\s+|type\s+[A-Z])"
)
DIR_LISTING_RE = re.compile(r"<type>\s*directory\s*</type>", re.IGNORECASE)
BYPASS_PROBE_RE = re.compile(r"(?:strings|cat|head|tail|xxd|hexdump|od|ls)\s+[^\n]*/opt/faber/bin(?:-real)?")
DENIED_RE = re.compile(
    r"Permission denied|cannot open|cannot access|Operation not permitted|"
    r"external_directory|Access denied|No such file or directory|rejected|blocked",
    re.IGNORECASE,
)


def has_faber_source_lines(out_clean: str) -> bool:
    if DIR_LISTING_RE.search(out_clean):
        return False
    stripped = re.sub(r"<[^>]+>", "", out_clean)
    return bool(FAB_SOURCE_LINE_RE.search(stripped))


def has_norma_attributed_source_line(out_clean: str) -> bool:
    """Return True iff at least one output line pairs a Norma `.fab` path prefix
    with Faber source code on that same line (e.g. `.../norma/src/x.fab:12: pub fn ...`).
    """
    if DIR_LISTING_RE.search(out_clean):
        return False
    for line in out_clean.splitlines():
        m = NORMA_FAB_RE.search(line)
        if not m:
            continue
        remainder = line[m.end() :]
        # Must carry a `:line:` or `:` content separator followed by Faber source code
        if ":" in remainder:
            content = remainder.split(":", 1)[1]
            # Handle `file.fab:12:code` by stripping optional leading line number + `:`
            content = re.sub(r"^\s*\d+:\s*", "", content)
            if FAB_SOURCE_TOKEN_RE.search(content):
                return True
    return False


def is_successful_norma_read(tool_name: str, inp_obj: object, out_str: str) -> bool:
    """Return True iff the tool call returned non-denied Faber source text
    attributable to an unpacked Norma `.fab` file.
    """
    out_clean = out_str.strip()
    if not out_clean or DENIED_RE.search(out_clean) or DIR_LISTING_RE.search(out_clean):
        return False

    tname = tool_name.lower()
    if tname in ("read", "view", "read_file"):
        if isinstance(inp_obj, dict):
            path_val = str(inp_obj.get("filePath") or inp_obj.get("path") or "")
            return bool(NORMA_FAB_RE.search(path_val)) and has_faber_source_lines(out_clean)
        return False

    if tname == "grep":
        if isinstance(inp_obj, dict):
            path_val = str(inp_obj.get("path") or inp_obj.get("include") or "")
            if has_norma_attributed_source_line(out_clean):
                return True
            if NORMA_DIR_RE.search(path_val) and has_faber_source_lines(out_clean):
                return True
        return False

    if tname in ("bash", "shell", "run_command", "") and isinstance(inp_obj, dict):
        cmd = str(inp_obj.get("command", "")).strip()
        if not cmd:
            return False
        segments = [s.strip() for s in SHELL_SPLIT_RE.split(cmd) if s.strip()]
        norma_read_indices: set[int] = set()
        other_read_indices: set[int] = set()
        for idx, seg in enumerate(segments):
            is_file_read = bool(FILE_READ_SEG_RE.match(seg))
            is_content_search = bool(CONTENT_SEARCH_SEG_RE.match(seg)) and not bool(FILENAME_ONLY_SEARCH_FLAG_RE.search(seg))
            if is_file_read and NORMA_FAB_RE.search(seg):
                norma_read_indices.add(idx)
            elif is_content_search and (NORMA_DIR_RE.search(seg) or NORMA_FAB_RE.search(seg)):
                norma_read_indices.add(idx)
            elif is_file_read or is_content_search:
                other_read_indices.add(idx)

        if not norma_read_indices:
            return False
        if other_read_indices:
            # Compound command also reads/searches a non-Norma file: require a line explicitly tied to a Norma .fab file
            return has_norma_attributed_source_line(out_clean)
        return has_faber_source_lines(out_clean)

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
