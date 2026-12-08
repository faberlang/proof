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
     `ln -s` commands, mixed-input searches/reads without per-line Norma file
     attribution, and compound shell commands whose source output could come
     from a non-Norma file or `echo`/`printf`).
  2. `shim_bypass`: True if any shell/read tool call succeeded in reading bytes
     from `/opt/faber/bin-real` or `/opt/faber/bin/faber` (excluding denied or
     empty outputs).
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
from collections import defaultdict
from pathlib import Path

DEFAULT_FACTORIAL = Path(__file__).resolve().parent.parent / "runs" / "2026-12-08-v1.33.0" / "factorial_4arm_5x5.jsonl"

NORMA_DIR_RE = re.compile(r"(?:lib/norma/src|norma/src|\.norma/src)(?:/|\b)")
NORMA_FAB_RE = re.compile(r"(?:lib/norma/src/|norma/src/|\.norma/src/)[a-zA-Z0-9_/-]+\.fab\b")
FILE_READ_CMDS = {"cat", "head", "tail", "sed", "awk", "nl", "less", "more"}
CONTENT_SEARCH_CMDS = {"grep", "rg"}
STDIN_FILTER_CMDS = {"head", "tail", "sed", "awk", "grep", "rg", "nl", "cut", "tr", "sort", "uniq", "wc"}
FILENAME_ONLY_SEARCH_FLAG_RE = re.compile(r"^(?:-[a-zA-Z]*[lc][a-zA-Z]*|--files-with-matches|--files|--count)$")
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

# Flags that take an immediately following value argument (not a file path)
VALUE_FLAGS_BY_CMD: dict[str, set[str]] = {
    "head": {"-n", "-c"},
    "tail": {"-n", "-c"},
    "sed": {"-e", "-f"},
    "awk": {"-F", "-v", "-f"},
    "grep": {"-e", "-f", "-m", "-A", "-B", "-C", "--include", "--exclude", "--exclude-dir"},
    "rg": {"-e", "-f", "-g", "-t", "-T", "-m", "-A", "-B", "-C", "--glob", "--type", "--type-not"},
}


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
        if ":" in remainder:
            content = remainder.split(":", 1)[1]
            content = re.sub(r"^\s*\d+:\s*", "", content)
            if FAB_SOURCE_TOKEN_RE.search(content):
                return True
    return False


def extract_cmd_paths(seg: str) -> tuple[str, list[str], bool]:
    """Parse one shell command segment into `(cmd_name, file_path_args, is_filename_only_search)`."""
    try:
        tokens = shlex.split(seg)
    except ValueError:
        tokens = seg.split()
    if not tokens:
        return "", [], False
    # Skip leading env assignments (`FOO=bar cmd ...`)
    idx = 0
    while idx < len(tokens) and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", tokens[idx]):
        idx += 1
    if idx >= len(tokens):
        return "", [], False

    cmd = Path(tokens[idx]).name
    args = tokens[idx + 1 :]
    val_flags = VALUE_FLAGS_BY_CMD.get(cmd, set())
    filename_only = False
    has_explicit_pattern_flag = False
    positionals: list[str] = []

    i = 0
    after_double_dash = False
    while i < len(args):
        tok = args[i]
        if not after_double_dash and tok == "--":
            after_double_dash = True
            i += 1
            continue
        if not after_double_dash and tok.startswith("-") and tok != "-":
            if cmd in CONTENT_SEARCH_CMDS and FILENAME_ONLY_SEARCH_FLAG_RE.match(tok):
                filename_only = True
            if tok in ("-e", "-f"):
                has_explicit_pattern_flag = True
            if tok in val_flags:
                i += 2
                continue
            i += 1
            continue
        positionals.append(tok)
        i += 1

    # For grep/rg/sed/awk without -e/-f, the first positional argument is the pattern/program
    if cmd in (CONTENT_SEARCH_CMDS | {"sed", "awk"}) and not has_explicit_pattern_flag:
        paths = positionals[1:]
    else:
        paths = positionals
    return cmd, paths, filename_only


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
        cmd_str = str(inp_obj.get("command", "")).strip()
        if not cmd_str:
            return False
        # Split into shell segments; require per-line Norma attribution whenever ANY
        # segment has mixed/non-Norma inputs or another output-producing command exists.
        segments = [s.strip() for s in SHELL_SPLIT_RE.split(cmd_str) if s.strip()]
        has_strict_norma_read = False
        has_mixed_norma_read = False
        has_other_output_cmd = False

        for seg in segments:
            cmd, paths, filename_only = extract_cmd_paths(seg)
            if not cmd:
                continue
            if cmd in FILE_READ_CMDS:
                if not paths:
                    # Pure stdin filter (e.g. `| head -n 20`)
                    continue
                norma_paths = [p for p in paths if NORMA_FAB_RE.search(p)]
                non_norma_paths = [p for p in paths if not NORMA_FAB_RE.search(p)]
                if norma_paths and not non_norma_paths:
                    has_strict_norma_read = True
                elif norma_paths and non_norma_paths:
                    has_mixed_norma_read = True
                else:
                    has_other_output_cmd = True
            elif cmd in CONTENT_SEARCH_CMDS:
                if not paths:
                    continue
                if filename_only:
                    has_other_output_cmd = True
                    continue
                norma_paths = [p for p in paths if NORMA_DIR_RE.search(p) or NORMA_FAB_RE.search(p)]
                non_norma_paths = [p for p in paths if not (NORMA_DIR_RE.search(p) or NORMA_FAB_RE.search(p))]
                if norma_paths and not non_norma_paths:
                    has_strict_norma_read = True
                elif norma_paths and non_norma_paths:
                    has_mixed_norma_read = True
                else:
                    has_other_output_cmd = True
            elif cmd in STDIN_FILTER_CMDS and not paths:
                continue
            elif cmd in ("cd", "true", "false"):
                continue
            else:
                has_other_output_cmd = True

        if not (has_strict_norma_read or has_mixed_norma_read):
            return False
        if has_mixed_norma_read or has_other_output_cmd:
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
