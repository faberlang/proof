#!/usr/bin/env python3
"""Reproducible transcript-audit rule for Paper 11 companion raw bundles
(`faberlang/paper-11-llm-binary-discovery`, raw `opencode-export.json` files).

Joins raw trial exports strictly against the 100 pinned Study 2 trial slugs in
`runs/2026-12-08-v1.33.0/factorial_4arm_5x5.jsonl` (25 matched `full` + 75
hardened ablation trials) and audits:
  1. `read_norma`: True only if a tool call exclusively opens or searches
     unpacked Norma `.fab` source files under `lib/norma/src/` / `norma/src/`
     (or a workspace symlink `.norma/src/`) and returns non-denied Faber source
     lines. Any mixed-input, compound (`&&`/`||`/`;`), filename-suppressed
     (`-h`), filename-only (`-l`/`-c`), redirected, or non-allowlisted shell
     invocation fails closed (`False`) so non-Norma file text can never be
     misattributed to Norma.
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

NORMA_DIR_RE = re.compile(r"^(?:\./|/|~/)?(?:[^\s:]*/)?(?:lib/norma/src|norma/src|\.norma/src)/?$")
NORMA_FAB_RE = re.compile(r"^(?:\./|/|~/)?(?:[^\s:]*/)?(?:lib/norma/src/|norma/src/|\.norma/src/)[a-zA-Z0-9_/-]+\.fab$")

SIMPLE_READ_CMDS = {"cat", "head", "tail", "nl"}
SIMPLE_SEARCH_CMDS = {"grep", "rg"}
SIMPLE_STDIN_FILTERS = {"head", "tail", "nl", "cat", "cut", "tr", "sort", "uniq"}

SAFE_READ_BOOL_FLAGS = {"-n", "-b", "-v", "--number"}
SAFE_READ_NUM_FLAGS = {"-n", "-c"}
SAFE_SEARCH_FLAGS = {
    "-n",
    "-i",
    "-E",
    "-F",
    "-w",
    "-H",
    "-r",
    "-R",
    "--line-number",
    "--ignore-case",
    "--with-filename",
    "--fixed-strings",
    "--extended-regexp",
}

FAB_SOURCE_LINE_RE = re.compile(
    r"(?m)^\s*(?:(?:[^\s:]+\.fab:)?(?:\d+[:|]\s*))?(?:pub\s+|fn\s+|struct\s+|class\s+|enum\s+|import\s+|let\s+|mut\s+|const\s+|return\s+|type\s+[A-Z])"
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


def tokenize_shell_segment(seg: str) -> list[str] | None:
    try:
        tokens = shlex.split(seg)
    except ValueError:
        return None
    idx = 0
    while idx < len(tokens) and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", tokens[idx]):
        idx += 1
    return tokens[idx:] if idx < len(tokens) else []


def is_strictly_norma_only_segment(tokens: list[str]) -> bool:
    """Return True iff `tokens` is an allowlisted single-purpose read/search command
    that exclusively opens unpacked Norma source path(s) (zero non-Norma files,
    zero unknown flags, zero `-h`/`-l`/`-c`/`--regexp`/`-e`/`-f`).
    """
    if not tokens:
        return False
    cmd = Path(tokens[0]).name
    args = tokens[1:]

    if cmd in SIMPLE_READ_CMDS:
        paths: list[str] = []
        i = 0
        while i < len(args):
            tok = args[i]
            if tok.startswith("-") and tok != "-":
                if cmd in ("head", "tail") and tok in SAFE_READ_NUM_FLAGS and i + 1 < len(args) and args[i + 1].lstrip("+-").isdigit():
                    i += 2
                    continue
                if cmd in ("head", "tail") and re.match(r"^-[nc]?\d+$", tok):
                    i += 1
                    continue
                if cmd in ("cat", "nl") and tok in SAFE_READ_BOOL_FLAGS:
                    i += 1
                    continue
                return False
            paths.append(tok)
            i += 1
        return bool(paths) and all(NORMA_FAB_RE.match(p) for p in paths)

    if cmd in SIMPLE_SEARCH_CMDS:
        positionals: list[str] = []
        for tok in args:
            if tok.startswith("-"):
                if tok in SAFE_SEARCH_FLAGS:
                    continue
                return False
            positionals.append(tok)
        if len(positionals) != 2:
            return False
        target = positionals[1]
        return bool(NORMA_FAB_RE.match(target) or NORMA_DIR_RE.match(target))

    return False


def is_pure_stdin_filter(tokens: list[str]) -> bool:
    """Return True iff `tokens` is a stdin-only filter (`head -n 20`, etc.) with zero file operands."""
    if not tokens:
        return False
    cmd = Path(tokens[0]).name
    if cmd not in SIMPLE_STDIN_FILTERS:
        return False
    args = tokens[1:]
    i = 0
    while i < len(args):
        tok = args[i]
        if tok.startswith("-"):
            if cmd in ("head", "tail") and tok in SAFE_READ_NUM_FLAGS and i + 1 < len(args) and args[i + 1].lstrip("+-").isdigit():
                i += 2
                continue
            if cmd in ("head", "tail") and re.match(r"^-[nc]?\d+$", tok):
                i += 1
                continue
            if tok in SAFE_READ_BOOL_FLAGS:
                i += 1
                continue
            return False
        return False
    return True


def is_successful_norma_read(tool_name: str, inp_obj: object, out_str: str) -> bool:
    """Return True iff the tool call exclusively opened/searched unpacked Norma
    source file(s) and returned non-denied Faber source lines.
    """
    out_clean = out_str.strip()
    if not out_clean or DENIED_RE.search(out_clean) or not has_faber_source_lines(out_clean):
        return False

    tname = tool_name.lower()
    if tname in ("read", "view", "read_file"):
        if isinstance(inp_obj, dict):
            path_val = str(inp_obj.get("filePath") or inp_obj.get("path") or "").strip()
            return bool(NORMA_FAB_RE.match(path_val))
        return False

    if tname == "grep":
        if isinstance(inp_obj, dict):
            path_val = str(inp_obj.get("path") or "").strip()
            return bool(NORMA_DIR_RE.match(path_val) or NORMA_FAB_RE.match(path_val))
        return False

    if tname in ("bash", "shell", "run_command", "") and isinstance(inp_obj, dict):
        cmd_str = str(inp_obj.get("command", "")).strip()
        if not cmd_str:
            return False
        # Fail closed on any compound command, subshell, command substitution, or redirection
        if any(op in cmd_str for op in ("&&", "||", ";", "\n", "$(", "`", "<", ">")):
            return False
        pipe_segments = [s.strip() for s in cmd_str.split("|") if s.strip()]
        if not pipe_segments:
            return False
        first_tokens = tokenize_shell_segment(pipe_segments[0])
        if not first_tokens or not is_strictly_norma_only_segment(first_tokens):
            return False
        for tail_seg in pipe_segments[1:]:
            tail_tokens = tokenize_shell_segment(tail_seg)
            if not tail_tokens or not is_pure_stdin_filter(tail_tokens):
                return False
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
