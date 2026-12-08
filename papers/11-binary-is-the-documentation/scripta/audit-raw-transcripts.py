#!/usr/bin/env python3
"""Reproducible transcript-audit rule for Paper 11 companion raw bundles
(`faberlang/paper-11-llm-binary-discovery`, raw `opencode-export.json` files).

Joins raw trial exports strictly against the 100 pinned Study 2 trial slugs in
`runs/2026-12-08-v1.33.0/factorial_4arm_5x5.jsonl` (25 matched `full` + 75
hardened ablation trials) and audits:
  1. `read_norma`: True only if a tool call returns non-denied Faber source
     lines attributable to an unpacked Norma `.fab` file under
     `lib/norma/src/` / `norma/src/` (or a workspace symlink `.norma/src/`).
     For shell commands, unprefixed source lines are accepted ONLY for a
     strict allowlist of simple, single-source Norma reads (`cat`/`head`/
     `tail`/`nl` with exclusively Norma `.fab` operands, or single-target
     `grep`/`rg` with allowlisted non-suppressing flags and exactly one Norma
     target); ANY mixed-input, compound, or non-allowlisted option form
     (e.g. `grep -h --regexp=...`) fails closed and requires an explicit
     per-line Norma `.fab` path prefix paired with Faber source code.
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
SHELL_SPLIT_RE = re.compile(r"(?:&&|\|\||[;\n|])")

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


NORMA_LINE_PREFIX_RE = re.compile(
    r"^(?:\./|/|~/)?(?:[^\s:]*/)?(?:lib/norma/src/|norma/src/|\.norma/src/)[a-zA-Z0-9_/-]+\.fab:(?:\d+:)?(.*)$"
)


def has_norma_attributed_source_line(out_clean: str) -> bool:
    """Return True iff at least one output line begins with a Norma `.fab` file path
    prefix (`.../norma/src/x.fab:` or `.../norma/src/x.fab:12:`) followed by Faber
    source code on that same line.
    """
    if DIR_LISTING_RE.search(out_clean):
        return False
    for line in out_clean.splitlines():
        m = NORMA_LINE_PREFIX_RE.match(line)
        if m and FAB_SOURCE_TOKEN_RE.search(m.group(1)):
            return True
    return False


def segment_has_norma_file_operand(tokens: list[str]) -> bool:
    """Return True iff `tokens` invokes a file-read or content-search command with
    at least one Norma path as a file/directory operand (never as a search pattern).
    """
    if not tokens:
        return False
    cmd = Path(tokens[0]).name
    if cmd not in (SIMPLE_READ_CMDS | SIMPLE_SEARCH_CMDS | {"sed", "awk", "less", "more"}):
        return False
    args = tokens[1:]
    has_explicit_pattern = False
    positionals: list[str] = []
    val_flags_by_cmd: dict[str, set[str]] = {
        "head": {"-n", "-c"},
        "tail": {"-n", "-c"},
        "sed": {"-e", "-f"},
        "awk": {"-F", "-v", "-f"},
        "grep": {"-e", "-f", "-m", "-A", "-B", "-C", "--regexp", "--file", "--include", "--exclude", "--exclude-dir"},
        "rg": {"-e", "-f", "-g", "-t", "-T", "-m", "-A", "-B", "-C", "--regexp", "--file", "--glob", "--type", "--type-not"},
    }
    val_flags = val_flags_by_cmd.get(cmd, set())
    i = 0
    after_dd = False
    while i < len(args):
        tok = args[i]
        if not after_dd and tok == "--":
            after_dd = True
            i += 1
            continue
        if not after_dd and tok.startswith("-") and tok != "-":
            if tok in ("-e", "-f", "--regexp", "--file") or tok.startswith(("--regexp=", "--file=", "-e", "-f")):
                has_explicit_pattern = True
            if tok in val_flags:
                i += 2
                continue
            i += 1
            continue
        positionals.append(tok)
        i += 1
    if cmd in (SIMPLE_SEARCH_CMDS | {"sed", "awk"}) and not has_explicit_pattern:
        file_operands = positionals[1:]
    else:
        file_operands = positionals
    if cmd in SIMPLE_SEARCH_CMDS:
        return any(NORMA_FAB_RE.search(p) or NORMA_DIR_RE.search(p) for p in file_operands)
    return any(NORMA_FAB_RE.search(p) for p in file_operands)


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
    """Return True iff `tokens` is an unambiguous, allowlisted read/search command
    whose ONLY input target(s) are unpacked Norma files/directories (zero unknown
    flags, zero `-h`/`-l`/`-c`/`--regexp`/`-e`/`-f`, zero non-Norma paths).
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
                return False  # Unrecognized flag -> fail closed
            paths.append(tok)
            i += 1
        return bool(paths) and all(NORMA_FAB_RE.search(p) for p in paths)

    if cmd in SIMPLE_SEARCH_CMDS:
        positionals: list[str] = []
        for tok in args:
            if tok.startswith("-"):
                if tok in SAFE_SEARCH_FLAGS:
                    continue
                return False  # Any other flag (e.g. -h, -l, -c, --regexp=, -e, -f) -> fail closed
            positionals.append(tok)
        # Strictly require exactly 2 positionals: (pattern, single_norma_target)
        if len(positionals) != 2:
            return False
        target = positionals[1]
        return bool(NORMA_FAB_RE.search(target) or NORMA_DIR_RE.search(target))

    return False


def is_pure_stdin_filter(tokens: list[str]) -> bool:
    """Return True iff `tokens` is a simple stdin-only filter (`head -n 20`, `tail -n 10`, etc.) with zero file args."""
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
        return False  # Any positional file operand disqualifies it as a pure stdin filter
    return True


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
        # Fast path 1: explicit start-of-line Norma `.fab:` attribution in output from a shell
        # command that invokes a file-read or content-search utility with a Norma file operand.
        all_segs = [s.strip() for s in SHELL_SPLIT_RE.split(cmd_str) if s.strip()]
        has_norma_operand = any(
            (toks := tokenize_shell_segment(seg)) is not None and segment_has_norma_file_operand(toks)
            for seg in all_segs
        )
        if has_norma_operand and has_norma_attributed_source_line(out_clean):
            return True
        # Fast path 2 (fail-closed): only accept unprefixed Faber source lines if the shell
        # command is strictly a single allowlisted Norma-only read/search optionally piped
        # into pure stdin filters (zero compound ops, command substitutions, or redirections).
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
