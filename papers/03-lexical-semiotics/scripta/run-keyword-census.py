#!/usr/bin/env python3
"""Reproducible 234-keyword x 9-slot census runner (2,106 checks) for Paper 03 (Table 2).

Candidate set:
  All 234 unique ASCII-identifier English keyword spellings matching
  `^[A-Za-z_][A-Za-z0-9_]*$` in the active `en` locale pack.

Usage:
  python3 papers/03-lexical-semiotics/scripta/run-keyword-census.py --faber ~/.faber/bin/faber
  python3 papers/03-lexical-semiotics/scripta/run-keyword-census.py --faber ~/.faber/bin/faber --json
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

# English keyword spellings from the Faber 1.45.0 locale pack, filtered to ASCII identifiers.
EN_KEYWORDS: tuple[str, ...] = (
    'NaN',
    'air',
    'alias',
    'all',
    'allow',
    'allowed',
    'and',
    'annotation',
    'answer',
    'any',
    'arena',
    'argmax',
    'argmin',
    'args',
    'as',
    'asc',
    'assert',
    'async',
    'async_setup',
    'async_teardown',
    'at',
    'await',
    'axis',
    'backward',
    'batch',
    'be',
    'bench',
    'between',
    'bin',
    'binding',
    'bits',
    'bound_resource_binding',
    'break',
    'call',
    'capture',
    'carry',
    'case',
    'catch',
    'causal',
    'ceil',
    'class',
    'cli',
    'closing',
    'coalesce',
    'code',
    'column',
    'command',
    'commands',
    'comptime',
    'const',
    'continue',
    'contract',
    'conversion',
    'copy',
    'count',
    'cursor',
    'debug',
    'default',
    'deny',
    'deprecated',
    'desc',
    'describe',
    'description',
    'device',
    'do',
    'each',
    'elif',
    'eligible',
    'else',
    'embed',
    'empty',
    'enum',
    'errors',
    'exclusive',
    'exit',
    'expect_failure',
    'external',
    'faber',
    'false',
    'field',
    'first',
    'flaky',
    'floor',
    'fn',
    'for',
    'forma',
    'format',
    'fragment',
    'fragment_output',
    'from',
    'full',
    'future',
    'generator',
    'global',
    'guard',
    'half',
    'half_even',
    'hex',
    'if',
    'implements',
    'import',
    'inclusive',
    'interface',
    'interleaved',
    'internal',
    'is',
    'json',
    'kernel',
    'lambda',
    'lane',
    'le',
    'let',
    'line',
    'long',
    'lower',
    'main',
    'map',
    'match',
    'max',
    'meta',
    'methodus',
    'min',
    'mir',
    'module',
    'mut',
    'name',
    'not',
    'note',
    'null',
    'oct',
    'only',
    'only_in',
    'open',
    'operand',
    'option',
    'optional',
    'options',
    'or',
    'order',
    'ordering',
    'own',
    'page',
    'panic',
    'param',
    'pass',
    'per',
    'pipeline',
    'point',
    'print',
    'private',
    'product',
    'protected',
    'public',
    'pure',
    'radix',
    'range',
    'ratio',
    'read',
    'readonly',
    'reduce',
    'ref',
    'reject',
    'relaxed',
    'rename',
    'repeat',
    'replace',
    'require',
    'resource_binding',
    'rest',
    'retired',
    'return',
    'reverse',
    'role',
    'route',
    'scan',
    'schema',
    'self',
    'setup',
    'shader_contract',
    'shared',
    'short',
    'signed',
    'since',
    'sinking',
    'size',
    'skip',
    'sort',
    'space',
    'spread',
    'static',
    'step',
    'stop',
    'stream',
    'sum',
    'switch',
    'tag',
    'target',
    'teardown',
    'test',
    'then',
    'thread',
    'throw',
    'throws',
    'tier',
    'timeout',
    'todo',
    'total',
    'trap',
    'true',
    'trunc',
    'tuple',
    'type',
    'union',
    'unsafe',
    'unsigned',
    'unstable',
    'until',
    'upper',
    'variant',
    'varying',
    'version',
    'vertex_layout',
    'via',
    'visibility',
    'warn',
    'when',
    'while',
    'with',
    'within',
    'without',
    'word',
    'wrapping',
    'write',
    'yield',
)

# Complete probe source templates for all 9 syntactic slots in Paper 03 Table 2.
SLOT_TEMPLATES: tuple[tuple[str, str], ...] = (
    ("local_binding", "main {{\n    let signed {w} ← 1\n}}\n"),
    ("parameter", "fn f(signed {w}) → signed {{\n    return 1\n}}\nmain {{}}\n"),
    ("class_field", "class C {{\n    let signed {w}\n}}\nmain {{}}\n"),
    ("function_name", "fn {w}() → signed {{\n    return 1\n}}\nmain {{}}\n"),
    ("constructor_field", "class C {{\n    let signed {w}\n}}\nmain {{\n    let C c ← C {{ {w} ← 1 }}\n}}\n"),
    ("class_name", "class {w} {{\n    let signed x\n}}\nmain {{}}\n"),
    ("value_read", "main {{\n    let signed {w} ← 1\n    let signed y ← {w} + 1\n}}\n"),
    ("return_tail", "fn f() → signed {{\n    let signed {w} ← 1\n    return {w} + 1\n}}\nmain {{}}\n"),
    ("call_head", "fn {w}() → signed {{\n    return 1\n}}\nmain {{\n    let signed y ← {w}()\n}}\n"),
)

# Reference per-slot failing word sets recorded against faber 1.33.0 in Paper 03 Table 2.
EXPECTED_FAILS_1_33: dict[str, set[str]] = {
    "local_binding": set(),
    "parameter": set(),
    "class_field": set(),
    "function_name": {"forma"},
    "constructor_field": {"spread"},
    "class_name": {"any", "forma", "json", "map", "range"},
    "value_read": {"call", "comptime", "lambda", "not", "only", "self", "tuple", "variant"},
    "return_tail": {"await", "call", "comptime", "lambda", "not", "only", "self", "thread", "tuple", "variant"},
    "call_head": {
        "call", "comptime", "copy", "false", "fn", "forma", "format", "lambda",
        "not", "null", "only", "own", "self", "true", "tuple", "variant",
    },
}

EXPECTED_FAILS_1_45: dict[str, set[str]] = {
    "local_binding": set(), "parameter": set(), "class_field": set(),
    "function_name": set(), "constructor_field": set(),
    "class_name": {"any", "async", "generator", "json", "map", "range"},
    "value_read": {"comptime", "lambda", "tuple", "variant"},
    "return_tail": {"await", "comptime", "lambda", "thread", "tuple", "variant"},
    "call_head": {"comptime", "copy", "false", "fn", "format", "lambda", "null", "own", "pass", "true", "tuple", "variant"},
}

DIAG_RE = re.compile(r"E\d{4}")


def run_census(faber: Path, workers: int) -> dict[str, dict[str, object]]:
    faber_str = str(faber.resolve())
    with tempfile.TemporaryDirectory(prefix="paper03-keyword-census-") as td:
        tdp = Path(td)
        tasks: list[tuple[str, str, Path]] = []
        for s_idx, (slot, tmpl) in enumerate(SLOT_TEMPLATES):
            for w_idx, word in enumerate(EN_KEYWORDS):
                p = tdp / f"s{s_idx}_{w_idx}.fab"
                p.write_text(tmpl.format(w=word), encoding="utf-8")
                tasks.append((slot, word, p))

        def check_one(item: tuple[str, str, Path]) -> tuple[str, str, int, list[str]]:
            slot, word, path = item
            proc = subprocess.run(
                [faber_str, "check", "--no-diagnostics", str(path)],
                capture_output=True,
                text=True,
            )
            codes = sorted(set(DIAG_RE.findall(proc.stdout + proc.stderr)))
            return slot, word, proc.returncode, codes

        failures: dict[str, list[dict[str, object]]] = {slot: [] for slot, _ in SLOT_TEMPLATES}
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for slot, word, rc, codes in ex.map(check_one, tasks):
                if rc != 0:
                    failures[slot].append({"word": word, "rc": rc, "codes": codes})

    summary: dict[str, dict[str, object]] = {}
    total = len(EN_KEYWORDS)
    for slot, _ in SLOT_TEMPLATES:
        slot_fails = sorted(failures[slot], key=lambda item: str(item["word"]))
        summary[slot] = {
            "total": total,
            "pass": total - len(slot_fails),
            "fail": len(slot_fails),
            "failures": slot_fails,
        }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faber", type=Path, required=True, help="Path to faber binary")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker count (default: 8)")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit full JSON report")
    parser.add_argument(
        "--assert-paper-1-45",
        action="store_true",
        help="Fail if per-slot failing words differ from Paper 03 Table 2 (faber 1.45.0)",
    )
    args = parser.parse_args()

    summary = run_census(args.faber, args.workers)
    if args.as_json:
        payload = {
            "keywords_count": len(EN_KEYWORDS),
            "slots_count": len(SLOT_TEMPLATES),
            "total_checks": len(EN_KEYWORDS) * len(SLOT_TEMPLATES),
            "slots": summary,
        }
        print(json.dumps(payload, indent=2))
    else:
        total_checks = len(EN_KEYWORDS) * len(SLOT_TEMPLATES)
        print(f"Paper 03 keyword census: {len(EN_KEYWORDS)} words x {len(SLOT_TEMPLATES)} slots = {total_checks} checks")
        for slot, _ in SLOT_TEMPLATES:
            entry = summary[slot]
            fail_words = [
                f"{f['word']}({'/'.join(f['codes']) if f['codes'] else f['rc']})"
                for f in entry["failures"]
            ]
            detail = ", ".join(fail_words) if fail_words else "None"
            print(f"  {slot:18s} {entry['pass']:3d}/{entry['total']} pass ({entry['fail']:2d} fail): {detail}")

    if args.assert_paper_1_45:
        mismatches = []
        for slot, expected in EXPECTED_FAILS_1_45.items():
            actual = {str(f["word"]) for f in summary[slot]["failures"]}
            if actual != expected:
                mismatches.append((slot, sorted(expected), sorted(actual)))
        if mismatches:
            for slot, exp, act in mismatches:
                print(f"error: slot {slot} expected fails {exp}, got {act}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
