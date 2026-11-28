#!/usr/bin/env python3
"""Run bounded DB0 language probes against one current faber binary.

The default mode is an explicit check/lower baseline verifier. ``--rust`` adds
generated-Rust build/run probes and records the codegen failure for the failable
sync generator. No expected red is accepted without its required identity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]

CASES = [
    ("cursor_direct", HERE / "cursor_direct.fab", False, 0, []),
    ("cursor_return", HERE / "cursor_return.fab", False, 0, []),
    ("cursor_failable", HERE / "cursor_failable.fab", False, 0, []),
    ("cursor_method", HERE / "cursor_method.fab", False, 0, []),
    ("cursor_local", HERE / "cursor_local.fab", False, 0, []),
    ("cursor_sentinel", HERE / "cursor_sentinel.fab", False, 0, []),
    ("cursor_imported", HERE / "cursor_imported", False, 0, []),
    (
        "series_typed",
        HERE / "series_typed.fab",
        False,
        65,
        [
            "SEM008:series_params",
            "SEM008:missing_resolved_type_alias",
            "SEM008:type_name_not_type",
        ],
    ),
    ("lane_pure_check", HERE / "lane_pure.fab", False, 0, []),
    ("lane_pure_lower", HERE / "lane_pure.fab", True, 0, []),
    (
        "lane_row",
        HERE / "lane_row.fab",
        False,
        65,
        ["SEM008:nucleum_host_type", "SEM008:nucleum_trapping_store"],
    ),
    ("lane_effect", HERE / "lane_effect.fab", False, 65, ["SEM008:nucleum_host_effect"]),
    ("lane_host_numeric", HERE / "lane_host_numeric.fab", False, 65, ["SEM010:filum_independence_unproven"]),
    ("lane_host_row", HERE / "lane_host_row.fab", False, 65, ["SEM010:filum_independence_unproven"]),
    ("lane_host_tensor", HERE / "lane_host_tensor.fab", False, 0, []),
]

RUN_CASES = [
    ("cursor_failable", HERE / "cursor_failable.fab", "0\n1\n2\ninjected-row-error\n", "required-behavior"),
    ("cursor_failable_method", HERE / "cursor_failable_method.fab", "0\n1\n2\nmethod-row-error\n", "required-behavior"),
    (
        "cursor_failable_imported",
        HERE / "cursor_failable_imported",
        "0\n1\n2\n",
        "observed-gap: imported failable generator does not deliver the generator error on the runner",
    ),
    (
        "cursor_failable_local",
        HERE / "cursor_failable_local.fab",
        "0\n1\n2\n",
        "observed-gap: iterator conversion does not deliver the generator error on the runner",
    ),
]


def first_diagnostics(text: str) -> list[str]:
    rows: list[str] = []
    for line in text.splitlines():
        if line.startswith(("error[", "warning[")):
            rows.append(line[:240])
        if len(rows) >= 4:
            break
    return rows


def sanitize(text: str) -> str:
    return text.replace(str(REPO), ".")


def relative_path(path: Path) -> str:
    return str(path.relative_to(REPO))


def run_case(faber: str, name: str, path: Path, lower: bool, expected_exit: int, required: list[str]) -> dict[str, object]:
    faber_path = REPO / faber
    command = [relative_path(faber_path), "check"]
    if lower:
        command.append("--lower")
    command.append(relative_path(path))
    exec_command = [str(REPO / command[0]), *command[1:]]
    started = time.monotonic()
    try:
        completed = subprocess.run(
            exec_command,
            cwd=REPO,
            capture_output=True,
            text=True,
            timeout=30,
        )
        elapsed = time.monotonic() - started
        output = completed.stdout + completed.stderr
        return {
            "name": name,
            "path": relative_path(path),
            "command": command,
            "lower": lower,
            "exit": completed.returncode,
            "seconds": round(elapsed, 3),
            "diagnostics": first_diagnostics(sanitize(output)),
            "output_tail": sanitize(output[-1200:]),
            "expected_exit": expected_exit,
            "required_diagnostics": required,
            "ok": completed.returncode == expected_exit
            and all(identity in output for identity in required),
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "name": name,
            "path": relative_path(path),
            "command": command,
            "lower": lower,
            "exit": 124,
            "seconds": 30,
            "diagnostics": ["timeout"],
            "output_tail": sanitize((exc.stdout or "")[-1200:]) if isinstance(exc.stdout, str) else "",
            "expected_exit": expected_exit,
            "required_diagnostics": required,
            "ok": False,
        }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_runtime_case(faber: str, name: str, path: Path, expected_output: str, classification: str) -> dict[str, object]:
    faber_path = REPO / faber
    command = [relative_path(faber_path), "run", relative_path(path)]
    started = time.monotonic()
    try:
        completed = subprocess.run(
            [str(REPO / command[0]), *command[1:]],
            cwd=REPO,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        return {
            "name": name,
            "path": relative_path(path),
            "command": command,
            "exit": 124,
            "seconds": 30,
            "expected_output": expected_output,
            "classification": classification,
            "ok": False,
        }
    return {
        "name": name,
        "path": relative_path(path),
        "command": command,
        "exit": completed.returncode,
        "seconds": round(time.monotonic() - started, 3),
        "output": completed.stdout,
        "stderr": sanitize(completed.stderr[-1200:]),
        "expected_output": expected_output,
        "classification": classification,
        "ok": completed.returncode == 0 and completed.stdout == expected_output,
    }


def rust_binary(root: Path, package_name: str | None = None) -> Path | None:
    candidates = []
    for path in root.rglob("*"):
        if not path.is_file() or "target/debug/deps" in str(path):
            continue
        if path.parent.name != "debug":
            continue
        if os.access(path, os.X_OK) and (package_name is None or path.name == package_name):
            candidates.append(path)
    return sorted(candidates)[0] if candidates else None


def rust_case(faber: str, name: str, path: Path, expected_exit: int, required: list[str], expected_output: str | None) -> dict[str, object]:
    out = HERE / "rust-runs" / name
    out.mkdir(parents=True, exist_ok=True)
    faber_path = REPO / faber
    command = [relative_path(faber_path), "build", "-t", "rust", "-o", relative_path(out), relative_path(path)]
    exec_command = [str(REPO / command[0]), *command[1:]]
    started = time.monotonic()
    try:
        built = subprocess.run(exec_command, cwd=REPO, capture_output=True, text=True, timeout=60)
        output = built.stdout + built.stderr
    except subprocess.TimeoutExpired as exc:
        return {
            "name": name,
            "command": command,
            "exit": 124,
            "seconds": 60,
            "stage": "build",
            "diagnostics": ["timeout"],
            "output_tail": (exc.stdout or "")[-1200:] if isinstance(exc.stdout, str) else "",
            "expected_exit": expected_exit,
            "required_diagnostics": required,
            "ok": False,
        }
    result: dict[str, object] = {
        "name": name,
        "command": command,
        "build_exit": built.returncode,
        "build_seconds": round(time.monotonic() - started, 3),
        "stage": "build",
        "diagnostics": first_diagnostics(sanitize(output)),
        "output_tail": sanitize(output[-1200:]),
        "expected_exit": expected_exit,
        "required_diagnostics": required,
        "ok": built.returncode == expected_exit and all(identity in output for identity in required),
    }
    if built.returncode != 0 or expected_exit != 0:
        return result
    binary = rust_binary(path if path.is_dir() else out)
    if binary is None:
        result.update({"ok": False, "stage": "build", "diagnostics": ["binary-not-found"]})
        return result
    ran = subprocess.run([str(binary)], cwd=REPO, capture_output=True, text=True, timeout=30)
    actual = ran.stdout
    result.update({
        "stage": "run",
        "binary": relative_path(binary),
        "run_exit": ran.returncode,
        "run_output": actual,
        "run_stderr": sanitize(ran.stderr[-1200:]),
        "expected_output": expected_output,
        "ok": ran.returncode == 0 and (expected_output is None or actual == expected_output),
    })
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--faber", required=True)
    parser.add_argument("--report", default=str(HERE / "report.json"))
    parser.add_argument("--rust", action="store_true", help="also build/run generated Rust cursor probes")
    parser.add_argument("--run", action="store_true", help="also run runner failable-cursor output probes")
    args = parser.parse_args()
    faber_path = Path(args.faber).resolve()
    faber = relative_path(faber_path)
    cases = CASES
    source_commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
    report = {
        "source": "DB0 language probes",
        "source_commit": source_commit,
        "faber": faber,
        "faber_sha256": sha256(faber_path),
        "cases": [run_case(faber, name, path, lower, expected, required) for name, path, lower, expected, required in cases],
    }
    if args.rust:
        report["rust"] = [
            rust_case(faber, "cursor_direct", HERE / "cursor_direct.fab", 0, [], "3\n"),
            rust_case(faber, "cursor_method", HERE / "cursor_method.fab", 0, [], "6\n"),
            rust_case(faber, "cursor_local", HERE / "cursor_local.fab", 0, [], "10\n"),
            rust_case(faber, "cursor_sentinel", HERE / "cursor_sentinel.fab", 0, [], "producer-0\nconsumer-0\n"),
            rust_case(faber, "cursor_imported", HERE / "cursor_imported", 0, [], "10\n"),
            rust_case(faber, "cursor_failable", HERE / "cursor_failable.fab", 65, ["CODEGEN001:rust_failable_generator_unsupported"], None),
            rust_case(faber, "cursor_failable_method", HERE / "cursor_failable_method.fab", 65, ["CODEGEN001:rust_failable_generator_unsupported"], None),
            rust_case(faber, "cursor_failable_imported", HERE / "cursor_failable_imported", 65, ["CODEGEN001:rust_failable_generator_unsupported"], None),
            rust_case(faber, "cursor_failable_local", HERE / "cursor_failable_local.fab", 65, ["CODEGEN001:rust_failable_generator_unsupported"], None),
            rust_case(faber, "lane_host_tensor", HERE / "lane_host_tensor.fab", 0, [], "[2.0, 4.0, 6.0, 8.0]\n"),
        ]
    if args.run:
        report["runner"] = [run_runtime_case(faber, name, path, expected, classification) for name, path, expected, classification in RUN_CASES]
    report["ok"] = (
        all(case["ok"] for case in report["cases"])
        and all(case["ok"] for case in report.get("rust", []))
        and all(case["ok"] for case in report.get("runner", []))
    )
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for case in report["cases"]:
        print(case["name"], "ok", case["ok"], "exit", case["exit"], "seconds", case["seconds"], case["diagnostics"])
    for case in report.get("rust", []):
        print("rust/" + case["name"], "ok", case["ok"], "stage", case["stage"], case.get("diagnostics", []))
    for case in report.get("runner", []):
        print("runner/" + case["name"], "ok", case["ok"], "classification", case["classification"])
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
