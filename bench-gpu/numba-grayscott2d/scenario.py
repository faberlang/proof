#!/usr/bin/env python3
"""Scenario-local verification, shared-runner measurement and report entry point.

From the repository root:
  python3 bench-gpu/numba-grayscott2d/scenario.py verify
  python3 bench-gpu/numba-grayscott2d/scenario.py measure --size smoke
  python3 bench-gpu/numba-grayscott2d/scenario.py report

Verification runs the pinned Numba baseline against the independent oracle and
proves that a deliberately corrupted output is rejected. Measurement delegates
release builds and interleaved samples to this checkout's `faber perf` runner.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import checker

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TARGET = ROOT / "target" / "numba-grayscott2d"
VENV_PYTHON = TARGET / "venv" / "bin" / "python"
CACHE = TARGET / "numba-cache"
SIZES = ("smoke", "medium", "large")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git(*args: str) -> str:
    result = subprocess.run(["git", *args], cwd=ROOT, text=True, capture_output=True, check=True)
    return result.stdout.strip()


def setup_baseline() -> float:
    started = time.perf_counter()
    subprocess.run(["bash", str(HERE / "baseline" / "setup.sh")], cwd=ROOT, check=True)
    return time.perf_counter() - started


def run_verify() -> Path:
    setup_elapsed = setup_baseline()
    tests = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", str(HERE), "-p", "test_*.py"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    python_env = os.environ.copy()
    python_env.update({
        "NUMBA_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMBA_CACHE_DIR": str(CACHE),
    })
    rows = []
    for size in SIZES:
        input_path = HERE / "inputs" / f"{size}.txt"
        config = checker.read_input(input_path)
        started = time.perf_counter()
        proc = subprocess.run(
            [str(VENV_PYTHON), str(HERE / "baseline" / "worker.py"), str(input_path)],
            cwd=ROOT,
            env=python_env,
            text=True,
            capture_output=True,
            check=True,
        )
        elapsed = time.perf_counter() - started
        output_path = TARGET / f"verify-{size}.csv"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(proc.stdout, encoding="utf-8")
        errors = checker.check_files(output_path, None, input_path)
        wrong_path = TARGET / f"wrong-{size}.csv"
        reject_deliberately_wrong(output_path, wrong_path)
        try:
            checker.check_files(wrong_path, None, input_path)
        except ValueError as error:
            rejection = str(error)
        else:
            raise AssertionError(f"checker accepted deliberately corrupted {size} result")
        rows.append({
            "size": size,
            "input": str(input_path.relative_to(ROOT)),
            "input_sha256": sha256(input_path),
            "cells": int(config["rows"]) * int(config["cols"]),
            "steps": config["steps"],
            "baseline_oracle_max_abs_error": errors["actual_max_abs_error"],
            "baseline_process_elapsed_seconds_not_a_measurement": elapsed,
            "baseline_output_sha256": sha256(output_path),
            "deliberately_wrong_output_rejected": True,
            "wrong_output_rejection": rejection,
        })
        output_path.unlink()
        wrong_path.unlink()

    environment_path = TARGET / "environment.json"
    environment = json.loads(environment_path.read_text(encoding="utf-8"))
    receipt = {
        "schema_version": 1,
        "scenario": "numba-grayscott2d",
        "status": "baseline-and-oracle-verified; measurements in perf receipts",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "repository_commit": git("rev-parse", "HEAD"),
        "host": platform.node(),
        "platform": platform.platform(),
        "python_environment": environment,
        "pinned_environment_lock_sha256": sha256(HERE / "baseline" / "requirements.lock"),
        "baseline_source_sha256": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in sorted((HERE / "baseline").glob("*.py"))
        },
        "checker_source_sha256": sha256(HERE / "checker.py"),
        "setup_elapsed_seconds_not_a_performance_sample": setup_elapsed,
        "faber_source_sha256": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in sorted((HERE / "faber").rglob("*.fab"))
        },
        "manifest_sha256": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in (HERE / "case.toml", HERE / "faber" / "faber.toml")
        },
        "commands": [
            "bash bench-gpu/numba-grayscott2d/baseline/setup.sh",
            "python3 -m unittest discover -s bench-gpu/numba-grayscott2d -p 'test_*.py'",
            "bench-gpu/numba-grayscott2d/scenario.py verify",
        ],
        "unit_tests": {"returncode": tests.returncode, "stdout": tests.stdout, "stderr": tests.stderr},
        "sizes": rows,
        "faber_build_or_run": "separate from baseline verification; see receipts/perf-*.jsonl",
        "measurement": "recorded by scenario.py measure through faber perf",
        "limitations": [
            "This receipt covers baseline and oracle verification only.",
            "Faber-versus-Numba samples and build identity are in the perf receipts and REPORT.md.",
        ],
    }
    receipt_path = HERE / "receipts" / "verification.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"verified baseline/oracle at all sizes; receipt: {receipt_path.relative_to(ROOT)}")
    return receipt_path


def reject_deliberately_wrong(source: Path, destination: Path) -> None:
    with source.open(newline="", encoding="utf-8") as src, destination.open(
        "w", newline="", encoding="utf-8"
    ) as dst:
        reader = csv.reader(src)
        writer = csv.writer(dst, lineterminator="\n")
        header = next(reader)
        writer.writerow(header)
        first = next(reader)
        first[3] = repr(float(first[3]) + 0.5)
        writer.writerow(first)
        writer.writerows(reader)


def run_measure(size: str, repetitions: int) -> Path:
    if size not in SIZES:
        raise ValueError(f"unknown size {size!r}")
    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    setup_elapsed = setup_baseline()
    binary = Path(os.environ.get("FABER_BIN", ROOT / "target" / "debug" / "faber"))
    if not binary.is_absolute():
        binary = ROOT / binary
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_path = HERE / "receipts" / f"perf-{size}-{run_id}.jsonl"
    metadata_path = HERE / "receipts" / f"perf-{size}-{run_id}.meta.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(binary), "perf", str(HERE.relative_to(ROOT)), "--size", size,
        "--reps", str(repetitions), "--json", str(output_path.relative_to(ROOT)),
    ]
    metadata = {
        "schema_version": 1,
        "scenario": "numba-grayscott2d",
        "size": size,
        "command": shlex.join(command),
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "repository_commit": git("rev-parse", "HEAD"),
        "compiler_binary": str(binary),
        "compiler_binary_sha256": sha256(binary) if binary.is_file() else None,
        "manifest_sha256": sha256(HERE / "case.toml"),
        "input_sha256": sha256(HERE / "inputs" / f"{size}.txt"),
        "baseline_environment": json.loads((TARGET / "environment.json").read_text(encoding="utf-8")),
        "setup_elapsed_seconds_not_a_performance_sample": setup_elapsed,
    }
    try:
        result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=True)
        metadata["returncode"] = result.returncode
        metadata["stdout"] = result.stdout
        metadata["stderr"] = result.stderr
    except (subprocess.CalledProcessError, OSError) as error:
        metadata["returncode"] = getattr(error, "returncode", None)
        metadata["error"] = str(error)
        metadata["stdout"] = getattr(error, "stdout", None)
        metadata["stderr"] = getattr(error, "stderr", None)
        metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        raise
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(result.stdout, end="")
    print(f"JSONL receipt: {output_path.relative_to(ROOT)}")
    return output_path


def _fmt_samples(values: list[float]) -> str:
    return ", ".join(f"{value * 1000:.6f}" for value in values)


def generate_report() -> Path:
    verification_path = HERE / "receipts" / "verification.json"
    verification = json.loads(verification_path.read_text(encoding="utf-8")) if verification_path.exists() else None
    measured = bool(sorted((HERE / "receipts").glob("perf-*.jsonl")))
    lines = [
        "# Numba Gray–Scott 2D latency scenario report",
        "",
        "## Status",
        "",
        "The deterministic fixtures, pinned serial Numba baseline, independent binary64 oracle, "
        "checker, wrong-result rejection test, real Faber package, and shared-runner manifest are present.",
        (
            "Faber compilation/execution and interleaved Faber-versus-Numba timing receipts are "
            "recorded below."
            if measured
            else
            "Faber compilation/execution and timing receipts are pending; run scenario.py measure."
        ),
        "",
        "## Verification receipt",
        "",
    ]
    if verification:
        lines.extend([
            f"- Commit: `{verification['repository_commit']}`",
            f"- Host: `{verification['host']}` (`{verification['platform']}`)",
            f"- Pinned dependency lock SHA-256: `{verification['pinned_environment_lock_sha256']}`",
            f"- Setup/cache priming: `{verification['setup_elapsed_seconds_not_a_performance_sample']:.3f} s` (excluded from workload timing).",
            f"- Environment: CPython {verification['python_environment']['python']}, "
            f"NumPy {verification['python_environment']['numpy']}, "
            f"Numba {verification['python_environment']['numba']}, "
            f"llvmlite {verification['python_environment']['llvmlite']}, "
            f"LLVM {verification['python_environment']['llvm']}.",
            "- Native configuration: see the full NumPy backend and Numba thread settings in "
            "`receipts/verification.json`.",
            "",
            "| Fixture | Grid × steps | Max baseline/oracle absolute error | Wrong result rejected |",
            "| --- | ---: | ---: | :---: |",
        ])
        for row in verification["sizes"]:
            config = checker.read_input(HERE / row["input"].split("bench-gpu/numba-grayscott2d/", 1)[-1])
            lines.append(
                f"| {row['size']} | {config['rows']}×{config['cols']} × {row['steps']} | "
                f"{row['baseline_oracle_max_abs_error']:.3e} | {row['deliberately_wrong_output_rejected']} |"
            )
    else:
        lines.append("No verification receipt has been generated yet; run `scenario.py verify`.")
    lines.extend([
        "",
        "## Performance samples",
        "",
        "Times are complete fresh-process wall times in milliseconds (including process startup, "
        "input initialization, solve, validation/output materialization and output capture). Numba's "
        "JIT signature is compiled once by setup and loaded from the pinned cache in timed processes; "
        "the package release build is outside timing. The scenario runner checks baseline and Faber "
        "outputs against the independent oracle and each other.",
        "",
        "| Size | Numba samples (ms) | Faber samples (ms) | Faber/Numba median | Check | Commit / host |",
        "| --- | --- | --- | ---: | :---: | --- |",
    ])
    found = False
    for size in SIZES:
        paths = sorted((HERE / "receipts").glob(f"perf-{size}-*.jsonl"))
        for path in paths:
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                found = True
                row = json.loads(line)
                baseline = row["baseline_samples_seconds"]
                variant = row["samples_seconds"]
                lines.append(
                    f"| {size} | {_fmt_samples(baseline)} | {_fmt_samples(variant)} | "
                    f"{row['ratio_to_baseline']:.3f}× | {row['check']} | "
                    f"`{row['commit']}` / `{row['host']}` |"
                )
                lines.append("")
                meta_path = path.with_suffix(".meta.json")
                if meta_path.is_file():
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    lines.append(
                        f"Build command: `{meta['command']}`; compiler SHA-256: "
                        f"`{meta.get('compiler_binary_sha256')}`; setup seconds (not a sample): "
                        f"`{meta.get('setup_elapsed_seconds_not_a_performance_sample')}`."
                    )
                    lines.append("")
                lines.append(f"Raw baseline samples: `{baseline}` seconds; Faber samples: `{variant}` seconds.")

    if not found:
        lines.append("| all | — | — | — | pending | no timing run recorded |")
    for size in SIZES:
        for meta_path in sorted((HERE / "receipts").glob(f"perf-{size}-*.meta.json")):
            jsonl_path = Path(str(meta_path).removesuffix(".meta.json") + ".jsonl")
            if not jsonl_path.is_file():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                lines.append("")
                lines.append(f"**{size} measurement failure:** `{meta.get('error', meta.get('stderr'))}`")

    lines.extend([
        "",
        "## Limitations and reproduction",
        "",
        "The Faber program is reused from the frozen chemical-diffusion lane and retains its f32 "
        "kernel path; the Numba baseline is serial binary64. The independent checker applies the "
        "published per-cell tolerance `2e-5 + 2e-5 × abs(reference)`, rejects nonfinite/negative "
        "values, malformed coordinates, missing cells and deliberate corruption. A cache-primed "
        "process measurement does not represent first-ever Numba compilation latency; that setup/JIT "
        "cost is reported separately by the setup stage, not folded into warm samples. No quiet-window "
        "performance conclusion is claimed without saved JSONL samples.",
        "",
        "Reproduce from the repository root with `python3 bench-gpu/numba-grayscott2d/scenario.py verify`, "
        "then `FABER_BIN=target/debug/faber python3 bench-gpu/numba-grayscott2d/scenario.py measure "
        "--size smoke` (repeat for `medium` and `large`) and "
        "`python3 bench-gpu/numba-grayscott2d/scenario.py report`. The `faber perf` runner builds "
        "the Faber package in scratch and saves raw samples and identity in `receipts/`.",
        "",
    ])
    destination = HERE / "REPORT.md"
    destination.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {destination.relative_to(ROOT)}")
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="set up Numba and verify baseline, oracle and rejection")
    measure = commands.add_parser("measure", help="run one size with faber perf")
    measure.add_argument("--size", required=True, choices=SIZES)
    measure.add_argument("--reps", type=int, default=9)
    commands.add_parser("report", help="regenerate REPORT.md from durable receipts")
    args = parser.parse_args()
    if args.command == "verify":
        run_verify()
    elif args.command == "measure":
        run_measure(args.size, args.reps)
    else:
        generate_report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
