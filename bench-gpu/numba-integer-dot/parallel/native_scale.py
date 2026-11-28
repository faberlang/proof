#!/usr/bin/env python3
"""Collect correctness-checked, native-Faber-only async-generator scaling runs."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import tomllib

sys.dont_write_bytecode = True
SCENARIO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCENARIO))
from common import OUT, ROOT, THREAD_ENV, fixture, host_state, sha
from check import expected
from benchmark import assess_run, execute, parse_output
from parallel.inputs import prepare as prepare_inputs

CHILD_TIMEOUT = 30
TOTAL_BUDGET = 120


def producer_plan(package, workers):
    source = (package / "src/main.fab").read_text(encoding="utf-8")

    def body(name):
        match = re.search(rf"(?ms)^fn {name}\b.*?^\}}", source)
        if match is None:
            raise ValueError(f"source has no complete {name} function")
        return match.group()

    parallel = body(f"parallel_{workers}")
    calls = list(re.finditer(r"(?m)^\s*let _ t(\d+)\s+.*\bslab_dot\s*\(", parallel))
    names = [match.group(1) for match in calls]
    consumer = re.search(r"(?m)^\s*for from t\d+ let partial\b", parallel)
    if names != [str(index) for index in range(workers)] or consumer is None:
        raise ValueError(f"parallel_{workers} does not declare the requested producer set")
    if any(match.end() > consumer.start() for match in calls):
        raise ValueError("source consumes a slab before starting every producer")
    yields = len(re.findall(r"(?m)^\s*yield\b", body("slab_dot")))
    if yields != 1:
        raise ValueError("slab_dot must yield one complete slab")

    return {
        "parallel_function": f"parallel_{workers}",
        "source_verified_producers": len(calls),
        "producer_bindings": [f"t{i}" for i in range(workers)],
        "all_producers_start_before_consumption": True,
        "slab_yields_per_producer": yields,
        "runtime": "generated Rust uses std::thread::spawn per producer",
        "actual_native_thread_ids": "UNOBSERVED",
        "actual_worker_qos": "UNOBSERVED",
        "qos_match_with_utility_numba": "NOT_CLAIMED",
        "async_controller": "one extra controller may busy-yield while awaiting producers",
    }


def used_sources(package):
    paths = [
        Path(__file__).resolve(), SCENARIO / "case.toml",
        SCENARIO / "common.py", SCENARIO / "check.py",
        SCENARIO / "benchmark.py", SCENARIO / "parallel/inputs.py",
        package / "faber.toml",
    ]
    paths += [p for p in (package / "src").rglob("*") if p.is_file()]
    return sorted({p.resolve() for p in paths})


def git_text(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True, timeout=5).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=("medium", "large"), required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2, 4, 8), required=True)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--processes", type=int, default=3)
    parser.add_argument("--windows", type=int, default=7)
    args = parser.parse_args()
    if not 2 <= args.processes <= 4 or not 1 <= args.windows <= 20:
        parser.error("use 2..4 processes and 1..20 windows")

    executable = args.executable if args.executable.is_absolute() else ROOT / args.executable
    executable = executable.resolve()
    try:
        executable.relative_to((ROOT / "target").resolve())
    except ValueError:
        parser.error("executable must be under this checkout's target/")
    if not executable.is_file() or not os.access(executable, os.X_OK):
        parser.error(f"executable is missing or not executable: {executable}")
    compiler = ROOT / "target/release/faber"
    package = SCENARIO / "parallel/native" / ("faber" if args.size == "medium" else "large")
    if not compiler.is_file() or not (package / "faber.toml").is_file():
        parser.error("release compiler or size-specific native package is missing")

    manifest = tomllib.loads((SCENARIO / "case.toml").read_text())
    batch, length = (int(x) for x in manifest["perf"]["sizes"][args.size]["parameters"].split())
    size = {"name": args.size, "batch": batch, "length": length}
    started = time.monotonic()
    destination = OUT / "parallel/native-runs" / f"{time.time_ns()}-{args.size}-w{args.workers}"
    destination.mkdir(parents=True, exist_ok=False)
    receipt = {
        "schema_version": 1, "route": "native-faber-async-generator",
        "size": size, "workers_requested": args.workers,
        "processes_requested": args.processes, "windows_per_process": args.windows,
        "child_timeout_seconds": CHILD_TIMEOUT, "total_budget_seconds": TOTAL_BUDGET,
        "source_package": str(package.relative_to(ROOT)),
        "compiler_path": str(compiler.relative_to(ROOT)), "compiler_sha256": sha(compiler),
        "executable_path": str(executable.relative_to(ROOT)), "executable_sha256": sha(executable),
        "native_worker_qos": "UNOBSERVED", "qos_match_with_utility_numba": "NOT_CLAIMED",
        "runs": [],
    }
    receipt_path = destination / "receipt.json"
    failure = None
    try:
        status = git_text("status", "--short", "--untracked-files=all", "--", str(SCENARIO.relative_to(ROOT)))
        receipt["source_commit"] = git_text("rev-parse", "HEAD")
        receipt["scenario_git_status"] = status
        receipt["dirty"] = bool(status)
        receipt["source_sha256"] = {
            str(p.relative_to(ROOT)): sha(p) for p in used_sources(package)
        }
        receipt["producer_plan"] = producer_plan(package, args.workers)

        data = destination / "input.txt"
        fixture(data, size["batch"], size["length"])
        oracle = expected(data)
        inputs = prepare_inputs(data, destination / "inputs")
        receipt["input_sha256"] = sha(data)
        receipt["binary_sha256"] = {p.name: sha(p) for p in inputs.iterdir() if p.is_file()}
        receipt["oracle"] = oracle
        receipt["vectors_per_process"] = args.windows + 1
        receipt["warm_boundary"] = (
            "parallel_N includes copies, N producer spawns, completion waits, one slab yield "
            "per producer, async-controller work, and concatenation; file I/O, decode, slicing, "
            "compilation, warmup, and printing precede/exclude SAMPLE intervals"
        )
        deadline = started + TOTAL_BUDGET
        for index in range(args.processes):
            directory = destination / f"{index}-native-faber"
            directory.mkdir()
            temporary = directory / "tmp"
            temporary.mkdir()
            command = [executable, inputs, str(args.windows), str(args.workers)]
            row = {
                "route": "native-faber", "process_index": index,
                "command": list(map(str, command)), "host_before": host_state(),
            }
            receipt["runs"].append(row)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("native run exhausted its 120-second total budget")
            observed, output = execute(
                command, directory, size["batch"], min(CHILD_TIMEOUT, remaining),
                env=dict(THREAD_ENV, TMPDIR=str(temporary)),
            )
            row.update(observed)
            row["host_after"] = host_state()
            row["first_output_note"] = "buffered stdout; not a cold-start measure"
            if row["exit_status"] != 0 or row["timeout"]:
                raise RuntimeError(f"native process {index} failed or timed out")
            row["warm_nanoseconds"] = parse_output(output, oracle, args.windows)
            row["vectors_validated"] = args.windows + 1
            row["validity"] = assess_run(row["host_before"], row["host_after"], row["warm_nanoseconds"])
            if not row["peak_rss_bytes"] or not row["validity"]["valid"]:
                raise ValueError(f"native process {index} lacks valid host or RSS evidence")
            receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")

        receipt["status"] = "complete"
        receipt["classification"] = "exploratory"
        receipt["sample_count"] = sum(len(r["warm_nanoseconds"]) for r in receipt["runs"])
    except Exception as error:
        failure = f"{type(error).__name__}: {error}"
        receipt.update(status="failed", classification="invalid", failure=failure)
        if receipt["runs"] and "host_after" not in receipt["runs"][-1]:
            receipt["runs"][-1]["host_after"] = host_state()
    receipt["elapsed_seconds"] = round(time.monotonic() - started, 6)
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(receipt_path)
    if failure:
        print(failure, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
