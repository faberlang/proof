"""Secondary CPU-device matmul probe; its timings never join native ratios."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import numbers
import os
from pathlib import Path
import statistics
import sys
import tomllib

import numpy as np

import measurement
from git_identity import integration_identity
from measure_support import check_output, exact_output, host_snapshot, make_inputs


ROOT = Path(__file__).resolve().parents[3]
SCENARIO = Path(__file__).resolve().parent
OUT = ROOT / "target/performance/numpy-matmul"
PACKAGE = SCENARIO / "faber/parallel"
FABER = ROOT / "target/release/faber"
BOUNDARY = "faber-cpu-device-allocated-matmul-readback-plus-scalar-consumption-v1"
REFERENCE_BOUNDARY = "faber-reference-mir-allocated-matmul-readback-plus-scalar-consumption-v1"
BASELINE_BOUNDARY = "allocated-matmul-plus-scalar-consumption-v1"
STATS_MARKER = "--- faber-run-stats ---"
DEVICE_STATS_MARKER = "device: dispatched (measured)"
PARALLEL_SHAPE = {"m": 64, "k": 16, "n": 64}
TINY_SHAPE = {"m": 2, "k": 3, "n": 4}
TIMEOUT_SECONDS = 120
UNAVAILABLE_DEVICE_CODES = ("E_DEVICE_UNAVAILABLE", "E_DEVICE_NONE_ADMITTED")


class ProbeNotRun(RuntimeError):
    """Raised when an explicit device route cannot admit execution."""


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def target_path(path):
    path = Path(path).resolve()
    try:
        path.relative_to(OUT.resolve())
    except ValueError as error:
        raise ValueError(f"output path must stay under {OUT}: {path}") from error
    return path


def receipt_paths(requested):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = target_path(requested or OUT / "parallel-runs" / f"parallel-{stamp}.json")
    if path.suffix.lower() != ".json":
        raise ValueError("receipt path must end with .json")
    report = path.with_suffix(".md")
    raw = path.with_name(path.stem + "-raw")
    for candidate in (path, report, raw):
        if candidate.exists():
            raise FileExistsError(f"receipts and run logs are immutable; choose a new path: {candidate}")
    path.parent.mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True)
    return path, report, raw


def faber_command(binary, device, dimensions, repeats, windows, *, threads=None,
                  partitions=None, stats=False):
    if device not in {"reference", "cpu"}:
        raise ValueError("the secondary probe supports only reference and CPU devices")
    if device == "cpu" and (threads is None or partitions is None):
        raise ValueError("CPU runs require explicit --threads and --partitions")
    if device == "reference" and (threads is not None or partitions is not None):
        raise ValueError("worker and partition counts apply only to the CPU device")
    command = [str(binary), "run", "--device", device]
    if device == "cpu":
        command += ["--threads", str(threads), "--partitions", str(partitions)]
    if stats:
        command.append("--stats")
    command += [str(PACKAGE), "--"]
    command += [str(dimensions[key]) for key in ("m", "k", "n")]
    command += [str(repeats), str(windows)]
    return command


def _positive_ns(value, name):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def parse_output(text, dimensions, repeats, windows, expected_token, *, stats_expected=False,
                 boundary=BOUNDARY):
    """Parse the full result protocol and, on diagnostic runs, its framed stats."""
    stats = None
    body = text
    if stats_expected:
        if text.count(STATS_MARKER) != 1:
            raise ValueError("diagnostic output must contain exactly one run-stats marker")
        body, framed = text.split(STATS_MARKER, 1)
        if DEVICE_STATS_MARKER not in body.splitlines():
            raise ValueError("CPU diagnostic did not report device dispatch")
        stats_lines = [line for line in framed.splitlines() if line.strip()]
        if len(stats_lines) != 1:
            raise ValueError("run-stats frame must contain exactly one JSON line")
        stats = json.loads(stats_lines[0])
    elif STATS_MARKER in text or DEVICE_STATS_MARKER in text:
        raise ValueError("measurement output unexpectedly contains diagnostic stats")

    lines = [line.strip() for line in body.splitlines() if line.strip()]
    lines = [line for line in lines if line != DEVICE_STATS_MARKER]
    if len(lines) != windows + 4 or lines[0] != "matmul-parallel-v1":
        raise ValueError("wrong or incomplete parallel result protocol")
    first_ns = _positive_ns(int(lines[1]), "first_matmul_ns")
    elapsed = [_positive_ns(int(value), f"elapsed_ns[{index}]")
               for index, value in enumerate(lines[2:2 + windows])]
    token = json.loads(lines[2 + windows])
    if (isinstance(token, bool) or not isinstance(token, numbers.Real)
            or not math.isfinite(token) or token != expected_token):
        raise ValueError("timed solves were not all consumed with the expected scalar token")
    values = json.loads(lines[3 + windows])
    if not isinstance(values, list) or len(values) != dimensions["m"] * dimensions["n"]:
        raise ValueError("result must contain every output element in row-major order")
    result = np.asarray(values, dtype=np.float32)
    if result.ndim != 1:
        raise ValueError("result values must be a flat list")
    result = result.reshape(dimensions["m"], dimensions["n"])
    return result, {
        "first_matmul_ns": first_ns,
        "elapsed_ns": elapsed,
        "repeats": repeats,
        "windows": windows,
        "completed_repeats": repeats,
        "boundary": boundary,
    }, stats


def validate_cpu_distribution(artifact, threads, partitions, *, require_split,
                              expected_launches, require_many_workgroups=False):
    if not isinstance(artifact, dict):
        raise ValueError("diagnostic run-stats artifact must be a JSON object")
    if artifact.get("kind") != "faber-run-stats" or artifact.get("format_version") != 1:
        raise ValueError("diagnostic run-stats artifact has an unsupported identity")
    if artifact.get("run", {}).get("exit") != 0:
        raise ValueError("diagnostic stats do not certify a successful run")
    try:
        coverage = artifact["device"]["runtime"]["cpu_partitions"]
    except (KeyError, TypeError) as error:
        raise ValueError("diagnostic stats lack CPU partition coverage") from error
    if not isinstance(coverage, dict):
        raise ValueError("diagnostic CPU partition coverage must be an object")
    if coverage.get("workers") != threads or coverage.get("partitions") != partitions:
        raise ValueError("observed CPU worker or partition count differs from the request")
    if coverage.get("memory_model") != "shared-store" or coverage.get("unlogged_launches") != 0:
        raise ValueError("CPU launch coverage is incomplete or has an unexpected memory model")
    launches = coverage.get("launches")
    if (not isinstance(launches, list) or not launches
            or coverage.get("logged_launches") != len(launches)):
        raise ValueError("diagnostic stats contain no per-launch workgroup coverage")
    if len(launches) != expected_launches or coverage.get("logged_launches") != expected_launches:
        raise ValueError("CPU stats launch count differs from one first call plus the timed solves")
    entries = coverage.get("entries")
    if not isinstance(entries, list):
        raise ValueError("diagnostic stats contain no per-entry coverage")
    active_entries = [item for item in entries if isinstance(item, dict)
                      and isinstance(item.get("entry"), str)
                      and item.get("launches", 0) > 0]
    launch_entries = {launch.get("entry") for launch in launches if isinstance(launch, dict)}
    if len(launch_entries) != 1 or not active_entries:
        raise ValueError("diagnostic stats must describe one active kernel entry")
    runtime_entry = next(iter(launch_entries))
    entry_totals = [item for item in active_entries if item["entry"] == runtime_entry]
    if len(entry_totals) != 1:
        raise ValueError("per-launch and per-entry kernel identities disagree")
    summaries = []
    for launch in launches:
        if not isinstance(launch, dict):
            raise ValueError("CPU launch coverage row must be an object")
        workgroups = launch.get("workgroups")
        rows = launch.get("partitions")
        minimum = 2 if require_split or require_many_workgroups else 1
        if (type(workgroups) is not int or workgroups < minimum or not isinstance(rows, list)
                or not isinstance(launch.get("entry"), str)
                or launch["entry"] != runtime_entry
                or not launch.get("complete") or launch.get("faulted")):
            raise ValueError("CPU diagnostic launch did not complete its required workgroups")
        scheduled_cursor = 0
        completed = 0
        used_partitions = []
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("CPU partition range must be an object")
            if row.get("partition") != len(used_partitions):
                raise ValueError("CPU partition coverage is missing or out of order")
            scheduled = row.get("scheduled")
            done = row.get("completed")
            if (not isinstance(scheduled, list) or len(scheduled) != 2
                    or not isinstance(done, list) or len(done) != 2
                    or scheduled[0] != scheduled_cursor or scheduled[1] <= scheduled[0]
                    or done != scheduled):
                raise ValueError("scheduled workgroup ranges are not fully completed and contiguous")
            scheduled_cursor = scheduled[1]
            completed += scheduled[1] - scheduled[0]
            used_partitions.append(row["partition"])
        if scheduled_cursor != workgroups or completed != workgroups:
            raise ValueError("partition ranges do not cover the complete launch grid")
        if len(used_partitions) > partitions:
            raise ValueError("runtime reported more used partitions than requested")
        if require_split and len(used_partitions) < 2:
            raise ValueError("multiple requested CPU partitions did not receive workgroups")
        summaries.append({"entry": launch.get("entry"), "workgroups": workgroups,
                          "used_partitions": used_partitions, "complete": True})
    workgroups_total = sum(item["workgroups"] for item in summaries)
    per_launch_counts = {item["workgroups"] for item in summaries}
    if not (
        len(per_launch_counts) == 1
        and entry_totals[0].get("launches") == expected_launches
        and entry_totals[0].get("scheduled_workgroups") == workgroups_total
        and entry_totals[0].get("completed_workgroups") == workgroups_total
        and entry_totals[0].get("complete_launches") == entry_totals[0].get("launches")
        and entry_totals[0].get("faulted_launches") == 0
    ):
        raise ValueError("matmul aggregate coverage does not match the completed launch grid")
    return {
        "workers": coverage["workers"],
        "partitions": coverage["partitions"],
        "memory_model": coverage["memory_model"],
        "launch_log_bound": coverage.get("launch_log_bound"),
        "logged_launches": coverage.get("logged_launches"),
        "unlogged_launches": coverage.get("unlogged_launches"),
        "source_kernel": "matmul",
        "runtime_entry": runtime_entry,
        "launches": summaries,
    }


def validate_timing(record):
    if record.get("boundary") not in {BOUNDARY, REFERENCE_BOUNDARY}:
        raise ValueError("unsupported secondary timing boundary")
    # Reuse the primary helper's count, clock and power checks while preserving this
    # device-specific boundary in the actual receipt.
    common = dict(record)
    common["boundary"] = BASELINE_BOUNDARY
    checked = measurement.validate_measurement(common)
    checked["boundary"] = record["boundary"]
    checked["execution_path"] = record["execution_path"]
    checked["exploratory"] = True
    checked["exploratory_reasons"].append("no reserved quiet host window")
    return checked


def _process_output(process):
    path = target_path(ROOT / process["stdout"])
    return path.read_text(encoding="utf-8")


def unavailable_device_reason(run_dir, device):
    if device != "cpu":
        return None
    stderr_path = target_path(run_dir / "stderr.txt")
    if not stderr_path.is_file():
        return None
    stderr = stderr_path.read_text(encoding="utf-8")
    return next((code for code in UNAVAILABLE_DEVICE_CODES if code in stderr), None)


def execute_case(receipt, receipt_path, raw_root, label, *, device, dimensions,
                 repeats, windows, a, b, expected, threads=None, partitions=None,
                 stats=False, require_split=False, require_many_workgroups=False):
    run_dir = target_path(raw_root / label)
    if run_dir.exists():
        raise FileExistsError(f"run directory already exists: {run_dir}")
    before = host_snapshot()
    record = {
        "label": label,
        "status": "running",
        "device": device,
        "execution_path": receipt["execution_path"],
        "requested_threads": threads,
        "requested_partitions": partitions,
        "dimensions": dimensions,
        "repeats": repeats,
        "windows": windows,
        "stats_diagnostic": stats,
        "power_before": before["power"],
        "host_before": before,
    }
    receipt["runs"].append(record)
    write_json(receipt_path, receipt)
    try:
        if not FABER.is_file() or not os.access(FABER, os.X_OK):
            raise FileNotFoundError(f"required release executable is absent: {FABER}; build it first")
        command = faber_command(
            FABER, device, dimensions, repeats, windows,
            threads=threads, partitions=partitions, stats=stats,
        )
        record["command"] = command
        process = measurement.run_process(command, run_dir, os.environ.copy(), timeout=TIMEOUT_SECONDS)
        record.update(process)
        output, timing, artifact = parse_output(
            _process_output(process), dimensions, repeats, windows,
            float(expected[0, 0]) * (1 + repeats * windows), stats_expected=stats,
            boundary=receipt["boundary"],
        )
        record["correctness"] = check_output(a, b, output, expected=expected)
        record.update(timing)
        if stats:
            record["cpu_distribution"] = validate_cpu_distribution(
                artifact, threads, partitions, require_split=require_split,
                expected_launches=1 + repeats * windows,
                require_many_workgroups=require_many_workgroups,
            )
        record["status"] = "pass"
    except Exception as error:
        process_path = run_dir / "process.json"
        if process_path.is_file():
            record.update(json.loads(process_path.read_text(encoding="utf-8")))
        unavailable = unavailable_device_reason(run_dir, device)
        record["status"] = "not_run" if unavailable else "fail"
        record["error"] = str(error)
        if unavailable:
            record["topology_status"] = "unavailable"
            record["topology_diagnostic"] = unavailable
            raise ProbeNotRun(f"CPU device topology unavailable: {unavailable}") from error
        raise
    finally:
        after = host_snapshot()
        record["power_after"] = after["power"]
        record["host_after"] = after
        process_path = run_dir / "process.json"
        if process_path.is_file():
            record.update(json.loads(process_path.read_text(encoding="utf-8")))
        if record.get("elapsed_ns"):
            try:
                record["measurement_validation"] = validate_timing(record)
            except (KeyError, ValueError) as error:
                record["validation_error"] = str(error)
                record["status"] = "fail"
                record.setdefault("error", str(error))
        write_json(receipt_path, receipt)
    if record["status"] != "pass":
        raise RuntimeError(record.get("error", "run failed validation"))
    return record


def source_hashes():
    return {
        str(path.relative_to(ROOT)): sha(path)
        for path in (PACKAGE / "faber.toml", PACKAGE / "src/main.fab",
                     SCENARIO / "parallel_benchmark.py", SCENARIO / "measurement.py",
                     SCENARIO / "measure_support.py", SCENARIO / "git_identity.py")
    }


def render_report(receipt):
    lines = [
        ("# Faber CPU-device matmul probe" if receipt["implementation"] == "faber-cpu-device"
         else "# Faber reference matmul verification"), "",
        f"Status: {receipt['status']}. Secondary local diagnostic; no ratio to the native scenario.", "",
        f"Shape: {receipt['dimensions']['m']}×{receipt['dimensions']['k']}×{receipt['dimensions']['n']}.",
        f"Execution path: `{receipt['execution_path']}`.",
        f"Timing boundary: `{receipt['boundary']}`. Input generation is outside the timer; fresh output allocation,",
        "CPU-device kernel execution, scalar readback/consumption and loop overhead are inside. Full output",
        "printing and the separate `--stats` distribution diagnostic are outside measured samples.", "",
        "| Phase | Workers | Partitions | Samples | Median ms/solve |", "| --- | ---: | ---: | ---: | ---: |",
    ]
    for run in receipt.get("runs", []):
        if run.get("status") != "pass" or run.get("stats_diagnostic"):
            continue
        samples = [value / run["repeats"] / 1e6 for value in run["elapsed_ns"]]
        lines.append(
            f"| Faber route | {run['requested_threads']} | {run['requested_partitions']} | "
            f"{len(samples)} | {statistics.median(samples):.6f} |"
        )
    lines += ["", "A separate diagnostic run records the actual CPU worker count, partition count, and completed workgroup ranges.",
              "The native scaling matrix remains the existing `measurement.py` driver at worker budgets 1, 2, 4, 8 and 16.",
              "Faber route timings are not comparable to native Rust samples.",
              f"Input SHA-256 values: `{receipt.get('input_hashes', {})}`.",
              f"Source SHA-256 values: `{receipt.get('source_hashes', {})}`."]
    if receipt.get("error"):
        label = "Not run" if receipt["status"] == "not_run" else "Failure"
        lines += ["", f"{label}: {receipt['error']}."]
    lines.append("")
    return "\n".join(lines)


def run_probe(args, dimensions, repeats, windows, *, device, threads=None,
              partitions=None, diagnostic=True):
    path, report_path, raw_root = receipt_paths(args.receipt)
    a, b = make_inputs(dimensions["m"], dimensions["k"], dimensions["n"])
    expected = exact_output(a, b)
    hashes = [hashlib.sha256(value.tobytes()).hexdigest() for value in (a, b)]
    integration = integration_identity(ROOT)
    receipt = {
        "status": "running",
        "kind": "secondary-exploratory-parallel-probe",
        "scenario": "numpy-matmul",
        **integration,
        "implementation": "faber-cpu-device" if device == "cpu" else "faber-reference",
        "execution_path": ("Faber MIR @kernel on the CPU device runtime; not native Rust"
                           if device == "cpu" else
                           "Faber reference MIR runner, sequential kernel form; not native Rust"),
        "dimensions": dimensions,
        "fixture": "Park-Miller fixture v2 (seeds 104729 and 130363)",
        "input_hashes": hashes,
        "thread_budget_requested": threads,
        "partitions_requested": partitions,
        "boundary": BOUNDARY if device == "cpu" else REFERENCE_BOUNDARY,
        "native_boundary_for_context": BASELINE_BOUNDARY,
        "compiler_executable": str(FABER.relative_to(ROOT)),
        "compiler_sha256": sha(FABER) if FABER.is_file() else None,
        "source_hashes": source_hashes(),
        "oracle_elements": int(expected.size),
        "oracle": "independent int64 einsum fixture-v2 checker",
        "timeout_seconds": TIMEOUT_SECONDS,
        "topology": {
            "cpu_device": "requested; observed workers and partition coverage come from --stats",
            "cluster": {"status": "not_run", "reason": "remote hosts and cluster launches are excluded"},
            "gpu": {"status": "not_run", "reason": "GPU launches are excluded; CUDA-only slabs are not exercised"},
        },
        "limitations": [
            "CPU-device kernel execution is the Faber MIR device route, not a native Rust kernel build.",
            "The initial secondary shape is 64x16x64 and does not replace native medium or large contracts.",
            "No GPU or remote-cluster launch is attempted.",
            "Exploratory measurements have no reserved quiet host window.",
        ],
        "runs": [],
    }
    write_json(path, receipt)
    not_run = False
    try:
        if diagnostic:
            execute_case(
                receipt, path, raw_root, "stats-diagnostic", device=device,
                dimensions=dimensions, repeats=1, windows=1, a=a, b=b, expected=expected,
                threads=threads, partitions=partitions, stats=True,
                require_split=(dimensions == PARALLEL_SHAPE
                               and partitions is not None and partitions > 1),
                require_many_workgroups=dimensions == PARALLEL_SHAPE,
            )
        execute_case(
            receipt, path, raw_root, "measurement", device=device,
            dimensions=dimensions, repeats=repeats, windows=windows, a=a, b=b, expected=expected,
            threads=threads, partitions=partitions, stats=False,
        )
        receipt["status"] = "pass"
    except ProbeNotRun as error:
        receipt["status"] = "not_run"
        receipt["error"] = str(error)
        receipt["topology"]["cpu_device"] = {
            "status": "unavailable", "reason": str(error),
        }
        not_run = True
    except Exception as error:
        receipt["status"] = "fail"
        receipt["error"] = str(error)
        raise
    finally:
        write_json(path, receipt)
        report_path.write_text(render_report(receipt), encoding="utf-8")
    if not_run:
        print(f"NOT RUN: {device} route unavailable; receipt {path}")
    else:
        print(f"PASS: {device} matmul probe; receipt {path}")
    return receipt


def _positive_count(value):
    count = int(value)
    if str(count) != value or not 1 <= count <= 64:
        raise argparse.ArgumentTypeError("count must be an integer in 1..64")
    return count


def _repeat_count(value):
    count = int(value)
    if str(count) != value or not 1 <= count <= 10000:
        raise argparse.ArgumentTypeError("repeats must be an integer in 1..10000")
    return count


def _window_count(value):
    count = int(value)
    if str(count) != value or not 1 <= count <= 20:
        raise argparse.ArgumentTypeError("windows must be an integer in 1..20")
    return count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)
    cpu = subparsers.add_parser("cpu", help="run the 64x16x64 CPU-device probe")
    cpu.add_argument("--threads", required=True, type=_positive_count)
    cpu.add_argument("--partitions", required=True, type=_positive_count)
    cpu.add_argument("--repeats", type=_repeat_count, default=5)
    cpu.add_argument("--windows", type=_window_count, default=3)
    cpu.add_argument("--receipt", type=Path)
    verify = subparsers.add_parser("verify", help="verify a tiny fixture on one Faber route")
    verify.add_argument("--device", required=True, choices=("reference", "cpu"))
    verify.add_argument("--threads", type=_positive_count)
    verify.add_argument("--partitions", type=_positive_count)
    verify.add_argument("--receipt", type=Path)
    args = parser.parse_args(argv)
    if args.mode == "cpu":
        run_probe(args, PARALLEL_SHAPE, args.repeats, args.windows, device="cpu",
                  threads=args.threads, partitions=args.partitions)
    else:
        if args.device == "cpu" and (args.threads is None or args.partitions is None):
            parser.error("CPU verification requires explicit --threads and --partitions")
        if args.device == "reference" and (args.threads is not None or args.partitions is not None):
            parser.error("--threads and --partitions apply only with --device cpu")
        run_probe(args, TINY_SHAPE, 1, 1, device=args.device,
                  threads=args.threads, partitions=args.partitions,
                  diagnostic=args.device == "cpu")


if __name__ == "__main__":
    main()
