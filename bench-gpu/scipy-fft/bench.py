#!/usr/bin/env python3
"""Interleaved, full-output FFT measurements against the pinned SciPy worker."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import platform
import signal
import statistics
import subprocess
import sys
import time
import tomllib
from datetime import datetime, timezone

import metadata


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TARGET = ROOT / "target" / "scipy-fft"
NATIVE = ROOT / "target/scipy-fft/package/target/release/perf-scipy-fft"
COMPILER = ROOT / "target/debug/faber"
GENERATED_RUST = ROOT / "target/scipy-fft/package/target/faber/src/main.rs"
BASELINE_PYTHON = TARGET / "venv/bin/python"
BASELINE_WORKER = HERE / "baseline/worker.py"
PROCESS_TIMEOUT_SECONDS = 240
DEFAULT_INVOCATION_BUDGET_SECONDS = 240
MAX_INVOCATION_BUDGET_SECONDS = 270
SEED = 20261101
EXPECTED_PYTHON = (3, 12, 15)
EXPECTED_NUMPY = "2.2.6"
EXPECTED_SCIPY = "1.17.0"
WORKER_CHOICES = (1, 2, 4, 8)

SOURCE_FILES = (
    "bench.py",
    "metadata.py",
    "analytic.py",
    "case.toml",
    "prepare.py",
    "baseline/worker.py",
    "baseline/run.py",
    "baseline/requirements.txt",
    "baseline/requirements.lock",
    "faber/src/main.fab",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_output(*args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True,
            timeout=10, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def source_identity() -> dict:
    status = git_output("status", "--short")
    integration = metadata.integration_identity("origin/main", ROOT)
    return {
        "commit": integration["source_commit"],
        "integration_ref": integration["integration_ref"],
        "integration_commit": integration["integration_commit"],
        "integration_ref_available": integration["integration_ref_available"],
        "integration_commit_source": integration["integration_commit_source"],
        "dirty": status is None or bool(status),
        "status_short": status,
        "scenario_file_sha256": {
            name: sha256(HERE / name) if (HERE / name).is_file() else None
            for name in SOURCE_FILES
        },
    }


def load_sizes() -> dict[str, tuple[int, int]]:
    with (HERE / "case.toml").open("rb") as stream:
        manifest = tomllib.load(stream)
    if manifest.get("id") != "scipy-fft":
        raise ValueError("case.toml does not identify scipy-fft")
    sizes = {}
    for name, item in manifest.get("perf", {}).get("sizes", {}).items():
        batch, length = item["parameters"].split()
        sizes[name] = (int(batch), int(length))
    return sizes


def save_input(path: Path, values) -> None:
    """Write the same row-major text input format used by both programs."""
    batch, length = values.shape
    with path.open("w", encoding="ascii", newline="\n") as stream:
        stream.write(f"{batch}\n{length}\n")
        for value in values.flat:
            stream.write(f"{float(value):.17g}\n")


def parse_stdout(path: Path, batch: int, length: int, windows: int,
                 repetitions: int = 1, deadline: float | None = None):
    """Stream and validate all markers and all row-major complex coefficients."""
    import numpy as np

    values = np.empty((batch, length), dtype=np.complex128, order="C")
    first_seconds = None
    times = {}
    touch = None
    coefficients = 0
    with path.open("r", encoding="utf-8", errors="strict", newline="") as stream:
        for line_number, line in enumerate(stream, 1):
            if deadline is not None and line_number % 2048 == 0 and time.monotonic() >= deadline:
                raise TimeoutError("invocation budget reserved for receipt/report output")
            line = line.rstrip("\r\n")
            if line.startswith("F,"):
                if first_seconds is not None:
                    raise ValueError(f"duplicate F marker at line {line_number}")
                fields = line.split(",")
                if len(fields) != 2:
                    raise ValueError(f"malformed F marker at line {line_number}")
                first_seconds = _positive_seconds(fields[1], "first-workload", line_number)
                continue
            if line.startswith("T,"):
                fields = line.split(",")
                if len(fields) != 3:
                    raise ValueError(f"malformed T marker at line {line_number}")
                try:
                    index = int(fields[1])
                except ValueError as exc:
                    raise ValueError(f"invalid T index at line {line_number}") from exc
                if index in times:
                    raise ValueError(f"duplicate T index {index}")
                times[index] = _positive_seconds(fields[2], "warm-workload", line_number)
                continue
            if line.startswith("C,"):
                if touch is not None:
                    raise ValueError(f"duplicate C marker at line {line_number}")
                fields = line.split(",")
                if len(fields) != 2:
                    raise ValueError(f"malformed C marker at line {line_number}")
                try:
                    touch = float(fields[1])
                except ValueError as exc:
                    raise ValueError(f"invalid C scalar at line {line_number}") from exc
                if not math.isfinite(touch):
                    raise ValueError("non-finite C scalar")
                continue

            fields = line.split(",")
            if len(fields) != 4:
                raise ValueError(f"unexpected output at line {line_number}")
            expected_row, expected_column = divmod(coefficients, length)
            try:
                row, column = int(fields[0]), int(fields[1])
                real, imaginary = float(fields[2]), float(fields[3])
            except ValueError as exc:
                raise ValueError(f"invalid coefficient at line {line_number}") from exc
            if (row, column) != (expected_row, expected_column):
                raise ValueError(
                    f"coefficient order at line {line_number}: "
                    f"got ({row},{column}), expected ({expected_row},{expected_column})"
                )
            if not (math.isfinite(real) and math.isfinite(imaginary)):
                raise ValueError(f"non-finite coefficient at line {line_number}")
            if coefficients >= batch * length:
                raise ValueError("extra coefficient")
            values[row, column] = complex(real, imaginary)
            coefficients += 1

    if first_seconds is None:
        raise ValueError("missing F marker")
    if len(times) != windows:
        raise ValueError(f"expected {windows} T markers, found {len(times)}")
    indices = sorted(times)
    if indices != list(range(windows)):
        raise ValueError(f"T indices must be zero-based and contiguous, got {indices}")
    if touch is None:
        raise ValueError("missing C marker")
    expected_touch = -0.5 * windows * repetitions
    touch_tolerance = 1e-12 * max(1.0, abs(expected_touch))
    if abs(touch - expected_touch) > touch_tolerance:
        raise ValueError(
            f"C scalar {touch} does not match expected consumed value {expected_touch}"
        )
    if coefficients != batch * length:
        raise ValueError(f"expected {batch * length} coefficients, found {coefficients}")
    return {
        "first_workload_seconds": first_seconds,
        "warm_workload_seconds": {str(index): times[index] for index in indices},
        "touch": touch,
        "coefficient_count": coefficients,
    }, values


def _positive_seconds(text: str, label: str, line_number: int) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise ValueError(f"invalid {label} time at line {line_number}") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{label} time must be finite and positive at line {line_number}")
    return value


def peak_rss_bytes(path: Path) -> int | None:
    """Parse macOS `/usr/bin/time -l` peak RSS without crossing line boundaries."""
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8", errors="replace")
    prefix = re.search(
        r"^[ \t]*([\d,]+)[ \t]+maximum resident set size\b",
        text,
        re.IGNORECASE | re.MULTILINE,
    )
    if prefix:
        return int(prefix.group(1).replace(",", ""))
    label = re.search(
        r"^[ \t]*maximum resident set size(?:[ \t]*\((bytes|kbytes)\))?[ \t]*:?[ \t]*([\d,]+)",
        text,
        re.IGNORECASE | re.MULTILINE,
    )
    if label:
        amount = int(label.group(2).replace(",", ""))
        unit = (label.group(1) or "bytes").lower()
        return amount * (1024 if unit == "kbytes" else 1)
    return None


def run_one(competitor: str, pair: int, order: int, command: list[str],
            batch: int, length: int, windows: int, repetitions: int, inputs, expected,
            log_dir: Path, invocation_deadline: float, workers: int = 1,
            faber_actual_workers: int | None = None) -> dict:
    import analytic

    stem = f"pair-{pair:02d}-{order}-{competitor}"
    stdout_path = log_dir / f"{stem}.stdout"
    stderr_path = log_dir / f"{stem}.stderr"
    time_path = log_dir / f"{stem}.time"
    available = invocation_deadline - time.monotonic() - 15
    allowed_seconds = min(PROCESS_TIMEOUT_SECONDS, int(available))
    if allowed_seconds < 1:
        return {
            "pair": pair,
            "order": order,
            "competitor": competitor,
            "command": command,
            "worker_metadata": _sample_worker_metadata(
                competitor, workers, faber_actual_workers,
            ),
            "not_started_due_budget": True,
            "measurement_valid": False,
            "output_valid": False,
            "power_state": "not_started",
            "power_before": None,
            "power_after": None,
            "power_stable": False,
            "load_check_passed": None,
            "process_thread_count": "not measured; process was not started",
            "process_qos": "not measured; process was not started",
            "process_native_threadpools": "not measured; process was not started",
            "invalid_reasons": ["invocation budget reserve reached before process launch"],
            "stdout_log": str(stdout_path.relative_to(ROOT)),
            "stderr_log": str(stderr_path.relative_to(ROOT)),
            "time_log": str(time_path.relative_to(ROOT)),
        }
    before = metadata.power_state()
    load_before = metadata.load_average()
    sample = {
        "pair": pair,
        "order": order,
        "competitor": competitor,
        "command": command,
        "worker_metadata": _sample_worker_metadata(
            competitor, workers, faber_actual_workers,
        ),
        "started_utc": metadata.utc_now(),
        "power_before": before,
        "load_average_before": load_before,
        "load_check_threshold": "one-minute load average below logical CPU count",
        "process_thread_count": "unknown; worker thread count not sampled",
        "process_qos": "unknown; worker QoS not sampled",
        "process_native_threadpools": "unknown; worker thread pools not sampled",
        "inherited_priority_nice": metadata.process_priority_nice(),
        "stdout_log": str(stdout_path.relative_to(ROOT)),
        "stderr_log": str(stderr_path.relative_to(ROOT)),
        "time_log": str(time_path.relative_to(ROOT)),
        "timeout_seconds": allowed_seconds,
        "measurement_valid": False,
    }

    timer = Path("/usr/bin/time")
    timed_command = ([str(timer), "-l", "-o", str(time_path), *command]
                     if timer.is_file() else command)
    process_start = time.monotonic()
    returncode = None
    timeout = False
    process_error = None
    try:
        with stdout_path.open("wb") as stdout_file, stderr_path.open("wb") as stderr_file:
            process = subprocess.Popen(
                timed_command,
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                stdout=stdout_file,
                stderr=stderr_file,
                start_new_session=True,
            )
            try:
                returncode = process.wait(timeout=allowed_seconds)
            except subprocess.TimeoutExpired:
                timeout = True
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    returncode = process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    returncode = process.wait()
    except (OSError, subprocess.SubprocessError) as exc:
        process_error = f"{type(exc).__name__}: {exc}"
    elapsed = time.monotonic() - process_start
    after = metadata.power_state()
    load_after = metadata.load_average()
    stable_power, power_reason = metadata.power_is_stable(before, after)
    logical_cpus = os.cpu_count()
    load_check = None
    if load_before is not None and load_after is not None and logical_cpus:
        load_check = load_before[0] < logical_cpus and load_after[0] < logical_cpus
    sample.update({
        "completed_utc": metadata.utc_now(),
        "power_after": after,
        "load_average_after": load_after,
        "load_check_passed": load_check,
        "power_stable": stable_power,
        "power_reason": power_reason,
        "power_state": before.get("state") if stable_power else "unknown_or_changed",
        "process_wall_seconds_diagnostic_only": elapsed,
        "exit_code": returncode,
        "timed_out": timeout,
        "process_error": process_error,
        "peak_rss_bytes": peak_rss_bytes(time_path),
    })

    reasons = []
    if timeout:
        reasons.append(f"process exceeded {allowed_seconds}s cap")
    if process_error:
        reasons.append(process_error)
    if returncode != 0:
        reasons.append(f"process exit code {returncode}")
    if not stable_power:
        reasons.append(power_reason)
    if returncode == 0 and not timeout and not process_error:
        try:
            timings, actual = parse_stdout(
                stdout_path, batch, length, windows, repetitions,
                deadline=invocation_deadline - 15,
            )
            output_check = analytic.check_output(actual, expected, inputs)
            sample["timings"] = timings
            sample["output_check"] = output_check
            sample["output_valid"] = True
        except (OSError, UnicodeError, ValueError, TypeError) as exc:
            sample["output_valid"] = False
            sample["output_error"] = f"{type(exc).__name__}: {exc}"
            reasons.append(sample["output_error"])
    else:
        sample["output_valid"] = False
        sample["output_error"] = "not parsed because process did not complete successfully"

    sample["invalid_reasons"] = reasons
    sample["measurement_valid"] = (
        returncode == 0 and not timeout and not process_error
        and stable_power and sample["output_valid"]
    )
    return sample


def _sample_worker_metadata(competitor: str, requested_workers: int,
                            faber_actual_workers: int | None) -> dict:
    return {
        "pass_class": "single-thread" if requested_workers == 1 else "parallel",
        "requested_compute_workers": requested_workers,
        "faber_actual_compute_workers": (
            faber_actual_workers if competitor == "faber" else None
        ),
        "scipy_requested_workers": requested_workers if competitor == "scipy" else None,
    }


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def summarize(samples: list[dict], windows: int) -> dict:
    valid = [sample for sample in samples if sample["measurement_valid"]]
    by_competitor = {}
    for competitor in ("faber", "scipy"):
        by_power_state = {}
        for state in ("ac", "battery"):
            group = [sample for sample in valid if sample["competitor"] == competitor
                     and sample["power_state"] == state]
            warm = [value for sample in group
                    for value in sample["timings"]["warm_workload_seconds"].values()]
            cold = [sample["timings"]["first_workload_seconds"] for sample in group]
            rss = [sample["peak_rss_bytes"] for sample in group
                   if sample["peak_rss_bytes"] is not None]
            by_power_state[state] = {
                "valid_processes": len(group),
                "warm_window_count": len(warm),
                "warm_median_seconds": _median(warm),
                "warm_min_seconds": min(warm) if warm else None,
                "warm_max_seconds": max(warm) if warm else None,
                "first_workload_median_seconds": _median(cold),
                "peak_rss_median_bytes": int(statistics.median(rss)) if rss else None,
            }
        by_competitor[competitor] = {"by_power_state": by_power_state}

    ratios_by_power = {"ac": [], "battery": []}
    windows_by_power = {"ac": [], "battery": []}
    for pair in sorted({sample["pair"] for sample in samples}):
        faber = next((sample for sample in samples if sample["pair"] == pair
                      and sample["competitor"] == "faber"), None)
        scipy = next((sample for sample in samples if sample["pair"] == pair
                      and sample["competitor"] == "scipy"), None)
        if not faber or not scipy or not faber["measurement_valid"] or not scipy["measurement_valid"]:
            continue
        power = faber["power_state"]
        if power != scipy["power_state"] or power not in ratios_by_power:
            continue
        faber_times = faber["timings"]["warm_workload_seconds"]
        scipy_times = scipy["timings"]["warm_workload_seconds"]
        if set(faber_times) != set(scipy_times):
            continue
        for index in faber_times:
            ratio = faber_times[index] / scipy_times[index]
            if math.isfinite(ratio) and ratio > 0:
                ratios_by_power[power].append(ratio)
                windows_by_power[power].append({
                    "pair": pair,
                    "window": int(index),
                    "power_state": power,
                    "faber_over_scipy": ratio,
                })
    by_power = {
        state: {
            "paired_window_count": len(ratios_by_power[state]),
            "median": _median(ratios_by_power[state]),
            "min": min(ratios_by_power[state]) if ratios_by_power[state] else None,
            "max": max(ratios_by_power[state]) if ratios_by_power[state] else None,
            "samples": windows_by_power[state],
        }
        for state in ("ac", "battery")
    }
    active_states = [state for state in ("ac", "battery") if ratios_by_power[state]]
    if len(active_states) == 1:
        only_state = active_states[0]
        aggregate = dict(by_power[only_state])
    else:
        aggregate = {
            "paired_window_count": sum(len(values) for values in ratios_by_power.values()),
            "median": None,
            "min": None,
            "max": None,
            "samples": [],
        }
    return {
        "by_competitor": by_competitor,
        "paired_warm_ratio": {
            "meaning": "Faber warm seconds / SciPy warm seconds; values above 1 mean Faber is slower",
            **aggregate,
            "stratified_by_power_state": by_power,
            "pooled_across_power_sources": False,
        },
        "requested_windows_per_process": windows,
    }


def render_report(receipt: dict) -> str:
    summary = receipt["summary"]
    run = receipt["run"]
    requested_workers = run["requested_compute_workers"]
    faber_workers = run["faber_actual_compute_workers"]
    pass_class = run["pass_class"]
    faber_label = (
        "Faber native release (direct)"
        if faber_workers == 1
        else "Faber native release (@call row chunks)"
    )
    scipy_label = f"SciPy (workers={run['scipy_requested_workers']})"
    lines = [
        f"# SciPy FFT benchmark: {receipt['size']['name']} ({pass_class} pass)",
        "",
        f"**Collected:** {receipt['completed_utc']}  ",
        f"**Run class:** {receipt['quality']['run_class']}  ",
        f"**Final claim eligible:** {'yes' if receipt['quality']['final_claim_eligible'] else 'no'}",
        "",
        "## Workload",
        "",
        f"Float64 rows: {receipt['size']['batch']} × {receipt['size']['length']}; "
        f"seed {receipt['input']['seed']}.",
        f"Pass classification: {pass_class}; requested compute workers: {requested_workers}; "
        f"Faber actual compute workers: {faber_workers} (min(batch, request)); "
        f"SciPy workers parameter: {run['scipy_requested_workers']}.",
        "Pass classification follows the requested worker count; Faber's actual count can be "
        "lower when the batch has fewer rows.",
        f"Faber route: {receipt['measurement_boundary']['faber_parallel_route']}. "
        f"Its compute budget counts the main thread plus local route-handler threads; auxiliary "
        f"router thread count is unknown and excluded. SciPy child-process thread count is unknown.",
        "No device lanes, CPU partitions or cluster workers are used by this benchmark pass.",
        "Both implementations receive the same text input and their complete output is checked "
        "against the independent analytic oracle for every process.",
        "",
        "The primary timing is each `T` marker: repeated warm transforms with result allocation "
        "and usable output included, averaged per workload by the worker. `F` is the first "
        "transform after process launch setup, input decoding and Faber planning; it excludes "
        "process startup and is not end-to-end cold latency. Whole-process wall time includes "
        "startup and complete output serialization and is diagnostic only.",
        "",
        "## Results",
        "",
        "| Implementation | Valid fresh processes | Warm median (s) | Warm range (s) | First workload median (s) | Median peak RSS (MiB) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, label in (("faber", faber_label), ("scipy", scipy_label)):
        by_power = summary["by_competitor"][name]["by_power_state"]
        for state in ("ac", "battery"):
            result = by_power[state]
            if result["valid_processes"] == 0 and state == "battery":
                continue
            median = result["warm_median_seconds"]
            low, high = result["warm_min_seconds"], result["warm_max_seconds"]
            first = result["first_workload_median_seconds"]
            rss = result["peak_rss_median_bytes"]
            lines.append(
                f"| {label} ({state}) | {result['valid_processes']} | {_fmt(median)} | "
                f"{_fmt(low)}–{_fmt(high)} | {_fmt(first)} | "
                f"{_fmt(rss / (1024 * 1024) if rss is not None else None)} |"
            )
    ratio = summary["paired_warm_ratio"]
    ratios_by_power = ratio["stratified_by_power_state"]
    ratio_text = []
    for state in ("ac", "battery"):
        state_ratio = ratios_by_power[state]
        if state_ratio["paired_window_count"]:
            ratio_text.append(
                f"{state}: {_fmt(state_ratio['median'])}× "
                f"({state_ratio['paired_window_count']} windows)"
            )
    if len(ratio_text) == 1:
        ratio_line = f"Paired warm Faber/SciPy ratio: **{ratio_text[0]}**."
    elif ratio_text:
        ratio_line = "Paired warm Faber/SciPy ratios, kept separate by power source: " + "; ".join(ratio_text) + "."
    else:
        ratio_line = "Paired warm Faber/SciPy ratio: unavailable; no valid same-power-source pairs."
    lines += [
        "",
        ratio_line + " Ratios are descriptive and same-host only.",
        "",
        "## Process samples",
        "",
        "| Pair | Order | Implementation | Worker budget | Power before → after | F first workload (s) | T warm windows (s) | Process wall (s, diagnostic) | Peak RSS (MiB) | Measurement | Output |",
        "| ---: | ---: | --- | --- | --- | ---: | --- | ---: | ---: | --- | --- |",
    ]
    for sample in receipt["samples"]:
        timings = sample.get("timings", {})
        before = (sample.get("power_before") or {}).get("state", "not_started")
        after = (sample.get("power_after") or {}).get("state", "unknown")
        worker = sample.get("worker_metadata", {})
        if sample["competitor"] == "faber":
            sample_faber_workers = worker.get("faber_actual_compute_workers")
            if sample_faber_workers is None:
                sample_faber_workers = faber_workers
            worker_text = (
                f"requested {worker.get('requested_compute_workers', requested_workers)}; "
                f"actual {sample_faber_workers}"
            )
        else:
            worker_text = (
                f"SciPy requested {worker.get('scipy_requested_workers', requested_workers)}; "
                "actual threads unknown"
            )
        warm = timings.get("warm_workload_seconds", {})
        warm_text = ", ".join(_fmt(value) for value in warm.values()) or "n/a"
        rss = sample.get("peak_rss_bytes")
        measurement = "valid" if sample["measurement_valid"] else "invalid"
        output = "pass" if sample.get("output_valid") else "fail"
        lines.append(
            f"| {sample['pair'] + 1} | {sample['order'] + 1} | {sample['competitor']} | "
            f"{worker_text} | {before} → {after} | {_fmt(timings.get('first_workload_seconds'))} | "
            f"{warm_text} | {_fmt(sample.get('process_wall_seconds_diagnostic_only'))} | "
            f"{_fmt(rss / (1024 * 1024) if rss is not None else None)} | {measurement} | {output} |"
        )
    lines += [
        "",
        "## Build and host identity",
        "",
        f"Source commit: `{receipt['source']['commit']}`; "
        f"integration commit: `{receipt['source']['integration_commit']}`; "
        f"source dirty: {'yes' if receipt['source']['dirty'] else 'no'}.",
        f"Compiler SHA-256: `{receipt['native']['compiler_sha256']}`. "
        f"Compiler: {receipt['native']['compiler_version'] or 'version unavailable'}. "
        f"Native executable SHA-256: `{receipt['native']['native_executable_sha256']}`. "
        f"Generated Rust SHA-256: `{receipt['native']['generated_rust_sha256']}`.",
        f"Build commands: `{json.dumps(receipt['native']['build_steps'], sort_keys=True)}`. "
        f"Profile/flags: {receipt['native']['build_profile']}; "
        f"build environment `{json.dumps(receipt['native']['build_environment'], sort_keys=True)}`; "
        f"benchmark environment `{json.dumps(receipt['native']['benchmark_environment_rust_flags'], sort_keys=True)}`; "
        f"toolchain `{json.dumps(receipt['native']['build_toolchain'], sort_keys=True)}`; "
        f"Cargo.lock SHA-256 `{receipt['native']['cargo_lock_sha256']}`.",
        f"Host: {receipt['host']['cpu_model'] or 'unknown'}; {receipt['host']['platform']}; "
        f"{receipt['host']['logical_cpu_count']} logical CPUs; "
        f"{_fmt(receipt['host']['physical_memory_bytes'] / (1024 ** 3) if receipt['host']['physical_memory_bytes'] else None)} GiB memory; "
        f"load averages {receipt['host']['load_average_1_5_15']}.",
        f"Runtime: Python {receipt['dependencies']['python'].split()[0]}, "
        f"NumPy {receipt['dependencies']['numpy']}, SciPy {receipt['dependencies']['scipy']}; "
        f"CPU thread pools: `{json.dumps(receipt['dependencies']['threadpools'], sort_keys=True)}`.",
        f"Thread environment: `{json.dumps(receipt['host']['thread_environment'], sort_keys=True)}`. "
        "Per-process thread count and QoS were not sampled and are recorded as unknown.",
        "SciPy native dependency configuration:",
        "",
        "```text",
        receipt["dependencies"]["native_dependency_config"].rstrip(),
        "```",
        "",
        "## Measurement quality",
        "",
        f"Quiet-host reservation declared: {'yes' if receipt['quality']['quiet_reserved'] else 'no'}. "
        f"Load stayed below one-minute logical-CPU saturation threshold: "
        f"{'yes' if receipt['quality']['load_check_passed'] else 'no'}. "
        f"Source tree clean: {'yes' if receipt['source']['dirty'] is False else 'no'}.",
        "Power source is recorded immediately before and after every process. Battery samples "
        "and runs without a quiet-host reservation remain exploratory.",
        "",
    ]
    if receipt["quality"]["reasons"]:
        lines += ["Reasons final claims are unavailable:", ""]
        lines += [f"- {reason}" for reason in receipt["quality"]["reasons"]]
        lines.append("")
    failures = [sample for sample in receipt["samples"] if not sample["measurement_valid"]]
    if failures:
        lines += ["Invalid process samples:", ""]
        for sample in failures:
            reasons = "; ".join(sample.get("invalid_reasons", [])) or "measurement invalid"
            lines.append(
                f"- Pair {sample['pair'] + 1} {sample['competitor']}: {reasons}. "
                f"Logs: `{sample['stdout_log']}`, `{sample['stderr_log']}`."
            )
        lines.append("")
    lines += [
        "## Reproduction",
        "",
        f"`bench-gpu/scipy-fft/benchmark --size {receipt['size']['name']} "
        f"--rounds {receipt['run']['rounds']} --windows {receipt['run']['windows']} "
        f"--repetitions {receipt['run']['repetitions']} --workers {requested_workers}"
        + (" --quiet-reserved" if receipt["quality"]["quiet_reserved"] else ""),
        "",
        f"Receipt: `{receipt['receipt_path']}`. Complete stdout/stderr and `/usr/bin/time` "
        f"logs: `{receipt['log_directory']}/`.",
        "",
    ]
    return "\n".join(lines)


def _fmt(value) -> str:
    return "n/a" if value is None else f"{value:.6g}"


def _dependency_metadata(workers: int = 1) -> dict:
    import numpy as np
    import scipy

    if sys.version_info[:3] != EXPECTED_PYTHON:
        raise RuntimeError(
            f"benchmark must run in pinned Python {'.'.join(map(str, EXPECTED_PYTHON))}; "
            f"got {platform.python_version()}"
        )
    if np.__version__ != EXPECTED_NUMPY or scipy.__version__ != EXPECTED_SCIPY:
        raise RuntimeError(
            f"baseline environment mismatch: NumPy {np.__version__}, SciPy {scipy.__version__}; "
            f"expected {EXPECTED_NUMPY}, {EXPECTED_SCIPY}"
        )

    pools = None
    try:
        from threadpoolctl import threadpool_info
        pools = threadpool_info()
    except ImportError:
        pools = {"status": "unknown", "reason": "threadpoolctl is unavailable"}
    config = io.StringIO()
    with contextlib.redirect_stdout(config):
        scipy.show_config()
    return {
        "python": sys.version,
        "python_executable": sys.executable,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scipy_fft_workers": workers,
        "threadpools": {
            "benchmark_driver": pools,
            "worker_processes": "unknown; child process thread pools were not sampled",
        },
        "native_dependency_config": config.getvalue(),
    }


def _native_metadata() -> dict:
    build_receipt_path = TARGET / "build-receipt.json"
    required = (NATIVE, COMPILER, GENERATED_RUST, BASELINE_PYTHON,
                BASELINE_WORKER, build_receipt_path)
    missing = [str(path.relative_to(ROOT)) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError("required built artifacts are missing: " + ", ".join(missing)
                           + "; run bench-gpu/scipy-fft/prepare first")
    try:
        build_receipt = json.loads(build_receipt_path.read_text(encoding="utf-8"))
        recorded_hashes = build_receipt["sha256"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise RuntimeError(f"invalid build receipt at {build_receipt_path}") from exc
    if not isinstance(recorded_hashes, dict):
        raise RuntimeError(f"build receipt has no artifact hash map: {build_receipt_path}")
    actual_hashes = {
        "compiler": sha256(COMPILER),
        "native": sha256(NATIVE),
        "generated_rust": sha256(GENERATED_RUST),
        "faber_source": sha256(HERE / "faber/src/main.fab"),
    }
    mismatches = [
        name for name, digest in actual_hashes.items()
        if recorded_hashes.get(name) != digest
    ]
    if mismatches:
        raise RuntimeError(
            "stale native build receipt for " + ", ".join(mismatches)
            + "; rerun bench-gpu/scipy-fft/prepare"
        )
    version = None
    try:
        result = subprocess.run(
            [str(COMPILER), "--version"], cwd=ROOT, capture_output=True,
            text=True, timeout=5, check=False,
        )
        if result.returncode == 0:
            version = result.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    return {
        "compiler_path": str(COMPILER.relative_to(ROOT)),
        "compiler_sha256": sha256(COMPILER),
        "compiler_version": version,
        "build_steps": build_receipt.get("steps", []),
        "native_executable_path": str(NATIVE.relative_to(ROOT)),
        "native_executable_sha256": sha256(NATIVE),
        "generated_rust_path": str(GENERATED_RUST.relative_to(ROOT)),
        "generated_rust_sha256": sha256(GENERATED_RUST),
        "build_receipt_sha256": (
            sha256(build_receipt_path)
        ),
        "build_source_commit": build_receipt.get("source"),
        "build_toolchain": build_receipt.get("toolchain", {"status": "unknown"}),
        "build_environment": build_receipt.get("build_environment", {"status": "unknown"}),
        "cargo_lock_sha256": build_receipt.get("cargo_lock_sha256"),
        "faber_build_command": [
            "target/debug/faber", "build", "--target", "rust", "--release",
            "target/scipy-fft/package",
        ],
        "build_profile": "release; generated package Cargo defaults",
        "benchmark_environment_rust_flags": {
            key: os.environ.get(key)
            for key in ("RUSTFLAGS", "CARGO_PROFILE_RELEASE_LTO", "CARGO_PROFILE_RELEASE_CODEGEN_UNITS")
        },
        "runtime_backend": "native Rust, release executable",
    }


def _write_receipt(path: Path, receipt: dict) -> None:
    """Atomically persist the current state so an interrupted run keeps samples."""
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(partial, path)


def _output_paths(value: str | None, size: str, workers: int) -> tuple[Path, Path, Path]:
    if value:
        path = Path(value)
        if not path.is_absolute():
            path = ROOT / path
        path = path.resolve()
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        path = TARGET / "benchmark" / f"{stamp}-{size}-workers-{workers}.json"
    target_root = (ROOT / "target").resolve()
    if not path.is_relative_to(target_root):
        raise ValueError("--output must be a JSON path inside this checkout's target/ tree")
    if path.suffix.lower() != ".json":
        raise ValueError("--output must end in .json")
    report = path.with_suffix(".md")
    log_dir = path.parent / f"{path.stem}-logs"
    partial = path.with_name(path.name + ".partial")
    if path.exists() or report.exists() or log_dir.exists() or partial.exists():
        raise FileExistsError("receipt/report/log path exists; benchmark artifacts are immutable")
    path.parent.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True)
    return path, report, log_dir


def _process_command(competitor: str, executable: Path, input_path: Path,
                    windows: int, repetitions: int, workers: int) -> list[str]:
    if competitor == "faber":
        return [
            str(executable), str(input_path), str(windows),
            str(repetitions), str(workers),
        ]
    if competitor == "scipy":
        return [
            str(executable), str(BASELINE_WORKER), str(input_path),
            str(windows), str(repetitions), str(workers),
        ]
    raise ValueError(f"unknown FFT benchmark competitor: {competitor}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=sorted(load_sizes()), default="smoke")
    parser.add_argument("--rounds", type=int, default=3,
                        help="fresh interleaved Faber/SciPy process pairs (default: 3)")
    parser.add_argument("--windows", type=int, default=3,
                        help="warm timed workloads in each process (default: 3)")
    parser.add_argument("--repetitions", type=int, default=1,
                        help="repeated transforms per timed workload (default: 1)")
    parser.add_argument("--workers", type=int, choices=WORKER_CHOICES, default=1,
                        help="compute-worker budget for this single-thread or parallel pass (default: 1)")
    parser.add_argument("--budget-seconds", type=int, default=DEFAULT_INVOCATION_BUDGET_SECONDS,
                        help="maximum total invocation budget, 30–270 seconds (default: 240)")
    parser.add_argument("--quiet-reserved", action="store_true",
                        help="declare that this host window was explicitly reserved and quiet")
    parser.add_argument("--output", help="receipt JSON path, confined to this checkout's target/")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.rounds < 1 or args.windows < 1 or args.repetitions < 1:
        parser.error("rounds, windows and repetitions must all be positive")
    if not 30 <= args.budget_seconds <= MAX_INVOCATION_BUDGET_SECONDS:
        parser.error("budget-seconds must be between 30 and 270")
    invocation_start = time.monotonic()
    invocation_deadline = invocation_start + args.budget_seconds

    try:
        import analytic
        import numpy as np

        dependencies = _dependency_metadata(args.workers)
        native = _native_metadata()
        source = source_identity()
        batch, length = load_sizes()[args.size]
        inputs = analytic.make_input(batch, length, seed=SEED)
        expected = analytic.reference(batch, length, seed=SEED)
        if inputs.shape != (batch, length) or inputs.dtype != np.float64 or not inputs.flags.c_contiguous:
            raise RuntimeError("analytic input must be C-contiguous float64 with declared shape")
        if expected.shape != (batch, length) or expected.dtype != np.complex128:
            raise RuntimeError("analytic reference must be complex128 with declared shape")

        receipt_path, report_path, log_dir = _output_paths(args.output, args.size, args.workers)
        input_path = log_dir / "input.txt"
        save_input(input_path, inputs)
        input_hash = sha256(input_path)
        host = metadata.collect_host()
        faber_actual_workers = min(batch, args.workers)
        pass_class = "single-thread" if args.workers == 1 else "parallel"
        receipt = {
            "schema_version": 1,
            "scenario": "scipy-fft",
            "phase": "measurement",
            "pass_class": pass_class,
            "status": "in_progress",
            "started_utc": metadata.utc_now(),
            "source": source,
            "size": {"name": args.size, "batch": batch, "length": length, "dtype": "float64"},
            "input": {"path": str(input_path.relative_to(ROOT)), "sha256": input_hash, "seed": SEED},
            "run": {
                "pass_class": pass_class,
                "requested_compute_workers": args.workers,
                "faber_actual_compute_workers": faber_actual_workers,
                "scipy_requested_workers": args.workers,
                "faber_thread_budget_definition": (
                    "actual=min(batch, requested); the main thread computes one chunk and each "
                    "additional compute worker is one local @call handler thread"
                ),
                "faber_auxiliary_router_threads": (
                    "unknown; not sampled and excluded from the compute-worker budget"
                ),
                "scipy_actual_worker_threads": (
                    "unknown; child-process thread count not sampled"
                ),
                "rounds": args.rounds,
                "windows": args.windows,
                "repetitions": args.repetitions,
                "invocation_budget_seconds": args.budget_seconds,
                "pair_order": "Faber then SciPy on even pairs; SciPy then Faber on odd pairs",
                "process_timeout_seconds": PROCESS_TIMEOUT_SECONDS,
            },
            "host": host,
            "dependencies": dependencies,
            "native": native,
            "measurement_boundary": {
                "primary": "worker T timings: warm repeated transforms, result allocation and usable output included",
                "first_workload": "F timing excludes process startup, input decoding and Faber twiddle planning; not end-to-end cold latency",
                "process_wall": "includes process startup and complete stdout serialization; diagnostic only and never ratioed",
                "output_validation": "complete output checked after each process, outside timed regions",
                "power": "pmset source captured immediately before and after each process",
                "scipy_call": (
                    f"scipy.fft.fft(axis=-1, norm='backward', workers={args.workers})"
                ),
                "faber_parallel_route": (
                    "native Rust local @call row chunks"
                    if faber_actual_workers > 1 else "native Rust direct single-thread transform"
                ),
                "device_lanes_partitions_clusters": "not used by this benchmark pass",
            },
            "receipt_path": str(receipt_path.relative_to(ROOT)),
            "report_path": str(report_path.relative_to(ROOT)),
            "log_directory": str(log_dir.relative_to(ROOT)),
            "samples": [],
        }
        receipt["summary"] = summarize(receipt["samples"], args.windows)
        _write_receipt(receipt_path, receipt)

        for pair in range(args.rounds):
            order = ([("faber", NATIVE), ("scipy", BASELINE_PYTHON)] if pair % 2 == 0
                     else [("scipy", BASELINE_PYTHON), ("faber", NATIVE)])
            for order_index, (competitor, executable) in enumerate(order):
                command = _process_command(
                    competitor, executable, input_path,
                    args.windows, args.repetitions, args.workers,
                )
                sample = run_one(
                    competitor, pair, order_index, command, batch, length,
                    args.windows, args.repetitions, inputs, expected, log_dir,
                    invocation_deadline, workers=args.workers,
                    faber_actual_workers=faber_actual_workers,
                )
                receipt["samples"].append(sample)
                _write_receipt(receipt_path, receipt)
                receipt["summary"] = summarize(receipt["samples"], args.windows)
                _write_receipt(receipt_path, receipt)

        summary = summarize(receipt["samples"], args.windows)
        receipt["summary"] = summary
        invalid_count = sum(not sample["measurement_valid"] for sample in receipt["samples"])
        power_states = [sample["power_state"] for sample in receipt["samples"]]
        reasons = []
        if not args.quiet_reserved:
            reasons.append("no explicit quiet-host reservation was declared")
        if source["dirty"]:
            reasons.append("source tree was dirty when the run started")
        if args.rounds < 3:
            reasons.append("fewer than three fresh process pairs were requested")
        if invalid_count:
            reasons.append(f"{invalid_count} process sample(s) had invalid timing, power, or output")
        if any(state == "battery" for state in power_states):
            reasons.append("one or more benchmark processes ran on battery power")
        if any(state != "ac" for state in power_states):
            reasons.append("all benchmark samples must have stable AC power for a final claim")
        load_check_passed = (
            len(receipt["samples"]) == args.rounds * 2
            and all(sample.get("load_check_passed") is True for sample in receipt["samples"])
        )
        if not load_check_passed:
            reasons.append(
                "one or more samples did not pass the before/after load check "
                "(one-minute load average below logical CPU count)"
            )
        reasons.append(
            "per-process thread count, QoS and native thread-pool state were not measured"
        )
        eligible = not reasons
        receipt["quality"] = {
            "quiet_reserved": args.quiet_reserved,
            "run_class": "reserved candidate" if eligible else "exploratory",
            "final_claim_eligible": eligible,
            "reasons": reasons,
            "load_check_passed": load_check_passed,
            "load_check_threshold": "one-minute load average below logical CPU count at both process edges",
            "valid_processes": len(receipt["samples"]) - invalid_count,
            "requested_processes": args.rounds * 2,
        }
        receipt["completed_utc"] = metadata.utc_now()
        receipt["elapsed_seconds"] = time.monotonic() - invocation_start
        receipt["status"] = (
            "complete" if receipt["quality"]["valid_processes"] == args.rounds * 2
            else "complete_with_invalid_samples"
        )
        report_text = render_report(receipt)
        _write_receipt(receipt_path, receipt)
        report_path.write_text(report_text, encoding="utf-8")
        print(f"Receipt: {receipt_path}")
        print(f"Report: {report_path}")
        print(f"Valid process samples: {receipt['quality']['valid_processes']}/{args.rounds * 2}")
        print(f"Final claim eligible: {'yes' if eligible else 'no'}")
        return 0 if receipt["quality"]["valid_processes"] == args.rounds * 2 else 1
    except (OSError, RuntimeError, ValueError, ImportError) as exc:
        print(f"benchmark preflight failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
