#!/usr/bin/env python3
"""Verify and measure the orbit scenario; write JSON receipts and a Markdown report."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shlex
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from checker import (check, check_measurement_durations, normalize_numba, parse_faber,
                     rejects_wrong_result)
from oracle import solve

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "target/numba-particles"
COMPILER = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target")) / "debug/faber"
PACKAGE_STAGE = ROOT / "target/numba-particles/faber-build"
PACKAGE_BINARY = PACKAGE_STAGE / "target/debug/numba-particles"
SOURCE_FILES = (
    HERE / "case.toml", HERE / "oracle.py", HERE / "checker.py",
    HERE / "scenario.py", HERE / "test_checker.py",
    HERE / "baseline/orbit_baseline.py", HERE / "baseline/compare_baseline.py",
    HERE / "baseline/bench_routes.py", HERE / "baseline/environment.py",
    HERE / "baseline/requirements.txt", HERE / "baseline/requirements.lock",
    HERE / "baseline/setup.sh", HERE / "faber/faber.toml",
    HERE / "faber/src/main.fab", HERE / "faber/src/orbita.fab",
    HERE / "fixtures/magna-256.args", HERE / "fixtures/magna-256.expected",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(command: list[str], timeout: int = 600) -> tuple[str, str, float]:
    started = time.perf_counter()
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                            timeout=timeout, env={**os.environ,
                            "XDG_CACHE_HOME": str(OUT / "cache"),
                            "GIT_OPTIONAL_LOCKS": "0"})
    elapsed = time.perf_counter() - started
    if result.returncode:
        raise RuntimeError(f"exit {result.returncode}; stdout={result.stdout!r}; "
                           f"stderr={result.stderr!r}")
    return result.stdout, result.stderr, elapsed


def _compiler_identity(binary: Path) -> dict[str, str]:
    """Capture compiler version and the exact target table, or an error for each probe."""
    identity = {}
    for field, arguments in (("compiler_version", ("--version",)),
                             ("compiler_targets", ("targets",))):
        try:
            result = subprocess.run([str(binary), *arguments], cwd=ROOT, text=True,
                                    capture_output=True, check=True, timeout=30)
            identity[field] = result.stdout.strip()
        except (OSError, subprocess.SubprocessError) as error:
            identity[field] = f"ERROR: {error}"
    return identity


def power_source() -> str:
    if platform.system() != "Darwin":
        return "not-available-on-this-platform"
    try:
        result = subprocess.run(["pmset", "-g", "ps"], capture_output=True,
                                text=True, timeout=10, check=True)
        if "AC Power" in result.stdout:
            return "AC"
        if "Battery Power" in result.stdout:
            return "battery"
        return "unknown"
    except (OSError, subprocess.SubprocessError):
        return "query-failed"


def collect(repetitions: int) -> dict:
    if not COMPILER.is_file():
        raise SystemExit(f"missing compiler {COMPILER}; first run: cargo build -p faber")
    if not PACKAGE_BINARY.is_file():
        raise SystemExit("missing generated Rust package executable; use the documented build commands")
    python = OUT / "venv/bin/python"
    if not python.is_file():
        raise SystemExit("missing pinned Numba environment; first run: "
                         "bench-gpu/numba-particles/baseline/setup.sh")
    fixture_input = [int(value) for value in
                     (HERE / "fixtures/magna-256.args").read_text().split()]
    particles, batches, first_id = fixture_input
    if batches != 1:
        raise ValueError("the independent smoke oracle currently requires one batch")
    expected = solve(particles, first_id)
    baseline_command = [str(python), str(HERE / "baseline/orbit_baseline.py"),
                        "numba", str(particles), str(first_id), "--samples",
                        "--threads", "18", "--warmup", "1"]
    faber_command = [str(PACKAGE_BINARY), str(particles), str(batches), str(first_id)]
    rows = []
    failures = []
    start_load_average = os.getloadavg() if hasattr(os, "getloadavg") else None
    power_at_start = power_source()
    for index in range(repetitions):
        row = {"repetition": index + 1,
               "starting_load_average": os.getloadavg() if hasattr(os, "getloadavg") else None,
               "power_before": power_source()}
        try:
            stdout, stderr, wall = run(baseline_command)
            row["baseline"] = {"route": "Numba prange, 18 threads, warmed kernel",
                                "command": baseline_command, "process_wall_s": wall,
                                "stdout": stdout.strip(), "stderr": stderr,
                                "checked": False, "power_after": power_source()}
            record = json.loads(stdout.strip().splitlines()[-1])
            check(normalize_numba(record), expected, f"Numba prange repetition {index + 1}")
            row["baseline"].update({"kernel_s": record["kernel_s"], "checked": True})
        except Exception as error:
            failures.append({"repetition": index + 1, "competitor": "numba", "error": str(error)})
            row.setdefault("baseline", {"route": "Numba prange", "command": baseline_command,
                                         "checked": False, "error": str(error),
                                         "power_after": power_source()})
            row["baseline"]["error"] = str(error)
        try:
            stdout, stderr, wall = run(faber_command, timeout=900)
            row["faber"] = {"route": "Faber generated Rust package executable (host CPU)",
                            "command": faber_command, "process_wall_s": wall,
                            "stdout": stdout.strip(), "stderr": stderr,
                            "checked": False, "power_after": power_source()}
            result = parse_faber(stdout)
            check(result, expected, f"Faber generated Rust repetition {index + 1}")
            wrong_rejected = rejects_wrong_result(result, expected)
            if not wrong_rejected:
                raise AssertionError("deliberately wrong wall count was accepted")
            row["faber"].update({"checked": True})
            row["deliberate_corruption_rejected"] = True
        except Exception as error:
            failures.append({"repetition": index + 1, "competitor": "faber", "error": str(error)})
            row.setdefault("faber", {"route": "Faber generated Rust package executable (host CPU)",
                                      "command": faber_command, "checked": False,
                                      "error": str(error), "power_after": power_source()})
            row["faber"]["error"] = str(error)
        if row.get("baseline", {}).get("checked") and row.get("faber", {}).get("checked"):
            try:
                check_measurement_durations({
                    "numba_kernel_s": row["baseline"]["kernel_s"],
                    "numba_process_wall_s": row["baseline"]["process_wall_s"],
                    "faber_process_wall_s": row["faber"]["process_wall_s"],
                })
                row["measurement_valid"] = True
            except ValueError as error:
                failures.append({"repetition": index + 1, "competitor": "measurement",
                                 "error": str(error)})
                row["measurement_valid"] = False
        else:
            row["measurement_valid"] = False
        rows.append(row)
        row["power_after_pair"] = power_source()

    probe = subprocess.run([str(python), str(HERE / "baseline/environment.py")],
                           cwd=ROOT, text=True, capture_output=True, check=True,
                           env={**os.environ, "NUMBA_NUM_THREADS": "18"})
    environment_probe = json.loads(probe.stdout)
    load_average = os.getloadavg() if hasattr(os, "getloadavg") else None
    worktree_status = subprocess.check_output(
        ["git", "status", "--short"], cwd=ROOT, text=True)
    return {
        "schema_version": 1,
        "scenario": "numba-particles",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "kind": "correctness-and-exploratory-smoke-timing",
        "status": "PASS" if not failures else "FAIL",
        "input": {"particles": particles, "batches": batches,
                  "first_id": first_id, "steps_cap": 1000,
                  "sha256": sha256(HERE / "fixtures/magna-256.args")},
        "oracle": {"implementation": "independent scalar Python binary64; analytic field table",
                   "summary": {key: expected[key] for key in
                               ("m0", "m1", "m2", "m3", "m4",
                                "max_energy_drift", "total_steps")},
                   "samples": expected["samples"]},
        "environment": {"platform": platform.platform(), "machine": platform.machine(),
                        "rustc_version": subprocess.check_output(["rustc", "--version", "-v"], text=True).strip(),
                        "cargo_version": subprocess.check_output(["cargo", "--version"], text=True).strip(),
                        "power_source_at_start": power_at_start,
                        "power_source_at_receipt": power_source(),
                        "starting_load_average": start_load_average,
                        "load_average_after_collection": load_average,
                        "python": subprocess.check_output(
                            [str(python), "-c", "import platform; print(platform.python_version())"],
                            text=True).strip(),
                        "compiler_version": subprocess.check_output(
                            [str(COMPILER), "--version"], text=True).strip(),
                        "compiler_sha256": sha256(COMPILER),
                        "numpy": environment_probe["numpy"],
                        "numba": environment_probe["numba"],
                        "llvmlite": environment_probe["llvmlite"],
                        "native_backend_configuration": environment_probe,
                        "native_backend_probe_stderr": probe.stderr,
                        "numba_requested_threads": 18, "fastmath": False},
        "package_build": {"command": "faber build target/numba-particles/faber-build --target rust",
                          "binary": str(PACKAGE_BINARY.relative_to(ROOT)),
                          "binary_sha256": sha256(PACKAGE_BINARY),
                          "generated_rust_sha256": sha256(PACKAGE_STAGE / "target/faber/src/main.rs"),
                          "generated_manifest_sha256": sha256(PACKAGE_STAGE / "target/faber/Cargo.toml"),
                          "cargo_lock_sha256": sha256(PACKAGE_STAGE / "target/faber/Cargo.lock")},
        "source_sha256": {str(path.relative_to(HERE)): sha256(path)
                          for path in SOURCE_FILES},
        "compiler_source_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_worktree_status": worktree_status,
        "source_dirty": bool(worktree_status.strip()),
        "checks": {"oracle_competitor_agreement": "PASS" if not failures else "FAIL",
                   "deliberately_wrong_wall_count_rejected": all(
                       row.get("deliberate_corruption_rejected", False) for row in rows),
                   "measurement_samples_valid": all(
                       row.get("measurement_valid", False) for row in rows),
                   "numeric_contract": {"wall_counts": "exact",
                                        "sample_steps_abs": 1,
                                        "sample_position_abs": 5e-4,
                                        "max_energy_drift_abs": 1e-4,
                                        "total_steps_relative": 1e-6}},
        "failures": failures,
        "limitations": [
            "This receipt measures only the deterministic 256-particle fixture.",
            "Faber uses the generated Rust host executable; the smoke measurement is exploratory, not a tuned CPU/GPU performance claim.",
            "Numba process wall includes startup and JIT warmup; the warmed kernel timer is stored separately.",
            "No medium/large performance claim or quiet-window result is made.",
            "Faber's default kernel tier may contract FMA; the independent binary64 oracle uses declared tolerances."],
        "samples": rows,
    }


def write_report(receipt_path: Path, report_path: Path) -> None:
    record = json.loads(receipt_path.read_text())
    rows = record["samples"]
    baseline_times = [row["baseline"]["kernel_s"] for row in rows
                      if row.get("baseline", {}).get("checked")]
    faber_times = [row["faber"]["process_wall_s"] for row in rows
                   if row.get("faber", {}).get("checked")]
    baseline_wall = [row["baseline"]["process_wall_s"] for row in rows
                     if row.get("baseline", {}).get("checked")]
    lines = [
        "# Orbit scenario report", "", f"**Receipt status:** {record['status']}.",
        f"**Captured:** {record['created_utc']}.",
        f"**Receipt:** `{receipt_path.relative_to(ROOT) if receipt_path.is_relative_to(ROOT) else receipt_path}`.", "",
        "## Smoke measurements", "",
        "All rows are fresh processes on the 256-particle fixture. Faber uses its generated Rust",
        "host executable; timings are exploratory smoke evidence, not a tuned CPU/GPU speed claim.",
        "Numba `kernel_s` follows one warmup call; process wall also includes startup and JIT.", "",
        "| Run | Numba warmed kernel (s) | Numba process wall (s) | Faber generated Rust executable (s) | Checks |",
        "| ---: | ---: | ---: | ---: | :---: |",
    ]
    for row in rows:
        n = row.get("baseline", {})
        f = row.get("faber", {})
        verdict = "PASS" if n.get("checked") and f.get("checked") and row.get("measurement_valid") else "FAIL"
        lines.append(f"| {row['repetition']} | {n.get('kernel_s', '—')} | "
                     f"{n.get('process_wall_s', '—')} | {f.get('process_wall_s', '—')} | {verdict} |")
    if baseline_times and faber_times and baseline_wall:
        lines.extend(["", f"Median Numba warmed kernel: **{statistics.median(baseline_times):.6f} s**; "
                      f"median Numba process wall: **{statistics.median(baseline_wall):.3f} s**; "
                      f"median Faber generated Rust process wall: **{statistics.median(faber_times):.3f} s**."])
    environment = record["environment"]
    package_build = record["package_build"]
    lines.extend(["", "## Build and environment", "",
                  f"- Source revision: `{record['compiler_source_revision']}`; source worktree dirty: `{record['source_dirty']}`.",
                  f"- Compiler: `{environment['compiler_version']}`; SHA-256 `{environment['compiler_sha256']}`.",
                  f"- Faber Rust executable: `{package_build['binary']}`; SHA-256 `{package_build['binary_sha256']}`.",
                  f"- Rust: `{environment['rustc_version']}`; Cargo: `{environment['cargo_version']}`.",
                  f"- Host: `{environment['platform']}` ({environment['machine']}); power `{environment['power_source_at_start']}`.",
                  f"- Python `{environment['python']}`, NumPy `{environment['numpy']}`, Numba `{environment['numba']}`, llvmlite `{environment['llvmlite']}`.",
                  f"- Numba threading layer `{environment['native_backend_configuration']['numba_threading_layer']}`, "
                  f"{environment['numba_requested_threads']} requested workers; `fastmath={environment['fastmath']}`.",
                  f"- Starting load average: `{environment['starting_load_average']}`.", "",
                  "## Correctness and failures", "",
                  f"Oracle agreement: **{record['checks']['oracle_competitor_agreement']}**; "
                  f"deliberately wrong wall-count rejection: **{record['checks']['deliberately_wrong_wall_count_rejected']}**; "
                  f"invalid measurement rejection: **{record['checks']['measurement_samples_valid']}**."])
    if record["failures"]:
        lines.extend(["", "Failures recorded:"])
        for failure in record["failures"]:
            lines.append(f"- Run {failure['repetition']} ({failure['competitor']}): `{failure['error']}`")
    else:
        lines.extend(["", "No run failures."])
    lines.extend(["", "The JSON receipt stores raw stdout/stderr for every sample, source and generated",
                  "artifact hashes, the oracle's complete summary and sample expectations, native",
                  "backend configuration, power/load metadata, any failures and numerical tolerances.", "",
                  "## Limitations", ""])
    for item in record["limitations"]:
        lines.append(f"- {item}")
    lines.append("")
    report_path.write_text("\n".join(lines))



def _host_core_counts() -> dict:
    counts = {"logical": os.cpu_count()}
    if platform.system() == "Darwin":
        for key, sysctl_key in (("performance", "hw.perflevel0.logicalcpu"),
                                ("efficiency", "hw.perflevel1.logicalcpu")):
            result = subprocess.run(["sysctl", "-n", sysctl_key], text=True,
                                    capture_output=True)
            if result.returncode == 0:
                try:
                    counts[key] = int(result.stdout.strip())
                except ValueError:
                    pass
    return counts


def _load_average() -> list[float] | None:
    try:
        return list(os.getloadavg())
    except (AttributeError, OSError):
        return None


def _baseline_probe(python: Path) -> dict:
    probe = subprocess.run([str(python), str(HERE / "baseline/environment.py")],
                           cwd=ROOT, text=True, capture_output=True, check=True,
                           env={**os.environ, "NUMBA_NUM_THREADS": "18"})
    result = json.loads(probe.stdout)
    result["stderr"] = probe.stderr
    return result


def _device_stats(binary: Path, name: str, device: str, threads: int | None,
                  parameters: list[str], stats_path: Path) -> dict:
    command = [str(binary), "run", "--device", device]
    if threads is not None:
        command += ["--threads", str(threads)]
    command += ["--stats-file", str(stats_path), "faber", "--", *parameters]
    try:
        proc = subprocess.run(command, cwd=HERE, text=True, capture_output=True,
                                timeout=900)
        record = {"variant": name, "command": command, "returncode": proc.returncode,
                  "stdout": proc.stdout, "stderr": proc.stderr, "timed": False}
        if proc.returncode != 0:
            record["incomplete"] = f"{name}: run-device exited {proc.returncode}"
            return record
        if not stats_path.is_file():
            record["incomplete"] = f"{name}: --stats-file produced no file"
            return record
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        device_record = stats.get("device", {})
        runtime = device_record.get("runtime") or {}
        launches_key = "cpu_launch_count" if device == "cpu" else "gpu_launch_count"
        record.update({"device_busy_ns": device_record.get("gpu_busy_ns", 0),
                       "device_busy_s": device_record.get("gpu_busy_ns", 0) / 1e9,
                       "device_execution_ns": device_record.get("execution_ns", 0),
                       "device_execution_s": device_record.get("execution_ns", 0) / 1e9,
                       "launch_count": runtime.get(launches_key, 0),
                       "total_launch_count": runtime.get("launch_count", 0),
                       "stats": stats})
        return record
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        return {"variant": name, "command": command, "timed": False,
                "incomplete": f"{name}: {error}"}
    finally:
        stats_path.unlink(missing_ok=True)


def measure(size: str, repetitions: int) -> Path:
    if size not in ("smoke", "medium", "large"):
        raise ValueError(f"unknown size {size!r}")
    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    binary = Path(os.environ.get("FABER_BIN", COMPILER))
    if not binary.is_absolute():
        binary = ROOT / binary
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    receipt_path = HERE / "receipts" / f"perf-{size}-{timestamp}.jsonl"
    metadata_path = receipt_path.with_suffix(".meta.json")
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    variants = ("faber-rust", "faber-metal", "faber-cpu-t4", "faber-cpu-t8", "faber-cpu-t18")
    power_before = power_source()
    commands = {}
    metadata = {
        "schema_version": 1, "scenario": "numba-particles", "size": size,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "repository_commit": subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                      cwd=ROOT, text=True).strip(),
        "compiler_binary": str(binary), "compiler_sha256": sha256(binary) if binary.is_file() else None,
        **_compiler_identity(binary),
        "compiler_build_command": os.environ.get(
            "FABER_MEASURE_BUILD_COMMAND", "cargo build -p faber --features hir-rust"),
        "manifest_sha256": sha256(HERE / "case.toml"),
        "starting_load_average": _load_average(), "power_source_at_start": power_before,
        "host_core_counts": _host_core_counts(),
    }
    json_rows = []
    perf_runs = {}
    for name in variants:
        temporary_jsonl = OUT / f"perf-{size}-{name}-{timestamp}.jsonl"
        command = [str(binary), "perf", str(HERE.relative_to(ROOT)), "--size", size,
                   "--reps", str(repetitions), "--variant", name, "--json",
                   str(temporary_jsonl)]
        commands[name] = shlex.join(command)
        proc = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
        perf_runs[name] = {"returncode": proc.returncode, "stdout": proc.stdout,
                           "stderr": proc.stderr}
        if temporary_jsonl.is_file():
            for line in temporary_jsonl.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    json_rows.append(json.loads(line))
            temporary_jsonl.unlink()
        if proc.returncode != 0:
            json_rows.append({"scenario": "numba-particles", "variant": name, "size": size,
                              "samples_seconds": [], "ratio_to_baseline": None,
                              "check": "incomplete", "error": proc.stderr.strip() or proc.stdout.strip()})
    receipt_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in json_rows),
                            encoding="utf-8")
    metadata.update({"commands": commands, "perf_runs": perf_runs,
                     "returncode": 0 if all(run["returncode"] == 0 for run in perf_runs.values()) else 1,
                     "power_source_after_perf": power_source()})
    python = OUT / "venv/bin/python"
    if python.is_file():
        try:
            metadata["baseline_environment_probe"] = _baseline_probe(python)
        except (OSError, subprocess.SubprocessError, ValueError) as error:
            metadata["baseline_environment_probe_error"] = str(error)
    else:
        metadata["baseline_environment_probe_error"] = f"missing pinned environment: {python}"
    parameters = {"smoke": ["256", "1", "0"], "medium": ["65536", "1", "0"],
                  "large": ["1048576", "1", "0"]}[size]
    stats = {}
    for name, device, threads in (("faber-metal", "metal", None),
                                  ("faber-cpu-t4", "cpu", 4),
                                  ("faber-cpu-t8", "cpu", 8),
                                  ("faber-cpu-t18", "cpu", 18)):
        stats[name] = _device_stats(binary, name, device, threads, parameters,
                                    OUT / f"{name}-{timestamp}-stats.json")
    metadata["untimed_device_stats"] = stats
    metadata["measurement_boundary"] = (
        "Process wall includes faber run compilation and Numba JIT/warm-up; device time comes from the separate stats-file run.")
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for name, result in perf_runs.items():
        if result["stdout"]:
            print(result["stdout"], end="")
        if result["returncode"]:
            print(f"INCOMPLETE {name}: {result['stderr'].strip()}", file=sys.stderr)
    print(f"JSONL receipt: {receipt_path.relative_to(ROOT)}")
    print(f"metadata: {metadata_path.relative_to(ROOT)}")
    return receipt_path


def context() -> Path:
    binary_text = os.environ.get("FABER_INTERP")
    if not binary_text:
        raise SystemExit("context requires FABER_INTERP (faber built with --features interpreter)")
    binary = Path(binary_text)
    if not binary.is_file():
        raise SystemExit(f"FABER_INTERP is not a file: {binary}")
    command = [str(binary), "run", "--device", "interpreter", str(HERE / "faber"),
               "--", "256", "1", "0"]
    stdout, stderr, elapsed = run(command, timeout=900)
    actual = parse_faber(stdout)
    flips = check(actual, solve(256, 0), "interpreter context")
    record = {"scenario": "numba-particles", "label": "interpreter context, not a performance number",
              "particles": 256, "command": command, "elapsed_seconds_not_a_performance_number": elapsed,
              "stdout": stdout, "stderr": stderr, "check": "PASS", "flip_notes": flips,
              "created_utc": datetime.now(timezone.utc).isoformat()}
    destination = HERE / "receipts" / "context-interpreter.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"interpreter context checked; receipt: {destination.relative_to(ROOT)}")
    return destination


def _percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    index = (len(ordered) - 1) * p
    lower, upper = int(index), min(int(index) + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def _incomplete_reason(variant: str, metadata: dict, row: dict) -> str:
    """Pull the recorded refusal or check-failure line for a non-pass perf row."""
    stderr = (metadata.get("perf_runs", {}).get(variant, {}) or {}).get("stderr", "") or ""
    for marker in ("ValueError: ", "message: ", "error["):
        index = stderr.rfind(marker)
        if index >= 0:
            return stderr[index:].splitlines()[0].strip()
    error = (row.get("error") or "").strip()
    return error.splitlines()[-1] if error else "no recorded reason"


def generate_report() -> Path:
    lines = ["# Fusion orbit integration performance report", "",
             "Ratios are evidence, never gates. Process wall includes `faber run` compilation and Numba JIT/warm-up; device time is from the separate untimed `--stats-file` run.", "",
             "| Size | Variant | Median wall (s) | p10 (s) | p90 (s) | Ratio to Numba | Check | Device time (s) | Launches |",
             "| --- | --- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |"]
    found = False
    named = []
    for path in sorted((HERE / "receipts").glob("perf-*.jsonl")):
        if path.name.startswith("perf-" ) is False:
            continue
        size = path.name.split("-", 2)[1]
        metadata_path = path.with_suffix(".meta.json")
        metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
        stats = metadata.get("untimed_device_stats", {})
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            samples = [float(value) for value in row.get("samples_seconds", [])]
            found = True
            variant = row.get("variant", "unknown")
            if row.get("check", "missing") != "pass" and \
                    not any(entry[0] == size and entry[1] == variant for entry in named):
                named.append((size, variant, row.get("check", "missing"),
                              _incomplete_reason(variant, metadata, row)))
            device = stats.get(variant, {})
            busy = (device.get("device_execution_s", device.get("device_busy_s", "—"))
                    if variant.startswith("faber-cpu-") else device.get("device_busy_s", "—"))
            launches = device.get("launch_count", "—")
            if samples:
                timing = (f"{statistics.median(samples):.6f} | {_percentile(samples, .1):.6f} | "
                          f"{_percentile(samples, .9):.6f} | {row.get('ratio_to_baseline', '—')}")
            else:
                timing = "— | — | — | —"
            lines.append(f"| {size} | {variant} | {timing} | {row.get('check', 'missing')} | "
                         f"{busy} | {launches} |")
    if not found:
        lines.append("| — | — | — | — | — | — | pending | — | — |")
    context_path = HERE / "receipts" / "context-interpreter.json"
    context_record = json.loads(context_path.read_text()) if context_path.is_file() else None
    context_check = context_record["check"] if context_record else "not recorded"
    lines.append(
        f"| context | interpreter context, not a performance number | — | — | — | — | "
        f"{context_check} | not measured | — |"
    )
    if context_record:
        row = context_record
        flips = row.get("flip_notes") or []
        flip_text = "; ".join(flips) if flips else "no step-boundary flips reported"
        lines.extend(["", "## Interpreter context (not a performance number)", "",
                      f"{row['label']}; correctness: {row['check']}; 256 particles; {flip_text}."])
    else:
        lines.extend(["", "## Interpreter context (not a performance number)", "",
                      "Not recorded; run `scenario.py context` with FABER_INTERP set."])
    lines.extend(["", "## Step-boundary flips", "",
                  "The checker accepts a one-step boundary flip on a sampled particle by comparing that",
                  "sample's state at its own step count; every accepted flip is named in the receipt.",
                  "Perf receipts record no flip unless the check command reported one."])
    lines.extend(["", "## Named incomplete results", "",
                  "A non-pass row above is a named incomplete result, never a pass; each needs its own",
                  "follow-up before the affected variant counts as measured.", ""])
    for size, variant, check, reason in named:
        lines.append(f"- {size} `{variant}` ({check}): {reason}")
    if not named:
        lines.append("- none recorded")
    lines.extend(["", "No ratio is a pass/fail gate.", ""])
    destination = HERE / "REPORT.md"
    destination.write_text("\n".join(lines), encoding="utf-8")
    print(f"report written: {destination.relative_to(ROOT)}")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify", "measure", "context", "report"))
    parser.add_argument("--size", choices=("smoke", "medium", "large"), default="smoke")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--receipt", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    receipt_path = args.receipt or HERE / "receipts" / "verification.json"
    if args.command == "report":
        generate_report()
        return
    if args.command == "context":
        context()
        return
    if args.command == "measure":
        if args.reps < 1:
            parser.error("--reps must be positive")
        measure(args.size, args.reps)
        return
    if args.reps < 1:
        parser.error("--reps must be positive")
    record = collect(args.reps)
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    status = record["status"]
    print(f"{status}: {args.reps} Numba/Faber smoke pairs; "
          "independent oracle and deliberate bad-result test")
    print(f"receipt: {receipt_path}")
    for row in record["samples"]:
        n = row["baseline"]
        f = row["faber"]
        print(f"run {row['repetition']}: Numba kernel {n.get('kernel_s', float('nan')):.6f}s, "
              f"Numba process {n.get('process_wall_s', float('nan')):.3f}s, "
              f"Faber Rust process {f.get('process_wall_s', float('nan')):.3f}s")
    if record["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
