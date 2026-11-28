#!/usr/bin/env python3
"""Scenario-local verification, exploratory measurement, and report writer."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
import tomllib
import shutil
from datetime import datetime, timezone
from pathlib import Path

import llvmlite
import numba
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "target/nozzle-flow"
FIXTURE = HERE / "fixtures/p89.json"
COMPILER = Path(os.environ.get("CARGO_TARGET_DIR", str(ROOT / "target"))) / "debug/faber"


def resolve_build_compiler(environment=None) -> Path:
    """Use this checkout's compiler unless the caller explicitly overrides it."""
    environment = os.environ if environment is None else environment
    return Path(environment.get("FABER_BIN", str(COMPILER)))


BUILD_COMPILER = resolve_build_compiler()
PACKAGE = HERE / "faber"

sys.path.insert(0, str(HERE / "baseline"))
import nozzle_q1d as nq  # noqa: E402
from checker import check_numba_result, check_state, check_trace, serialize_trace_rows  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def repo_relative_command(command: list[str]) -> list[str]:
    """Record a command with checkout paths relative to the repository root, so a
    receipt never names the host, user or workspace it ran in."""
    root = str(ROOT) + os.sep
    return [part.replace(root, "") for part in command]


def run_faber(route: str, steps: int, timeout: int = 300, fixture: Path = FIXTURE,
              threads: int = 1) -> tuple[str, float, str]:
    command = [str(COMPILER), "run", "--device", route]
    if route == "cpu":
        command.extend(["--threads", str(threads)])
    command.extend([str(PACKAGE), "--", str(fixture), "--segment-steps", str(steps)])
    start = time.perf_counter()
    process = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, timeout=timeout,
                             env={**os.environ, "XDG_CACHE_HOME": str(OUT / "cache")})
    elapsed = time.perf_counter() - start
    if process.returncode:
        raise RuntimeError(f"Faber exited {process.returncode}:\n{process.stderr}\n{process.stdout}")
    if "ENGINE001" in process.stderr or "ENGINE002" in process.stderr:
        raise RuntimeError("Faber route fell back to an interpreter")
    return process.stdout, elapsed, " ".join(repo_relative_command(command))


def baseline_result(steps: int, cells: int = 128):
    norm = nq.prepare_case(str(FIXTURE), cells=cells)
    # Compile the serial Numba specialization outside the measured solve.
    if steps:
        nq.advance_case_numba(norm, 1)
    start = time.perf_counter()
    result = nq.advance_case_numba(norm, steps)
    elapsed = time.perf_counter() - start
    summary = check_numba_result(result, norm.gamma, steps)
    return norm, result, summary, elapsed


def compare_profiles(trace: str, norm, result, tolerance: float = 3e-3) -> dict[str, float]:
    """Compare all conserved state cells to the f64 baseline at short smoke."""
    baseline = result[0]
    expected = np.vstack((
        baseline[0] * norm.scales.density_kg_m3,
        baseline[1] * norm.scales.density_kg_m3 * norm.scales.velocity_m_s,
        baseline[2] * norm.scales.pressure_Pa,
    ))
    actual = np.full_like(expected, np.nan)
    for row in csv.reader(trace.splitlines()):
        if len(row) >= 14 and row[0] == "profile" and row[1] == "end" and row[4] != "cell":
            cell = int(row[4])
            actual[:, cell] = [float(row[8]), float(row[9]), float(row[10])]
    if not np.isfinite(actual).all():
        raise ValueError("Faber end profile is incomplete or non-finite")
    relative_rms = np.sqrt(np.mean((actual - expected) ** 2, axis=1)) / np.maximum(
        np.sqrt(np.mean(expected ** 2, axis=1)), 1e-30
    )
    if np.any(relative_rms > tolerance):
        raise ValueError(f"Faber/Numba conserved-state RMS mismatch: {relative_rms.tolist()}")
    return {"rho_relative_rms": float(relative_rms[0]),
            "momentum_relative_rms": float(relative_rms[1]),
            "energy_relative_rms": float(relative_rms[2]),
            "tolerance": tolerance}


def verify(steps: int, route: str, write_receipt: bool = True, cells: int = 128) -> dict:
    if not COMPILER.is_file():
        raise SystemExit("missing target/debug/faber; first run cargo build -p faber")
    check_out = subprocess.run([str(COMPILER), "check", str(PACKAGE)], cwd=ROOT,
                               text=True, capture_output=True, timeout=300)
    if check_out.returncode:
        raise RuntimeError(check_out.stdout + check_out.stderr)
    fixture = study_fixture(cells)
    norm, baseline, baseline_summary, numba_seconds = baseline_result(steps, cells)
    check_state(baseline[0], norm.gamma)
    trace, faber_seconds, command = run_faber(route, steps, fixture=fixture)
    faber_summary = check_trace(trace, cells, steps)
    agreement = compare_profiles(trace, norm, baseline)

    # A deliberately corrupted physical state must be rejected by the same
    # independent checker used above; this is a negative control, not a mock.
    wrong = baseline[0].copy()
    wrong[0, 0] = -abs(wrong[0, 0])
    try:
        check_state(wrong, norm.gamma)
    except ValueError:
        corruption_rejected = True
    else:
        raise AssertionError("independent checker accepted negative-density corruption")
    corrupted_rows = []
    corrupted_profile = False
    for row in csv.reader(trace.splitlines()):
        if len(row) >= 14 and row[0] == "profile" and row[1] == "end" and row[4] != "cell" and not corrupted_profile:
            row[8] = str(-abs(float(row[8])))
            corrupted_profile = True
        corrupted_rows.append(row)
    try:
        check_trace(serialize_trace_rows(corrupted_rows), cells, steps)
    except ValueError as error:
        if "nonphysical end state" not in str(error):
            raise AssertionError(f"trace corruption was rejected for the wrong reason: {error}") from error
        faber_trace_corruption_rejected = True
    else:
        raise AssertionError("independent trace checker accepted negative-density corruption")

    files = [FIXTURE, PACKAGE / "faber.toml", *sorted((PACKAGE / "src").glob("*.fab")),
             HERE / "checker.py", HERE / "run.py", HERE / "case.toml",
             HERE / "baseline/nozzle_q1d.py", HERE / "baseline/requirements.txt",
             HERE / "baseline/requirements.lock", HERE / "baseline/.python-version",
             HERE / "baseline/setup.sh", HERE / "test_checker.py"]
    receipt = {
        "schema_version": 1,
        "scenario": "numba-nozzle-flow",
        "kind": "verified-smoke",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": command,
        "route": route,
        "cells": cells,
        "accepted_steps": steps,
        "input_sha256": sha256(FIXTURE),
        "run_input_sha256": sha256(fixture),
        "faber_stdout_sha256": hashlib.sha256(trace.encode()).hexdigest(),
        "compiler_sha256": sha256(COMPILER),
        "checkout_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                           text=True, check=True).stdout.strip(),
        "load_average_start": list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
        "failures": [],
        "source_sha256": {str(path.relative_to(HERE)): sha256(path) for path in files},
        "environment": {
            "python": platform.python_version(), "numpy": np.__version__,
            "numba": numba.__version__, "llvmlite": llvmlite.__version__,
            "platform": platform.platform(), "machine": platform.machine(),
            "processor": platform.processor(), "numba_threads": numba.get_num_threads(),
            "numba_fastmath": False, "numba_parallel": False,
        },
        "independent_oracle": {
            "checks": ["complete profile coverage", "finite values", "positive density/pressure/temperature",
                       "ideal-gas equation of state", "momentum/velocity identity",
                       "time increments", "independently integrated stock totals", "valid budgets"],
            "deliberately_wrong_negative_density_rejected": corruption_rejected,
            "deliberately_wrong_faber_trace_rejected": faber_trace_corruption_rejected,
        },
        "baseline_check": baseline_summary,
        "faber_check": faber_summary,
        "baseline_numba_solve_seconds_after_jit_warmup": numba_seconds,
        "faber_process_wall_seconds_including_compilation": faber_seconds,
        "agreement_f64_numba_vs_f32_faber": agreement,
        "measurement_status": "single correctness invocation; exploratory wall observations only, not a performance ratio",
        "dirty_worktree": bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                                               capture_output=True, text=True).stdout.strip()),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    if write_receipt:
        receipt_path = HERE / "receipts" / f"verification-{route}-{cells}-{steps}.json"
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
        receipt["receipt"] = str(receipt_path.relative_to(ROOT))
        print(f"PASS: {steps}-step Faber/{route} and serial Numba; physical oracle and corruption controls pass")
        print(receipt["receipt"])
    return receipt


def measure(steps: int, reps: int, route: str) -> dict:
    if reps < 1:
        raise ValueError("reps must be positive")
    # Each candidate process is a fresh complete invocation and is checked
    # outside its timed interval. Numba compilation is warmed before its solve
    # timer; Faber process wall includes front-end/device compilation and is
    # explicitly not compared as a warm-kernel ratio.
    norm = nq.prepare_case(str(FIXTURE), cells=128)
    nq.advance_case_numba(norm, 1)
    numba_samples = []
    numba_checks = []
    numba_output_sha256 = []
    for _ in range(reps):
        start = time.perf_counter()
        result = nq.advance_case_numba(norm, steps)
        numba_samples.append(time.perf_counter() - start)
        numba_checks.append(check_numba_result(result, norm.gamma, steps))
        numba_output_sha256.append(hashlib.sha256(np.asarray(result[0]).tobytes()).hexdigest())

    faber_samples = []
    faber_checks = []
    faber_output_sha256 = []
    for _ in range(reps):
        trace, elapsed, command = run_faber(route, steps)
        faber_checks.append(check_trace(trace, 128, steps))
        faber_samples.append(elapsed)
        faber_output_sha256.append(hashlib.sha256(trace.encode()).hexdigest())
    receipt = {
        "schema_version": 1, "scenario": "numba-nozzle-flow", "kind": "exploratory-measurement",
        "created_utc": datetime.now(timezone.utc).isoformat(), "cells": 128, "steps": steps,
        "repetitions": reps, "route": route, "faber_command": command,
        "numba_serial_warm_solve_seconds": numba_samples,
        "numba_sample_checks": numba_checks,
        "numba_sample_state_sha256": numba_output_sha256,
        "numba_median_seconds": statistics.median(numba_samples),
        "faber_fresh_process_wall_seconds": faber_samples,
        "faber_sample_checks": faber_checks,
        "faber_sample_stdout_sha256": faber_output_sha256,
        "faber_median_seconds": statistics.median(faber_samples),
        "boundary_warning": "not a valid warm ratio: Faber process wall includes compile/startup; Numba solves are in-process after JIT warm-up",
        "failures": [],
        "checkout_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                           text=True, check=True).stdout.strip(),
        "input_sha256": sha256(FIXTURE), "compiler_sha256": sha256(COMPILER),
        "source_sha256": {str(path.relative_to(HERE)): sha256(path) for path in
                          (HERE / "case.toml", HERE / "run.py", HERE / "checker.py",
                           HERE / "baseline/nozzle_q1d.py", HERE / "baseline/requirements.lock",
                           HERE / "baseline/requirements.txt", HERE / "baseline/setup.sh",
                           HERE / "baseline/.python-version", HERE / "test_checker.py",
                           PACKAGE / "faber.toml", PACKAGE / "src/main.fab")},
        "load_average_start": list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
        "power_state": "not independently sampled",
        "python": platform.python_version(), "numpy": np.__version__, "numba": numba.__version__,
        "llvmlite": llvmlite.__version__, "platform": platform.platform(),
        "machine": platform.machine(), "processor": platform.processor(),
        "numba_threads": numba.get_num_threads(), "numba_parallel": False, "numba_fastmath": False,
    }
    path = HERE / "receipts" / f"exploratory-{route}-{steps}.json"
    path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))
    print(f"receipt: {path.relative_to(ROOT)}")
    return receipt


def build_study_variant(route: str, threads: int | None) -> tuple[Path, list[str]]:
    """Build an optimized Rust executable with a fixed device route."""
    name = route if threads is None else f"{route}-{threads}"
    package = OUT / "study-packages" / name
    if package.exists():
        shutil.rmtree(package)
    shutil.copytree(PACKAGE, package)
    manifest = package / "faber.toml"
    text = manifest.read_text(encoding="utf-8")
    text += f'\n[device]\ndevice = "{route}"\n'
    if threads is not None:
        text += f"threads = {threads}\n"
    manifest.write_text(text, encoding="utf-8")
    command = [str(BUILD_COMPILER), "build", str(package), "--target", "rust", "--release"]
    env = {**os.environ, "CARGO_TARGET_DIR": str(OUT / "rust-target")}
    built = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, env=env, timeout=900)
    if built.returncode:
        raise RuntimeError(f"Rust release build failed for {name}:\n{built.stdout}\n{built.stderr}")
    generated = tomllib.loads((package / "target/faber/Cargo.toml").read_text(encoding="utf-8"))
    binary = package / "target/release" / generated["package"]["name"]
    if not binary.is_file():
        raise RuntimeError(f"release build did not create {binary}")
    return binary, command


def study_fixture(cells: int) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    case = json.loads(FIXTURE.read_text(encoding="utf-8"))
    level = "coarse" if cells == 64 else "medium"
    case["mesh"]["selected_level"] = level
    path = OUT / f"p89-{level}.json"
    path.write_text(json.dumps(case, indent=2) + "\n", encoding="utf-8")
    return path


def result_record(result, norm, steps: int) -> dict:
    count = int(result[8])
    return {
        "state": np.asarray(result[0]).tolist(), "accepted_steps": int(result[1]),
        "rejected_attempts": int(result[2]), "reached_time": float(result[3]),
        "failure": int(result[-1]),
        "step_times_over_t0": np.asarray(result[13][:steps]).tolist(),
        "step_dt_over_t0": np.asarray(result[14][:steps]).tolist(),
        "diagnostics": {
            "time_over_t0": np.asarray(result[9][:count]).tolist(),
            "residual_normalized": np.asarray(result[10][:count]).tolist(),
            "exit_mass_flow_normalized": np.asarray(result[11][:count]).tolist(),
            "thrust_normalized": np.asarray(result[12][:count]).tolist(),
        },
        "geometry_cell_center_m": norm.source_geometry.cell_center.tolist(),
        "geometry_cell_volume_m3": norm.source_geometry.cell_volume.tolist(),
    }


def run_study(repetitions: int = 2, backend: str = "rust") -> None:
    """Time paired meshes/routes and fit fixed invocation plus per-step cost."""
    if repetitions < 2:
        raise ValueError("study requires at least two repetitions")
    if backend not in ("rust", "jit"):
        raise ValueError("backend must be rust or jit")
    if backend == "rust":
        targets = subprocess.run([str(BUILD_COMPILER), "targets"], capture_output=True,
                                 text=True, check=True).stdout
        rust_target = next((line for line in targets.splitlines() if line.startswith("rust ")), "")
        if "build=yes" not in rust_target:
            raise RuntimeError(
                "required rust --release target unavailable; no timing was collected "
                f"(reported capability: {rust_target or 'missing rust target entry'})"
            )
    from perf_adapter import check_agreement
    configurations = [("cpu", count) for count in (1, 2, 4)] + [("metal", None)]
    horizons = (4, 256, 1000)
    for cells in (64, 128):
        fixture = study_fixture(cells)
        norm = nq.prepare_case(str(fixture), cells=cells)
        nq.advance_case_numba(norm, 1)  # Exclude first-call JIT compilation.
        for route, threads in configurations:
            label = route if threads is None else f"cpu-{threads}"
            if backend == "rust":
                binary, build_command = build_study_variant(route, threads)
                compiler = BUILD_COMPILER
            else:
                binary = None
                build_command = [str(COMPILER), "run", "--device", route]
                if threads is not None:
                    build_command.extend(["--threads", str(threads)])
                compiler = COMPILER
            samples = {"numba": {}, "faber": {}}
            output_hashes = {"numba": {}, "faber": {}}
            for steps in horizons:
                samples["numba"][str(steps)] = []
                samples["faber"][str(steps)] = []
                output_hashes["numba"][str(steps)] = []
                output_hashes["faber"][str(steps)] = []
                for rep in range(repetitions):
                    reference_result = nq.advance_case_numba(norm, steps)
                    check_numba_result(reference_result, norm.gamma, steps)
                    baseline = result_record(reference_result, norm, steps)
                    order = ("numba", "faber") if (rep + steps) % 2 else ("faber", "numba")
                    for participant in order:
                        if participant == "numba":
                            start = time.perf_counter()
                            result = nq.advance_case_numba(norm, steps)
                            elapsed = time.perf_counter() - start
                            check_numba_result(result, norm.gamma, steps)
                            samples["numba"][str(steps)].append(elapsed)
                            output_hashes["numba"][str(steps)].append(
                                hashlib.sha256(np.asarray(result[0]).tobytes()).hexdigest())
                        else:
                            if backend == "rust":
                                command = [str(binary), str(fixture), "--segment-steps", str(steps)]
                            else:
                                command = [str(COMPILER), "run", "--device", route]
                                if threads is not None:
                                    command.extend(["--threads", str(threads)])
                                command.extend([str(PACKAGE), "--", str(fixture),
                                                "--segment-steps", str(steps)])
                            start = time.perf_counter()
                            process = subprocess.run(command, cwd=ROOT, text=True, capture_output=True,
                                                     timeout=600, env={**os.environ,
                                                     "XDG_CACHE_HOME": str(OUT / "cache")})
                            elapsed = time.perf_counter() - start
                            if process.returncode:
                                raise RuntimeError(f"{label} failed: {process.stderr}\n{process.stdout}")
                            try:
                                check_agreement(process.stdout, baseline, norm, steps)
                            except ValueError as error:
                                raise ValueError(
                                    f"{label} {cells}-cell {steps}-step trajectory failed agreement; "
                                    "sample excluded from timing fits: "
                                    f"{error}"
                                ) from error
                            samples["faber"][str(steps)].append(elapsed)
                            output_hashes["faber"][str(steps)].append(
                                hashlib.sha256(process.stdout.encode()).hexdigest())
            fit = {}
            for participant in ("numba", "faber"):
                medians = [statistics.median(samples[participant][str(step)]) for step in horizons]
                slope, intercept = np.polyfit(np.asarray(horizons, dtype=np.float64),
                                              np.asarray(medians, dtype=np.float64), 1)
                fit[participant] = {
                    "fixed_invocation_seconds": float(intercept),
                    "seconds_per_accepted_step": float(slope),
                    "step_microseconds": float(slope * 1e6),
                    "median_seconds_by_steps": dict(zip(map(str, horizons), medians, strict=True)),
                }
            receipt = {
                "schema_version": 1, "scenario": "numba-nozzle-flow", "kind": "paired-slope-study",
                "created_utc": datetime.now(timezone.utc).isoformat(), "route": route,
                "threads": threads, "device": route,
                "target": "rust" if backend == "rust" else "clif-jit",
                "build_profile": "release" if backend == "rust" else "jit",
                "cells": cells, "mesh_level": "coarse" if cells == 64 else "medium",
                "horizons_accepted_steps": list(horizons), "repetitions": repetitions,
                "samples_seconds": samples, "output_sha256": output_hashes, "fit": fit,
                "agreement": {"geometry": "bit-exact", "event_time_relative_bound": 3e-5,
                              "per_step_dt_relative_bound": 3e-3,
                              "diagnostic_relative_bound": 3e-3,
                              "all_sample_outputs_checked": True},
                "input_sha256": sha256(fixture), "canonical_input_sha256": sha256(FIXTURE),
                "source_sha256": {str(path.relative_to(HERE)): sha256(path) for path in
                    [PACKAGE / "faber.toml", *sorted((PACKAGE / "src").glob("*.fab")),
                     HERE / "baseline/nozzle_q1d.py", HERE / "checker.py", HERE / "perf_adapter.py"]},
                "compiler_sha256": sha256(compiler),
                "binary_sha256": sha256(binary) if binary is not None else None,
                "build_command": repo_relative_command(build_command), "checkout_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                    capture_output=True, text=True, check=True).stdout.strip(),
                "load_average_start": list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
                "power_state": subprocess.run(["pmset", "-g", "batt"], capture_output=True,
                    text=True).stdout.strip(),
                "environment": {"python": platform.python_version(), "numpy": np.__version__,
                    "numba": numba.__version__, "llvmlite": llvmlite.__version__,
                    "machine": platform.machine(), "platform": platform.platform(),
                    "numba_threads": numba.get_num_threads(), "numba_parallel": False,
                    "numba_fastmath": False},
                "measurement_boundary": ("fresh release Faber process wall" if backend == "rust" else
                    "fresh CLIF-JIT Faber compiler process wall; exploratory only") +
                    " (fixed intercept includes startup/report); warmed serial Numba solve call excludes process/JIT; compare fitted per-step slopes, not total-wall ratios",
                "failures": [],
            }
            path = HERE / "receipts" / f"{backend}-study-{receipt['mesh_level']}-{label}.json"
            path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
            print(f"{path.relative_to(ROOT)} {fit}")
    write_report()


def write_report() -> None:
    rows = []
    for path in sorted((HERE / "receipts").glob("*.json")):
        receipt = json.loads(path.read_text())
        rows.append((path, receipt))
    lines = ["# Nozzle-flow scenario report", "", "Receipts are immutable records; this report is generated from them.", "",
             "| Receipt | Kind | Route | Steps | Status |", "|---|---|---|---:|---|"]
    for path, receipt in rows:
        status = receipt.get("measurement_status")
        if status is None:
            status = "samples checked" if receipt.get("kind") == "exploratory-measurement" else "verified"
        lines.append(f"| `{path.name}` | {receipt.get('kind', 'unknown')} | {receipt.get('route', '—')} | "
                     f"{receipt.get('accepted_steps', receipt.get('steps', '—'))} | {status} |")
    for path, receipt in rows:
        if receipt.get("kind") == "exploratory-measurement":
            lines.extend(["", f"### `{path.name}` samples", "",
                          f"- Numba warmed solver samples (seconds): `{receipt['numba_serial_warm_solve_seconds']}`; "
                          f"median `{receipt['numba_median_seconds']:.9g}`.",
                          f"- Faber fresh-process wall samples (seconds): `{receipt['faber_fresh_process_wall_seconds']}`; "
                          f"median `{receipt['faber_median_seconds']:.9g}`.",
                          f"- Input SHA-256: `{receipt['input_sha256']}`; compiler SHA-256: `{receipt['compiler_sha256']}`.",
                          f"- Load average at start: `{receipt.get('load_average_start')}`; power: `{receipt.get('power_state')}`; failures: `{receipt.get('failures', [])}`.",
                          f"- Limitation: {receipt['boundary_warning']}"])
    study_rows = [receipt for _, receipt in rows if receipt.get("kind") == "paired-slope-study"]
    if study_rows:
        lines.extend(["", "## Paired slope study", "",
                      "Release Rust Faber process cost is line-fit as fixed invocation intercept + accepted-step slope. Numba uses a warmed in-process solve; its intercept therefore excludes process/JIT setup. Slopes are observations, not gates.",
                      "", "| Mesh | Target | Route | Threads | Steps | Fixed invocation (s) | Numba/step (µs) | Faber/step (µs) |",
                      "|---|---|---|---:|---|---:|---:|---:|"])
        for receipt in study_rows:
            lines.append(f"| {receipt['mesh_level']} ({receipt['cells']}) | {receipt['target']} | {receipt['device']} | "
                         f"{receipt['threads'] if receipt['threads'] is not None else '—'} | "
                         f"{receipt['horizons_accepted_steps']} | "
                         f"{receipt['fit']['faber']['fixed_invocation_seconds']:.6g} | "
                         f"{receipt['fit']['numba']['step_microseconds']:.6g} | "
                         f"{receipt['fit']['faber']['step_microseconds']:.6g} |")
    if not study_rows:
        lines.extend(["", "## Incomplete work", "",
                      "No paired-slope Rust-release study receipt exists yet. The required medium 1000-step agreement validation and the multi-backend study remain outstanding. Do not close the scenario until both are complete.", ""])
    lines.extend(["Reproduce the required Rust-release study with `target/nozzle-flow/venv/bin/python bench-gpu/numba-nozzle-flow/run.py study --backend rust --reps 2`; `--backend jit` is exploratory only. Regenerate this report with `.../run.py report`.",
                  "Receipts preserve successful samples, checks, source/compiler/binary identities, load and power context. Ratios are evidence, never gates.", ""])
    (HERE / "REPORT.md").write_text("\n".join(lines))
    print(f"wrote {HERE.relative_to(ROOT)}/REPORT.md")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    verify_parser = commands.add_parser("verify")
    verify_parser.add_argument("--steps", type=int, default=4)
    verify_parser.add_argument("--cells", type=int, choices=(64, 128), default=128)
    verify_parser.add_argument("--route", choices=("reference", "cpu", "metal"), default="cpu")
    measure_parser = commands.add_parser("measure")
    measure_parser.add_argument("--steps", type=int, default=4)
    measure_parser.add_argument("--reps", type=int, default=3)
    measure_parser.add_argument("--route", choices=("cpu",), default="cpu")
    study_parser = commands.add_parser("study")
    study_parser.add_argument("--reps", type=int, default=2)
    study_parser.add_argument("--backend", choices=("rust", "jit"), default="rust")
    commands.add_parser("report")
    args = parser.parse_args()
    if args.command == "verify":
        verify(args.steps, args.route, cells=args.cells)
    elif args.command == "measure":
        measure(args.steps, args.reps, args.route)
    elif args.command == "study":
        run_study(args.reps, args.backend)
    else:
        write_report()


if __name__ == "__main__":
    main()
