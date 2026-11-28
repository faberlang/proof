#!/usr/bin/env python3
"""Bridge the q1D scenario's Numba state and Faber trace to `faber perf`."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "baseline"))

import numpy as np  # noqa: E402
import nozzle_q1d as nq  # noqa: E402
from checker import check_numba_result, check_trace  # noqa: E402
from run import compare_profiles  # noqa: E402


def arguments(input_path: Path) -> tuple[Path, int]:
    fields = input_path.read_text(encoding="utf-8").split()
    if len(fields) != 3 or fields[1] != "--segment-steps":
        raise ValueError("input must contain CASE --segment-steps COUNT")
    fixture = (HERE / fields[0]).resolve()
    if HERE not in fixture.parents:
        raise ValueError("case path escapes the scenario directory")
    steps = int(fields[2])
    if steps < 1:
        raise ValueError("segment step count must be positive")
    return fixture, steps


def norm_for(fixture: Path):
    case = nq.load_case(str(fixture))
    return nq.prepare_case(str(fixture), cells=nq.selected_cells(case))


def write_baseline(input_path: Path, output_path: Path) -> None:
    fixture, steps = arguments(input_path)
    norm = norm_for(fixture)
    if steps:
        nq.advance_case_numba(norm, 1)  # compile the baseline outside its solve
    result = nq.advance_case_numba(norm, steps)
    check_numba_result(result, norm.gamma, steps)
    output_path.write_text(
        json.dumps({
            "accepted_steps": int(result[1]),
            "rejected_attempts": int(result[2]),
            "reached_time": float(result[3]),
            "failure": int(result[-1]),
            "state": np.asarray(result[0]).tolist(),
            "step_times_over_t0": np.asarray(result[13][:steps]).tolist(),
            "step_dt_over_t0": np.asarray(result[14][:steps]).tolist(),
            "diagnostics": {
                "time_over_t0": np.asarray(result[9][:int(result[8])]).tolist(),
                "residual_normalized": np.asarray(result[10][:int(result[8])]).tolist(),
                "exit_mass_flow_normalized": np.asarray(result[11][:int(result[8])]).tolist(),
                "thrust_normalized": np.asarray(result[12][:int(result[8])]).tolist(),
            },
            "geometry_cell_center_m": norm.source_geometry.cell_center.tolist(),
            "geometry_cell_volume_m3": norm.source_geometry.cell_volume.tolist(),
        }) + "\n",
        encoding="utf-8",
    )


def read_baseline(path: Path, norm, steps: int):
    value = json.loads(path.read_text(encoding="utf-8"))
    result = (
        np.asarray(value["state"], dtype=np.float64),
        int(value["accepted_steps"]),
        int(value["rejected_attempts"]),
        float(value["reached_time"]),
        int(value["failure"]),
    )
    check_numba_result(result, norm.gamma, steps)
    return result


def check_output(output_path: Path, reference_path: Path, input_path: Path) -> None:
    fixture, steps = arguments(input_path)
    norm = norm_for(fixture)
    baseline = json.loads(reference_path.read_text(encoding="utf-8"))
    if not isinstance(baseline.get("state"), list):
        raise ValueError("baseline output has no complete state")
    check_numba_result((np.asarray(baseline["state"]), baseline["accepted_steps"],
                        baseline["rejected_attempts"], baseline["reached_time"],
                        *[0] * 9, baseline["failure"]), norm.gamma, steps)
    text = output_path.read_text(encoding="utf-8")
    candidate = json.loads(text) if text.lstrip().startswith("{") else None
    if candidate is not None:
        check_numba_result((np.asarray(candidate["state"]), candidate["accepted_steps"],
                            candidate["rejected_attempts"], candidate["reached_time"],
                            *[0] * 9, candidate["failure"]), norm.gamma, steps)
    else:
        check_trace(text, norm.cells, steps)
        check_agreement(text, baseline, norm, steps)


def check_agreement(text: str, baseline: dict, norm, steps: int) -> dict:
    """Compare every shared geometry, accepted step, and equal-time diagnostic."""
    import csv
    from struct import pack

    rows = list(csv.reader(text.splitlines()))
    geometry = [row for row in rows if row and row[0] == "geometry" and row[1] != "cell"]
    if len(geometry) != norm.cells:
        raise ValueError("Faber geometry coverage differs from the selected mesh")
    geom_x = [float(row[2]) for row in geometry]
    geom_v = [float(row[3]) for row in geometry]
    for actual, expected in zip(geom_x, baseline["geometry_cell_center_m"], strict=True):
        if pack("!d", actual) != pack("!d", expected):
            raise ValueError("Faber and Numba cell-center geometry is not bit-exact")
    for actual, expected in zip(geom_v, baseline["geometry_cell_volume_m3"], strict=True):
        if pack("!d", actual) != pack("!d", expected):
            raise ValueError("Faber and Numba cell-volume geometry is not bit-exact")

    histories = [row for row in rows if row and row[0] == "time_history" and row[1] != "accepted_step"]
    base_times = baseline["step_times_over_t0"]
    base_dts = baseline["step_dt_over_t0"]
    if len(histories) != steps or len(base_times) != steps or len(base_dts) != steps:
        raise ValueError("per-step history is incomplete")
    max_step_clock_rel = max_dt_rel = 0.0
    for row, base_time, base_dt in zip(histories, base_times, base_dts, strict=True):
        time_rel = abs(float(row[3]) - base_time) / max(abs(float(row[3])), abs(base_time), 1e-30)
        dt_rel = abs(float(row[5]) - base_dt) / max(abs(float(row[5])), abs(base_dt), 1e-30)
        max_step_clock_rel = max(max_step_clock_rel, time_rel)
        max_dt_rel = max(max_dt_rel, dt_rel)
        if dt_rel > 3e-3:
            raise ValueError(f"Faber/Numba per-step dt exceeds relative bound: {dt_rel:.3g}")

    faber_diag = [row for row in rows if row and row[0] == "diagnostic" and row[1] != "time_s"]
    diag = baseline["diagnostics"]
    if len(faber_diag) != len(diag["time_over_t0"]):
        raise ValueError("Faber and Numba diagnostic event counts differ")
    max_diag_rel = {"residual": 0.0, "mass_flow": 0.0, "thrust": 0.0}
    for row, time, residual, mass, thrust in zip(
        faber_diag, diag["time_over_t0"], diag["residual_normalized"],
        diag["exit_mass_flow_normalized"], diag["thrust_normalized"], strict=True,
    ):
        actual_time = float(row[2])
        time_rel = abs(actual_time - time) / max(abs(actual_time), abs(time), 1e-30)
        if time_rel > 3e-5:
            raise ValueError(f"diagnostic event times differ by {time_rel:.3g} relative")
        for name, actual, expected in (
            ("residual", float(row[3]), residual),
            ("mass_flow", float(row[4]), mass * norm.scales.mass_flow_kg_s),
            ("thrust", float(row[5]), thrust * norm.scales.thrust_N),
        ):
            relative = abs(actual - expected) / max(abs(actual), abs(expected), 1e-12)
            max_diag_rel[name] = max(max_diag_rel[name], relative)
            if relative > 3e-3:
                raise ValueError(f"diagnostic {name} differs by {relative:.3g} relative")
    state_rms = compare_profiles(text, norm, (np.asarray(baseline["state"]),))
    return {"geometry": "bit-exact", "accepted_steps": steps,
            "state_relative_rms": state_rms,
            "step_clock_max_relative_observation": max_step_clock_rel,
            "dt_max_relative_error": max_dt_rel,
            "diagnostic_equal_event_time_max_relative_error": max_diag_rel,
            "bounds": {"event_time_relative": 3e-5, "dt_relative": 3e-3,
                       "diagnostic_relative": 3e-3}}


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    baseline = subparsers.add_parser("baseline")
    baseline.add_argument("input", type=Path)
    baseline.add_argument("output", type=Path)
    check = subparsers.add_parser("check")
    check.add_argument("output", type=Path)
    check.add_argument("reference", type=Path)
    check.add_argument("input", type=Path)
    check.add_argument("size_name")
    args = parser.parse_args()
    if args.command == "baseline":
        write_baseline(args.input, args.output)
    else:
        check_output(args.output, args.reference, args.input)


if __name__ == "__main__":
    main()
