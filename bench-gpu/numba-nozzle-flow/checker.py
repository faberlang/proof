# Independent output checks for the q1D nozzle scenario.
# The checker validates the public CSV trace against thermodynamic identities,
# geometric positivity, clock monotonicity, and independently integrated stock
# totals. It does not import or call either implementation.
from __future__ import annotations

import csv
import math
from collections import defaultdict
from io import StringIO
from pathlib import Path

GAMMA = 1.4
RGAS = 287.05


def serialize_trace_rows(rows: list[list[str]]) -> str:
    """Serialize parsed trace rows as CSV records separated by real newlines."""
    output = StringIO()
    csv.writer(output, lineterminator="\n").writerows(rows)
    return output.getvalue()


def _finite(value: str, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label}: not a number: {value!r}") from error
    if not math.isfinite(number):
        raise ValueError(f"{label}: non-finite value {value!r}")
    return number


def _close(got: float, expected: float, *, rel: float = 2e-4, abs_tol: float = 1e-12, label: str) -> None:
    if abs(got - expected) > max(abs_tol, rel * max(abs(got), abs(expected))):
        raise ValueError(f"{label}: {got:.9g} does not match independent value {expected:.9g}")


def check_trace(text: str, cells: int, steps: int) -> dict[str, float | int | str]:
    """Validate a complete q1d_trace using physics/format invariants only."""
    rows: dict[str, list[list[str]]] = defaultdict(list)
    for row in csv.reader(text.splitlines()):
        if row and row[0] not in ("q1d_trace", "scope", "case", "mesh", "observable_basis"):
            rows[row[0]].append(row)
    if not text.startswith("q1d_trace,version,1\n"):
        raise ValueError("missing q1d_trace v1 header")
    if not rows["run"] or rows["run"][0][1:3] != ["termination", "segment_limit"]:
        raise ValueError("run did not end at the declared segment limit")
    run = rows["run"][0]
    run_fields = dict(zip(run[1::2], run[2::2]))
    if run_fields.get("accepted_steps") != str(steps) or run_fields.get("segment_accepted_steps") != str(steps):
        raise ValueError("accepted step count differs from the requested segment")
    if run_fields.get("issue", "") != "":
        raise ValueError(f"solver reports issue {run_fields['issue']!r}")

    histories = [row for row in rows["time_history"] if row[1] != "accepted_step"]
    if len(histories) != steps:
        raise ValueError(f"time history has {len(histories)} rows, expected {steps}")
    previous = 0.0
    for index, row in enumerate(histories, 1):
        if int(row[1]) != index:
            raise ValueError("time history step sequence is not contiguous")
        time_over_t0 = _finite(row[3], "time_over_t0")
        dt_over_t0 = _finite(row[5], "dt_over_t0")
        cfl = _finite(row[6], "cfl")
        retries = int(row[7])
        if time_over_t0 <= previous or dt_over_t0 <= 0.0 or cfl <= 0.0 or retries < 0:
            raise ValueError("invalid time step, CFL value, or retry count")
        _close(time_over_t0 - previous, dt_over_t0, rel=3e-5, abs_tol=1e-12,
               label=f"time increment at step {index}")
        previous = time_over_t0

    geometry: dict[int, tuple[float, float]] = {}
    last_x = -math.inf
    for row in rows["geometry"]:
        if row[1] == "cell":
            continue
        cell = int(row[1])
        x = _finite(row[2], "geometry x")
        volume = _finite(row[3], "cell volume")
        if x <= last_x or volume <= 0.0:
            raise ValueError("geometry is not strictly ordered with positive volumes")
        last_x = x
        geometry[cell] = (x, volume)
    if len(geometry) != cells or set(geometry) != set(range(cells)):
        raise ValueError("geometry row count/index set differs from the mesh")

    profiles: dict[str, dict[int, tuple[float, ...]]] = {"start": {}, "end": {}}
    for row in rows["profile"]:
        if row[1] == "endpoint":
            continue
        endpoint = row[1]
        if endpoint not in profiles:
            continue
        cell = int(row[4])
        volume = _finite(row[6], "profile cell volume")
        rho = _finite(row[8], "density")
        momentum = _finite(row[9], "momentum")
        energy = _finite(row[10], "total energy")
        velocity = _finite(row[11], "velocity")
        pressure = _finite(row[12], "pressure")
        temperature = _finite(row[13], "temperature")
        if rho <= 0.0 or volume <= 0.0 or pressure <= 0.0 or temperature <= 0.0:
            raise ValueError(f"nonphysical {endpoint} state at cell {cell}")
        expected_pressure = (GAMMA - 1.0) * (energy - 0.5 * momentum * momentum / rho)
        _close(pressure, expected_pressure, rel=4e-4, abs_tol=1e-5,
               label=f"equation of state at {endpoint} cell {cell}")
        _close(velocity, momentum / rho, rel=4e-4, abs_tol=1e-6,
               label=f"momentum/velocity identity at {endpoint} cell {cell}")
        _close(temperature, pressure / (rho * RGAS), rel=4e-4, abs_tol=1e-5,
               label=f"ideal-gas temperature at {endpoint} cell {cell}")
        profiles[endpoint][cell] = (volume, rho, momentum, energy)
    for endpoint in ("start", "end"):
        if set(profiles[endpoint]) != set(range(cells)):
            raise ValueError(f"{endpoint} profile is incomplete")

    stocks = {}
    for row in rows["stock"]:
        if row[1] in ("endpoint", "start", "end"):
            if row[1] == "endpoint":
                continue
            stocks[row[1]] = tuple(_finite(row[i], f"stock {row[1]}") for i in (4, 5, 6))
    if set(stocks) != {"start", "end"}:
        raise ValueError("missing start/end stock rows")
    for endpoint in ("start", "end"):
        state = profiles[endpoint]
        mass = math.fsum(volume * rho for volume, rho, _momentum, _energy in state.values())
        momentum = math.fsum(volume * value for volume, _rho, value, _energy in state.values())
        energy = math.fsum(volume * value for volume, _rho, _momentum, value in state.values())
        for reported, independently_summed, label in zip(stocks[endpoint], (mass, momentum, energy),
                                                           ("mass", "momentum", "energy")):
            _close(reported, independently_summed, rel=8e-4, abs_tol=1e-12,
                   label=f"independent {label} stock sum at {endpoint}")

    budget_rows = [row for row in rows["budget"] if row[1] != "interval_index"]
    for row in budget_rows:
        if row[-2] != "true":
            raise ValueError("solver emitted an invalid conservation budget")
        for index, value in enumerate(row[1:-2], 1):
            _finite(value, f"budget column {index}")
    if any(row[0] == "budget_error" for row in csv.reader(text.splitlines())):
        raise ValueError("solver emitted a budget error")

    return {"accepted_steps": steps, "cells": cells, "reached_time_over_t0": previous,
            "minimum_density_kg_m3": min(values[1] for values in profiles["end"].values()),
            "minimum_pressure_Pa": min(_finite(row[12], "pressure") for row in rows["profile"]
                                        if len(row) > 13 and row[1] == "end" and row[4] != "cell"),
            "budget_intervals": len(budget_rows)}


def check_state(state, gamma: float = GAMMA) -> dict[str, float]:
    """Independent conservative-state admissibility check (all cells)."""
    import numpy as np

    values = np.asarray(state, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != 3 or values.shape[1] == 0:
        raise ValueError("state must have shape (3, cells)")
    if not np.isfinite(values).all():
        raise ValueError("state contains non-finite values")
    rho, momentum, energy = values
    if np.any(rho <= 0.0):
        raise ValueError("state has nonpositive density")
    pressure = (gamma - 1.0) * (energy - 0.5 * momentum * momentum / rho)
    if not np.isfinite(pressure).all() or np.any(pressure <= 0.0):
        raise ValueError("state has nonpositive or non-finite pressure")
    return {"minimum_density": float(rho.min()), "minimum_pressure": float(pressure.min())}


def check_numba_result(result, gamma: float, expected_steps: int) -> dict[str, float | int]:
    """Validate the public tuple returned by the serial @njit controller."""
    state, accepted_steps, rejected_attempts, reached_time = result[:4]
    failure = result[-1]
    if int(accepted_steps) != expected_steps:
        raise ValueError(f"baseline accepted {accepted_steps} steps, expected {expected_steps}")
    if int(failure) != 0 or int(rejected_attempts) < 0:
        raise ValueError(f"baseline solver failure/retry status: {failure}/{rejected_attempts}")
    if not math.isfinite(float(reached_time)) or (expected_steps and float(reached_time) <= 0.0):
        raise ValueError("baseline reached-time is invalid")
    state_summary = check_state(state, gamma)
    return {"accepted_steps": int(accepted_steps), "rejected_attempts": int(rejected_attempts),
            "reached_time_over_t0": float(reached_time), **state_summary}


def check_baseline_result(result, norm, expected_steps: int) -> dict[str, float]:
    if result.accepted_steps != expected_steps:
        raise ValueError(f"baseline accepted {result.accepted_steps} steps, expected {expected_steps}")
    if len(result.accepted_dt) != expected_steps or len(result.retry_counts) != expected_steps:
        raise ValueError("baseline step-history length mismatch")
    if not all(math.isfinite(float(dt)) and float(dt) > 0.0 for dt in result.accepted_dt):
        raise ValueError("baseline has invalid accepted time steps")
    _close(float(sum(result.accepted_dt)), float(result.reached_time), rel=2e-10,
           abs_tol=1e-12, label="baseline integrated time")
    check_state(result.final_state, norm.gamma)
    return {"reached_time_over_t0": float(result.reached_time),
            "minimum_density": float(result.final_state[0].min())}
