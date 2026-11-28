"""Independent checker for the declared Faber/Numba result transcript."""
from __future__ import annotations

import math

STEP_ABS = 1
TOTAL_STEPS_REL = 1e-6
POSITION_ABS = 5e-4
ENERGY_ABS = 1e-4
COUNTS = ("m0", "m1", "m2", "m3", "m4")
POSITION_FIELDS = ("x", "y", "z", "vx", "vy", "vz")


def parse_faber(text: str) -> dict:
    summary = None
    samples = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line:
            continue
        parts = line.split(",")
        if line.startswith("engine: "):
            continue
        if parts[0] == "summary" and len(parts) == 11 and summary is None:
            summary = {"first_id": int(parts[1]), "particles": int(parts[2]),
                       "m0": int(float(parts[4])), "m1": int(float(parts[5])),
                       "m2": int(float(parts[6])), "m3": int(float(parts[7])),
                       "m4": int(float(parts[8])),
                       "max_energy_drift": float(parts[9]),
                       "total_steps": float(parts[10])}
        elif parts[0] == "sample" and len(parts) == 11:
            samples.append({"id": int(parts[1]), "wall": float(parts[2]),
                            "steps": float(parts[3]), "x": float(parts[4]),
                            "y": float(parts[5]), "z": float(parts[6]),
                            "vx": float(parts[7]), "vy": float(parts[8]),
                            "vz": float(parts[9]), "energy_error": float(parts[10])})
        else:
            raise ValueError(f"unexpected transcript row {number}: {line!r}")
    if summary is None or len(samples) != 8:
        raise ValueError("transcript must contain one summary and eight sample rows")
    summary["samples"] = samples
    return summary


def normalize_numba(record: dict) -> dict:
    """Select the same documented fields from the Numba JSON worker record."""
    required = (*COUNTS, "particles", "first_id", "max_energy_drift", "total_steps", "samples")
    if any(key not in record for key in required):
        raise ValueError("Numba JSON record is incomplete")
    if len(record["samples"]) != 8:
        raise ValueError("Numba record must contain eight sample rows")
    return {key: record[key] for key in required}


def check_samples(actual_samples: list[dict], expected_samples: list[dict],
                  label: str = "candidate") -> list[str]:
    """Check sampled records and return notes for accepted step-boundary flips."""
    expected_by_id = {int(sample["id"]): sample for sample in expected_samples}
    if len(expected_by_id) != len(expected_samples):
        raise ValueError(f"{label}: expected samples contain duplicate ids")
    if len(actual_samples) != len(expected_samples):
        raise ValueError(f"{label}: expected {len(expected_samples)} samples, found {len(actual_samples)}")
    seen = set()
    notes = []
    for sample in actual_samples:
        particle_id = int(sample["id"])
        reference = expected_by_id.get(particle_id)
        if reference is None or particle_id in seen:
            raise ValueError(f"{label}: unexpected or duplicate sample id {particle_id}")
        seen.add(particle_id)
        step_difference = abs(float(sample["steps"]) - float(reference["steps"]))
        if not step_difference <= STEP_ABS:
            raise ValueError(f"{label}: sample {particle_id} step difference {step_difference} "
                             f"is not within {STEP_ABS}")
        for steps in (sample["steps"], reference["steps"]):
            step_count = float(steps)
            if not math.isfinite(step_count) or not step_count.is_integer():
                raise ValueError(f"{label}: sample {particle_id} step count {steps!r} is not an integer")
        wall = float(sample["wall"])
        if not math.isfinite(wall) or not wall.is_integer() or int(wall) not in range(5):
            raise ValueError(f"{label}: sample {particle_id} has invalid wall class {wall!r}")
        for field in (*POSITION_FIELDS, "energy_error"):
            value = float(sample[field])
            if not math.isfinite(value):
                raise ValueError(f"{label}: sample {particle_id} {field} is not finite")
        if float(sample["energy_error"]) < 0.0:
            raise ValueError(f"{label}: sample {particle_id} energy error is negative")
        same_time = step_difference == 0
        if same_time and int(wall) != int(reference["wall"]):
            raise ValueError(f"{label}: sample {particle_id} wall class differs at equal steps")
        if step_difference == 1:
            notes.append(f"{label}: sample {particle_id} step-boundary flip "
                         f"(candidate {sample['steps']} vs expected {reference['steps']}); "
                         "position compared at unmatched times, reported")
            continue
        for field in POSITION_FIELDS:
            delta = abs(float(sample[field]) - float(reference[field]))
            if not math.isfinite(delta) or delta > POSITION_ABS:
                raise ValueError(f"{label}: sample {particle_id} {field} error {delta:g} > {POSITION_ABS}")
        energy_delta = abs(float(sample["energy_error"]) - float(reference["energy_error"]))
        if not math.isfinite(energy_delta) or energy_delta > ENERGY_ABS:
            raise ValueError(f"{label}: sample {particle_id} energy error {energy_delta:g} > {ENERGY_ABS}")
    return notes


def check(actual: dict, expected: dict, label: str = "candidate") -> list[str]:
    """Compare declared summary and sampled output against the independent oracle."""
    for key in ("particles", "first_id"):
        if actual.get(key) != expected[key]:
            raise ValueError(f"{label}: {key} {actual.get(key)} != oracle {expected[key]}")
    for key in COUNTS:
        if actual.get(key) != expected[key]:
            raise ValueError(f"{label}: {key} {actual.get(key)} != oracle {expected[key]}")
    total_actual, total_expected = float(actual["total_steps"]), float(expected["total_steps"])
    relative = abs(total_actual - total_expected) / max(abs(total_expected), 1.0)
    if not math.isfinite(relative) or relative > TOTAL_STEPS_REL:
        raise ValueError(f"{label}: total_steps relative error {relative:g} exceeds {TOTAL_STEPS_REL}")
    drift_actual = float(actual["max_energy_drift"])
    drift_expected = float(expected["max_energy_drift"])
    if not math.isfinite(drift_actual) or abs(drift_actual - drift_expected) > ENERGY_ABS:
        raise ValueError(f"{label}: energy drift {drift_actual} differs from oracle {drift_expected}")
    return check_samples(actual["samples"], expected["samples"], label)


def check_measurement_durations(values: dict) -> None:
    """Reject missing, non-finite, zero or negative recorded elapsed times."""
    required = ("numba_kernel_s", "numba_process_wall_s", "faber_process_wall_s")
    for name in required:
        value = values.get(name)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"invalid measurement {name}: {value!r}")


def rejects_wrong_result(actual: dict, expected: dict) -> bool:
    wrong = {**actual, "samples": [dict(row) for row in actual["samples"]]}
    wrong["m0"] = int(wrong["m0"]) + 1
    try:
        check(wrong, expected, "deliberately-wrong")
    except ValueError:
        return True
    return False
