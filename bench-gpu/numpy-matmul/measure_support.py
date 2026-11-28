"""Deterministic NumPy inputs, an exact oracle, and measurement metadata checks."""

from array import array
from datetime import datetime, timezone
import hashlib
import json
import numbers
import os
import platform
import subprocess

import numpy as np


_LCG_MULTIPLIER = 48271
_LCG_MODULUS = 2147483647
_MAX_CONTRACTION = 2048
_FLOAT32_VALUES = (np.arange(33, dtype=np.float32) - np.float32(16)) / np.float32(16)


def _dimension(value, name):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _lcg_matrix(seed, rows, columns):
    values = array("B")
    state = seed
    for _ in range(rows * columns):
        state = (state * _LCG_MULTIPLIER) % _LCG_MODULUS
        values.append(state % 33)
    residues = np.frombuffer(values, dtype=np.uint8)
    return np.ascontiguousarray(_FLOAT32_VALUES[residues].reshape(rows, columns))


def make_inputs(m, k, n):
    """Return contiguous float32 A[m,k] and B[k,n] from independent LCG streams."""
    m, k, n = (_dimension(m, "m"), _dimension(k, "k"), _dimension(n, "n"))
    return _lcg_matrix(104729, m, k), _lcg_matrix(130363, k, n)


def _scaled_lattice(array_value, name):
    if not isinstance(array_value, np.ndarray) or array_value.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional NumPy array")
    if array_value.dtype != np.dtype(np.float32):
        raise ValueError(f"{name} must have dtype float32")
    if not np.isfinite(array_value).all():
        raise ValueError(f"{name} must contain only finite values")
    if (np.abs(array_value) > np.float32(1)).any():
        raise ValueError(f"{name} values must have magnitude at most 1")
    scaled = np.multiply(array_value, np.float32(16), dtype=np.float32)
    rounded = np.rint(scaled)
    if not np.equal(scaled, rounded).all():
        raise ValueError(f"{name} values must lie on the 1/16 lattice")
    return rounded.astype(np.int64)


def _validated_inputs(a, b):
    scaled_a = _scaled_lattice(a, "a")
    scaled_b = _scaled_lattice(b, "b")
    if a.shape[1] != b.shape[0]:
        raise ValueError("a and b have incompatible contraction dimensions")
    if not 1 <= a.shape[1] <= _MAX_CONTRACTION:
        raise ValueError(f"contraction dimension k must be in 1..{_MAX_CONTRACTION}")
    return scaled_a, scaled_b


def exact_output(a, b):
    """Compute the complete exact float32 result using an int64 einsum oracle."""
    scaled_a, scaled_b = _validated_inputs(a, b)
    return _exact_from_scaled(scaled_a, scaled_b)


def _exact_from_scaled(scaled_a, scaled_b):
    numerator = np.einsum(
        "ik,kj->ij", scaled_a, scaled_b, optimize=False, dtype=np.int64
    )
    # For k <= 2048, each integer numerator is at most 524288 and is exactly
    # representable as float32. Division by 256 is also exact in binary.
    return np.multiply(numerator.astype(np.float32), np.float32(1.0 / 256.0))


def _float32_sha256(value):
    canonical = np.asarray(value, dtype="<f4", order="C")
    digest = hashlib.sha256()
    digest.update(b"numpy-matmul-output-v1\0<f4\0")
    digest.update(json.dumps(list(canonical.shape), separators=(",", ":")).encode("ascii"))
    digest.update(b"\0")
    digest.update(canonical.tobytes(order="C"))
    return digest.hexdigest()


def check_output(a, b, result, expected=None):
    """Require an exact full-output match; return count and canonical SHA-256s."""
    scaled_a, scaled_b = _validated_inputs(a, b)
    if expected is None:
        expected = _exact_from_scaled(scaled_a, scaled_b)
    elif not isinstance(expected, np.ndarray):
        raise ValueError("expected must be a NumPy array")
    if expected.shape != (a.shape[0], b.shape[1]):
        raise ValueError(f"expected shape {expected.shape} != {(a.shape[0], b.shape[1])}")
    if expected.dtype != np.dtype(np.float32):
        raise ValueError(f"expected dtype {expected.dtype} != float32")
    if not np.isfinite(expected).all():
        raise ValueError("expected must contain only finite values")
    if not isinstance(result, np.ndarray):
        raise ValueError("result must be a NumPy array")
    if result.shape != expected.shape:
        raise ValueError(f"result shape {result.shape} != expected {expected.shape}")
    if result.dtype != np.dtype(np.float32):
        raise ValueError(f"result dtype {result.dtype} != float32")
    if not np.isfinite(result).all():
        raise ValueError("result must contain only finite values")

    expected_hash = _float32_sha256(expected)
    output_hash = _float32_sha256(result)
    mismatches = int(np.count_nonzero(result != expected))
    count = int(expected.size)
    if mismatches:
        raise ValueError(
            f"{mismatches}/{count} elements differ; expected_sha256={expected_hash}; "
            f"output_sha256={output_hash}"
        )
    return {
        "elements_checked": count,
        "mismatch_count": 0,
        "expected_sha256": expected_hash,
        "output_sha256": output_hash,
    }


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _text(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value or ""


def _classify_power(raw_text, returncode=0):
    if returncode != 0:
        return "unknown"
    if "Now drawing from 'AC Power'" in raw_text:
        return "AC"
    if "Now drawing from 'Battery Power'" in raw_text:
        return "battery"
    return "unknown"


def power_state():
    """Capture pmset's power source; unavailable or ambiguous readings stay unknown."""
    try:
        result = subprocess.run(
            ["pmset", "-g", "batt"], capture_output=True, text=True,
            timeout=1.5, check=False,
        )
        raw_text = (result.stdout + result.stderr).strip()
        return {
            "source": _classify_power(raw_text, result.returncode),
            "raw": raw_text,
            "timestamp": _now(),
        }
    except (OSError, subprocess.TimeoutExpired) as error:
        raw_text = _text(getattr(error, "stdout", "")) + _text(getattr(error, "stderr", ""))
        if not raw_text:
            raw_text = str(error)
        return {"source": "unknown", "raw": raw_text, "timestamp": _now()}


def _bounded_command(command, timeout_s):
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout_s, check=False,
        )
        output = (result.stdout + result.stderr).strip()
        return (output if result.returncode == 0 else "unknown"), output
    except (OSError, subprocess.TimeoutExpired) as error:
        output = _text(getattr(error, "stdout", "")) + _text(getattr(error, "stderr", ""))
        return "unknown", output or str(error)


def _system_profiler_gpu():
    output, raw = _bounded_command(
        ["system_profiler", "SPDisplaysDataType", "-detailLevel", "mini"], 3.0
    )
    if output == "unknown":
        return "unknown", raw
    models = []
    for line in output.splitlines():
        label, separator, value = line.strip().partition(":")
        if separator and label == "Chipset Model" and value.strip():
            models.append(value.strip())
    return (", ".join(dict.fromkeys(models)) if models else "unknown"), raw


def host_snapshot():
    """Return bounded best-effort host metadata without inventing priority or QoS."""
    cpu, cpu_raw = _bounded_command(["sysctl", "-n", "machdep.cpu.brand_string"], 1.5)
    processes, process_raw = _bounded_command(["ps", "-axo", "pid="], 1.5)
    threads, thread_raw = _bounded_command(["sysctl", "-n", "kern.num_taskthreads"], 1.5)
    gpu, gpu_raw = _system_profiler_gpu()
    try:
        load = [float(value) for value in os.getloadavg()]
    except (AttributeError, OSError):
        load = None
    try:
        process_priority = os.getpriority(os.PRIO_PROCESS, os.getpid())
    except (AttributeError, OSError):
        process_priority = "unknown"
    process_count = None
    if processes != "unknown":
        process_count = sum(bool(line.strip()) for line in processes.splitlines())
    thread_count = None
    if threads != "unknown":
        try:
            thread_count = int(threads)
        except ValueError:
            pass
    return {
        "captured_at": _now(),
        "cpu_model": cpu,
        "gpu_model": gpu,
        "os": platform.platform(),
        "machine": platform.machine(),
        "load_average": load,
        "process_summary": {
            "process_count": process_count,
            "thread_count": thread_count,
            "current_pid": os.getpid(),
            "current_process_nice": process_priority,
            "current_process_qos": "unknown",
        },
        "power": power_state(),
        "sources": {
            "cpu": "sysctl machdep.cpu.brand_string" if cpu != "unknown" else cpu_raw,
            "gpu": "system_profiler SPDisplaysDataType" if gpu != "unknown" else gpu_raw,
            "processes": "ps -axo pid=" if process_count is not None else process_raw,
            "threads": "sysctl kern.num_taskthreads" if thread_count is not None else thread_raw,
            "priority": "os.getpriority nice value" if process_priority != "unknown" else "unknown",
            "qos": "unknown; no portable QoS query used",
        },
    }


def _timestamp(value, name):
    if not isinstance(value, str):
        raise ValueError(f"{name} must be an ISO-8601 timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(f"{name} must be an ISO-8601 timestamp") from error
    if parsed.tzinfo is None:
        raise ValueError(f"{name} must include a timezone")
    return parsed.astimezone(timezone.utc)


def _validate_power_snapshot(snapshot, name):
    if not isinstance(snapshot, dict):
        raise ValueError(f"{name} must be a power snapshot")
    if snapshot.get("source") not in {"AC", "battery", "unknown"}:
        raise ValueError(f"{name}.source must be AC, battery, or unknown")
    if not isinstance(snapshot.get("raw"), str):
        raise ValueError(f"{name}.raw must be text")
    if (snapshot["source"] != "unknown"
            and _classify_power(snapshot["raw"]) != snapshot["source"]):
        raise ValueError(f"{name}.source does not match its raw power reading")
    return _timestamp(snapshot.get("timestamp"), f"{name}.timestamp")


def validate_measurement(measurement):
    """Validate elapsed nanoseconds, count metadata, a named boundary, and power.

    `elapsed_ns` contains one positive integer duration per warm window;
    `windows` must equal its length. `repeats` is the completed work count in
    each window. Optional `completed_repeats` lets a caller state and verify
    that count explicitly. Power snapshots use `power_state()`'s shape.
    """
    if not isinstance(measurement, dict):
        raise ValueError("measurement must be an object")
    repeats = measurement.get("repeats")
    windows = measurement.get("windows")
    for name, value in (("repeats", repeats), ("windows", windows)):
        if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if measurement.get("boundary") != "allocated-matmul-plus-scalar-consumption-v1":
        raise ValueError("measurement boundary is missing or unsupported")
    elapsed_ns = measurement.get("elapsed_ns")
    if not isinstance(elapsed_ns, list) or len(elapsed_ns) != windows:
        raise ValueError("elapsed_ns count must equal windows")
    for index, value in enumerate(elapsed_ns):
        if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value <= 0:
            raise ValueError(f"elapsed_ns[{index}] must be a positive integer")
    completed_repeats = measurement.get("completed_repeats", repeats)
    if (isinstance(completed_repeats, bool)
            or not isinstance(completed_repeats, numbers.Integral)
            or completed_repeats != repeats):
        raise ValueError("completed_repeats must equal repeats")

    before = _validate_power_snapshot(measurement.get("power_before"), "power_before")
    after = _validate_power_snapshot(measurement.get("power_after"), "power_after")
    if before > after:
        raise ValueError("power snapshot timestamps must be ordered")
    before_source = measurement["power_before"]["source"]
    after_source = measurement["power_after"]["source"]
    exploratory_reasons = []
    if before_source == "unknown" or after_source == "unknown":
        exploratory_reasons.append("power source unknown")
    if before_source == "battery" or after_source == "battery":
        exploratory_reasons.append("battery powered")
    if before_source != after_source:
        exploratory_reasons.append("power source changed during process")
    return {
        "repeats": int(repeats),
        "completed_repeats": int(completed_repeats),
        "windows": int(windows),
        "elapsed_ns": [int(value) for value in elapsed_ns],
        "boundary": measurement["boundary"],
        "power_source": before_source if before_source == after_source else "changed",
        "exploratory": bool(exploratory_reasons),
        "exploratory_reasons": exploratory_reasons,
    }
