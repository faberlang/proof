"""Small host and power collectors for reproducible scenario receipts."""
from __future__ import annotations

import os
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone


THREAD_ENV = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "RAYON_NUM_THREADS",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def classify_power(raw: str) -> dict:
    """Parse `pmset -g batt` without guessing when its state is absent."""
    match = re.search(r"Now drawing from ['\"]([^'\"]+)['\"]", raw, re.IGNORECASE)
    label = match.group(1).strip().lower() if match else ""
    if label == "ac power":
        state = "ac"
    elif label == "battery power":
        state = "battery"
    else:
        state = "unknown"

    percent_match = re.search(r"\b(\d{1,3})%", raw)
    percent = int(percent_match.group(1)) if percent_match else None
    return {
        "state": state,
        "battery_percent": percent,
        "known": state != "unknown",
    }


def power_state() -> dict:
    """Read the power source for one benchmark edge; retain raw evidence."""
    try:
        result = subprocess.run(
            ["/usr/bin/pmset", "-g", "batt"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        raw = result.stdout.strip()
        if result.stderr.strip():
            raw = f"{raw}\n[stderr] {result.stderr.strip()}".strip()
        parsed = classify_power(result.stdout)
        if result.returncode != 0:
            parsed = {"state": "unknown", "battery_percent": parsed["battery_percent"], "known": False}
        return {
            "source": "/usr/bin/pmset -g batt",
            "raw": raw,
            "returncode": result.returncode,
            **parsed,
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            "source": "/usr/bin/pmset -g batt",
            "raw": "",
            "returncode": None,
            "state": "unknown",
            "battery_percent": None,
            "known": False,
            "error": str(exc),
        }


def _command_output(command: list[str], cwd=None) -> str | None:
    try:
        result = subprocess.run(
            command,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def integration_identity(ref: str, root) -> dict[str, str | bool]:
    """Use checkout HEAD as receipt identity when the integration ref is absent."""
    source_commit = _command_output(
        ["git", "rev-parse", "--verify", "HEAD^{commit}"], cwd=root
    )
    if source_commit is None:
        raise RuntimeError(f"cannot resolve checkout HEAD in {root}")
    integration_commit = _command_output(
        ["git", "rev-parse", "--verify", f"{ref}^{{commit}}"], cwd=root
    )
    available = integration_commit is not None
    return {
        "source_commit": source_commit,
        "integration_ref": ref,
        "integration_commit": integration_commit or source_commit,
        "integration_ref_available": available,
        "integration_commit_source": "integration_ref" if available else "checkout_head_fallback",
    }


def _number_from_sysctl(name: str) -> int | None:
    output = _command_output(["/usr/sbin/sysctl", "-n", name])
    try:
        return int(output) if output is not None else None
    except ValueError:
        return None


def load_average() -> list[float] | None:
    try:
        return list(os.getloadavg())
    except (AttributeError, OSError):
        return None


def process_priority_nice() -> int | None:
    try:
        return os.getpriority(os.PRIO_PROCESS, 0)
    except (AttributeError, OSError):
        return None


def collect_host() -> dict:
    """Capture host/runtime facts once per benchmark invocation."""
    load = load_average()

    priority = process_priority_nice()

    process_count = None
    ps = _command_output(["/bin/ps", "-axo", "pid="])
    if ps is not None:
        process_count = len([line for line in ps.splitlines() if line.strip()])

    cpu_model = _command_output(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"])
    if not cpu_model:
        cpu_model = _command_output(["/usr/sbin/sysctl", "-n", "hw.model"])
    if not cpu_model:
        cpu_model = platform.processor() or None

    return {
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "cpu_model": cpu_model,
        "logical_cpu_count": os.cpu_count(),
        "physical_memory_bytes": _number_from_sysctl("hw.memsize"),
        "logical_cpu_count_sysctl": _number_from_sysctl("hw.logicalcpu"),
        "load_average_1_5_15": load,
        "process_count": process_count,
        "process_priority_nice": priority,
        "thread_environment": {name: os.environ.get(name) for name in THREAD_ENV},
        "python_executable": sys.executable,
        "python_version": sys.version,
    }


def power_is_stable(before: dict, after: dict) -> tuple[bool, str | None]:
    """Return whether both edges saw the same known power source."""
    if not before.get("known") or not after.get("known"):
        return False, "power source unknown at one or both benchmark edges"
    if before.get("state") != after.get("state"):
        return False, "power source changed during benchmark"
    return True, None
