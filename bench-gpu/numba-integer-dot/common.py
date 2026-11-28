"""Scenario constants, deterministic fixtures, bounded execution and host evidence."""
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import signal
import subprocess
import time
import tomllib

SCENARIO = Path(__file__).resolve().parent
ROOT = SCENARIO.parents[2]
OUT = ROOT / "target/performance/numba-integer-dot"
THREAD_ENV = dict(os.environ, NUMBA_NUM_THREADS="1", OMP_NUM_THREADS="1",
                  OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  VECLIB_MAXIMUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")


def integration_identity(ref=None, root=ROOT):
    """Record the configured integration SHA, falling back to checkout HEAD."""
    if ref is None:
        ref = "origin/main"

    def resolve(name):
        try:
            result = subprocess.run(
                ["git", "rev-parse", "--verify", f"{name}^{{commit}}"],
                cwd=root, capture_output=True, text=True, timeout=5, check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        return result.stdout.strip() if result.returncode == 0 and result.stdout.strip() else None

    source_commit = resolve("HEAD")
    if source_commit is None:
        raise RuntimeError(f"cannot resolve checkout HEAD in {root}")
    integration_commit = resolve(ref)
    available = integration_commit is not None
    return {
        "source_commit": source_commit,
        "integration_ref": ref,
        "integration_commit": integration_commit or source_commit,
        "integration_ref_available": available,
        "integration_commit_source": "integration_ref" if available else "checkout_head_fallback",
    }


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fixture(path, batch, length):
    # Formula version 1; integer arithmetic avoids RNG implementation drift.
    b = [((i * 73 + 17) % 2001) - 1000 for i in range(length)]
    b[0] = 0
    with Path(path).open("w") as stream:
        stream.write(f"{batch}\n{length}\n")
        stream.writelines(f"{v}\n" for v in b)
        for row in range(batch):
            for i in range(length):
                value = ((i * 97 + row * 211 + 17) % 2001) - 1000
                if row == 0 and i == 0:
                    value = -1000
                if row == 0 and i == length - 1:
                    value = 1000
                stream.write(f"{value}\n")


def run(command, *, env=None, stdout=None, timeout=180, stderr=None):
    start = time.monotonic()
    process = subprocess.Popen(list(map(str, command)), cwd=ROOT, env=env,
                               stdout=stdout, stderr=stderr, start_new_session=True)
    try:
        status = process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        raise
    if status:
        raise subprocess.CalledProcessError(status, command)
    return time.monotonic() - start


def probe(command):
    try:
        reply = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=5)
        return reply.stdout.strip() if reply.returncode == 0 else "unknown"
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"


def host_state():
    power_raw = probe(["pmset", "-g", "batt"])
    power = "AC" if "drawing from 'AC Power'" in power_raw else (
        "battery" if "drawing from 'Battery Power'" in power_raw else "unknown")
    processes = probe(["ps", "-axo", "pid="])
    return {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "power_source": power, "power_raw": power_raw,
            "load_average": list(os.getloadavg()), "logical_cpus": os.cpu_count(),
            "process_count": len(processes.splitlines()) if processes != "unknown" else None,
            "cpu_model": probe(["sysctl", "-n", "machdep.cpu.brand_string"]),
            "physical_memory_bytes": probe(["sysctl", "-n", "hw.memsize"]),
            "thermal_raw": probe(["pmset", "-g", "therm"]),
            "priority_nice": os.getpriority(os.PRIO_PROCESS, 0),
            "qos": "inherited; not instrumented", "os": platform.platform()}


def peak_rss(path):
    match = re.search(r"(\d+)\s+maximum resident set size", Path(path).read_text())
    return int(match[1]) if match else None


def prepare_rust(package):
    """Build the selected Faber source using the scenario's bounded recipe."""
    completed = subprocess.run([str(OUT / "venv/bin/python"), str(SCENARIO / "build-rust"),
                                "--package", str(package)], cwd=ROOT, capture_output=True,
                               text=True, timeout=190)
    if completed.returncode:
        raise RuntimeError(completed.stderr + completed.stdout)
    artifact = Path(completed.stdout.strip().splitlines()[-1]).resolve()
    if not artifact.is_relative_to(OUT / "rust-build"):
        raise ValueError("Rust build produced an artifact outside the owned build directory")
    receipt = json.loads((artifact.parents[3] / "receipt.json").read_text())
    if sha(artifact) != receipt["artifact_sha256"]:
        raise ValueError("Rust artifact hash differs from build receipt")
    return artifact, receipt
