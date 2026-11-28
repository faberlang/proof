#!/usr/bin/env python3
"""Run one bounded private-local cluster correctness smoke for heat2d."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

sys.dont_write_bytecode = True

from checker import check, initial, oracle


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "target/heat2d/parallel-private-cluster-smoke"
FIXTURES = ROOT / "crates/radix-device-cluster/tests/fixtures"
PACKAGE = HERE / "faber-parallel"
COMPILER = ROOT / "target/release/faber"
TIMEOUT_SECONDS = 90
THREADS = 4
PARTITIONS = 2
ROWS, COLS, STEPS = 9, 13, 3


def _identity(certificate: str, key: str) -> dict:
    return {
        "certificate": str((FIXTURES / certificate).resolve()),
        "key": str((FIXTURES / key).resolve()),
        "ca": str((FIXTURES / "ca.cert.der").resolve()),
    }


def _bytes(value: bytes) -> list[int]:
    return list(value)


def _build_topology() -> dict:
    identities = [
        _identity("worker.cert.der", "worker.key.der"),
        _identity("worker2.cert.der", "worker2.key.der"),
    ]
    certificates = [
        (FIXTURES / "coordinator.cert.der").read_bytes(),
        (FIXTURES / "worker.cert.der").read_bytes(),
        (FIXTURES / "worker2.cert.der").read_bytes(),
    ]
    members = [
        {
            "worker": 0,
            "incarnation": [0] * 16,
            "endpoint": "",
            "certificate_sha256": _bytes(hashlib.sha256(certificates[0]).digest()),
        }
    ]
    workers = []
    job = _bytes(uuid.uuid4().bytes)
    session = _bytes(uuid.uuid4().bytes)
    incarnations = [_bytes(uuid.uuid4().bytes), _bytes(uuid.uuid4().bytes)]
    endpoints = ["127.0.0.1:18111", "127.0.0.1:18112"]
    for index, endpoint in enumerate(endpoints):
        members.append(
            {
                "worker": index + 1,
                "incarnation": incarnations[index],
                "endpoint": endpoint,
                "certificate_sha256": _bytes(hashlib.sha256(certificates[index + 1]).digest()),
            }
        )
    for index, endpoint in enumerate(endpoints):
        workers.append(
            {
                "job": job,
                "session": session,
                "worker": index + 1,
                "incarnation": incarnations[index],
                "endpoint": endpoint,
                "partitions": [
                    {
                        "id": index,
                        "threads": 2,
                        "budget_bytes": 268435456,
                    }
                ],
                "identity": identities[index],
                "members": members,
                "timeout_ms": 30000,
            }
        )
    return {
        "coordinator": _identity("coordinator.cert.der", "coordinator.key.der"),
        "workers": workers,
        "spawn_local": False,
        "local": True,
    }


def _save(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    topology_path = OUT / "topology.json"
    stats_path = OUT / "run-stats.json"
    stdout_path = OUT / "stdout.txt"
    stderr_path = OUT / "stderr.txt"
    receipt_path = OUT / "receipt.json"

    topology = _build_topology()
    _save(topology_path, topology)
    command = [
        str(COMPILER),
        "run",
        "--target",
        "runner",
        "--device",
        "cpu",
        "--threads",
        str(THREADS),
        "--partitions",
        str(PARTITIONS),
        "--cluster",
        str(topology_path),
        "--stats-file",
        str(stats_path),
        str(PACKAGE),
        "--",
        str(ROWS),
        str(COLS),
        str(STEPS),
    ]
    env = os.environ.copy()
    env["XDG_CACHE_HOME"] = str((ROOT / "target/heat2d/cache").resolve())
    base = {
        "schema": "heat2d-private-local-cluster-smoke-v1",
        "compiler": str(COMPILER),
        "compiler_sha256": hashlib.sha256(COMPILER.read_bytes()).hexdigest()
        if COMPILER.is_file()
        else None,
        "package": str(PACKAGE),
        "package_source_sha256": hashlib.sha256(
            (PACKAGE / "src/main.fab").read_bytes()
        ).hexdigest(),
        "topology": str(topology_path),
        "topology_sha256": hashlib.sha256(topology_path.read_bytes()).hexdigest(),
        "threads": THREADS,
        "partitions": PARTITIONS,
        "worker_processes": 0,
        "local_private_endpoints": 2,
        "shape": [ROWS, COLS],
        "steps": STEPS,
        "command": command,
        "timeout_seconds": TIMEOUT_SECONDS,
    }
    if not COMPILER.is_file():
        _save(receipt_path, {**base, "status": "blocked", "reason": "target/release/faber is absent"})
        print(f"private cluster smoke blocked; receipt: {receipt_path}", file=sys.stderr)
        return 2
    try:
        completed = subprocess.run(
            command,
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        stdout = error.stdout or ""
        stderr = error.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        stdout_path.write_text(stdout, encoding="utf-8")
        stderr_path.write_text(stderr, encoding="utf-8")
        _save(
            receipt_path,
            {
                **base,
                "status": "timeout",
                "reason": "local in-process smoke exceeded 90 seconds",
                "stdout": str(stdout_path),
                "stderr": str(stderr_path),
            },
        )
        print(f"private cluster smoke timed out; receipt: {receipt_path}", file=sys.stderr)
        return 2

    stdout_path.write_text(completed.stdout, encoding="utf-8")
    stderr_path.write_text(completed.stderr, encoding="utf-8")
    receipt = {
        **base,
        "returncode": completed.returncode,
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
        "stats": str(stats_path) if stats_path.is_file() else None,
    }
    if completed.returncode != 0:
        private_plan_refusal = "kernel has no verified private-partition execution plan" in completed.stderr
        status = "admission_failure" if private_plan_refusal else "execution_failure"
        reason = (
            "E_DEVICE_UNSUPPORTED: kernel has no verified private-partition execution plan"
            if private_plan_refusal
            else "Faber CLI exited nonzero; see captured stderr"
        )
        _save(receipt_path, {**receipt, "status": status, "reason": reason})
        print(f"private cluster {status}; receipt: {receipt_path}", file=sys.stderr)
        return completed.returncode or 1

    try:
        actual = [int(line) for line in completed.stdout.splitlines()]
    except ValueError as error:
        _save(receipt_path, {**receipt, "status": "malformed_output", "reason": str(error)})
        print(f"private cluster output malformed; receipt: {receipt_path}", file=sys.stderr)
        return 1
    expected = oracle(initial(ROWS, COLS), STEPS)
    try:
        check(actual, expected)
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        cluster = stats.get("device", {}).get("cluster")
        if not isinstance(cluster, dict):
            raise ValueError("run stats contain no device.cluster receipt")
        if (cluster.get("global_threads") != THREADS
                or cluster.get("global_partitions") != PARTITIONS
                or cluster.get("configured_workers") != 2):
            raise ValueError("cluster receipt does not match 2 endpoints / 2 partitions / 4 threads")
    except (ValueError, OSError, json.JSONDecodeError) as error:
        _save(
            receipt_path,
            {
                **receipt,
                "status": "correctness_or_route_receipt_failure",
                "reason": str(error),
                "actual_values": actual,
                "expected_values": expected,
            },
        )
        print(f"private cluster proof failed; receipt: {receipt_path}", file=sys.stderr)
        return 1

    _save(
        receipt_path,
        {
            **receipt,
            "status": "passed",
            "actual_backend_execution": stats.get("device"),
            "output_values": len(actual),
            "output_sha256": hashlib.sha256(
                ("\n".join(map(str, actual)) + "\n").encode("utf-8")
            ).hexdigest(),
        },
    )
    print(f"private cluster smoke passed; receipt: {receipt_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
