#!/usr/bin/env python3
"""Run the frozen one-client sequential-read throughput row on prepared arms.

This is deliberately not a mount manager. Hub prepares four mounted/direct roots,
fixtures, and the candidate request/drain evidence before invoking this runner.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shlex
import signal
import statistics
import subprocess
import sys
from typing import Any, Mapping

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from reference.checker import load_manifest  # noqa: E402

ARMS = ("direct_storage", "passthrough_ll", "faber", "passthrough_hp")
WORKLOAD = "sequential_read_1m"
FIXTURE_ID = "sequential_read_1m_1g_v1"
FIXTURE_BYTES = 1_073_741_824
REQUEST_BYTES = 1_048_576
REPETITIONS = 5
WARMUPS = 1
FIO_TIMEOUT_SECONDS = 150
MIB = 1024 * 1024
HEX_256 = re.compile(r"[0-9a-f]{64}\Z")


class BenchmarkError(RuntimeError):
    """Invalid setup or an incomplete benchmark row."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_identity(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {"path": str(path), "size_bytes": stat.st_size, "sha256": sha256(path)}


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise BenchmarkError(f"cannot read JSON {path}: {error}") from error


def _manifest_row() -> tuple[dict[str, Any], dict[str, Any]]:
    manifest = load_manifest()
    workload = next((row for row in manifest["workloads"] if row["id"] == WORKLOAD), None)
    profile = next((row for row in manifest["cache_profiles"]
                    if row["id"] == "daemon_exercising"), None)
    if workload is None or profile is None:
        raise BenchmarkError("frozen manifest lacks the required workload/cache profile")
    expected_shape = {"file_size_bytes": FIXTURE_BYTES, "request_bytes": REQUEST_BYTES,
                      "direction": "read", "passes": 1}
    if workload.get("shape") != expected_shape:
        raise BenchmarkError("frozen sequential-read workload shape changed")
    return workload, profile


def validate_arm_config(config: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Validate explicit arm roots and identical, separated fixture identities."""
    if config.get("schema_version") != 1:
        raise BenchmarkError("unsupported arm configuration schema")
    if (config.get("workload") != WORKLOAD or config.get("clients") != 1
            or config.get("cache_profile") != "daemon_exercising"
            or config.get("fixture_id") != FIXTURE_ID):
        raise BenchmarkError("arm configuration has wrong workload, client, cache, or fixture identity")
    entries = config.get("arms")
    if not isinstance(entries, list):
        raise BenchmarkError("arms must be an explicit list")
    by_arm: dict[str, dict[str, Any]] = {}
    roots: dict[str, Path] = {}
    fixture_digests: set[str] = set()
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise BenchmarkError("invalid arm entry")
        arm = entry.get("arm")
        if arm not in ARMS or arm in by_arm:
            raise BenchmarkError(f"wrong or duplicate arm identity: {arm!r}")
        if entry.get("fixture_id") != FIXTURE_ID:
            raise BenchmarkError(f"{arm}: wrong fixture identity")
        if entry.get("fixture_size_bytes") != FIXTURE_BYTES:
            raise BenchmarkError(f"{arm}: fixture must be exactly {FIXTURE_BYTES} bytes")
        try:
            root = Path(entry["root"]).expanduser().resolve(strict=True)
            fixture = Path(entry["fixture_path"]).expanduser().resolve(strict=True)
        except (KeyError, OSError, TypeError) as error:
            raise BenchmarkError(f"{arm}: root or fixture does not exist: {error}") from error
        if not root.is_dir() or not fixture.is_file() or fixture.parent != root:
            raise BenchmarkError(f"{arm}: fixture must be a file directly inside its arm root")
        if fixture.stat().st_size != FIXTURE_BYTES:
            raise BenchmarkError(f"{arm}: fixture size mismatch")
        expected_hash = entry.get("fixture_sha256")
        if not isinstance(expected_hash, str) or not HEX_256.fullmatch(expected_hash):
            raise BenchmarkError(f"{arm}: fixture_sha256 must be a lowercase SHA-256")
        actual_hash = sha256(fixture)
        if actual_hash != expected_hash:
            raise BenchmarkError(f"{arm}: fixture hash mismatch")
        fixture_digests.add(actual_hash)
        roots[arm] = root
        by_arm[arm] = {"arm": arm, "root": root, "fixture": fixture,
                       "fixture_id": FIXTURE_ID, "fixture_size_bytes": FIXTURE_BYTES,
                       "fixture_sha256": actual_hash}
    if set(by_arm) != set(ARMS):
        raise BenchmarkError(f"expected exactly these arms: {', '.join(ARMS)}")
    if len(set(roots.values())) != len(ARMS):
        raise BenchmarkError("every arm must use a separate root")
    root_list = list(roots.values())
    if any(a in b.parents or b in a.parents for i, a in enumerate(root_list)
           for b in root_list[i + 1:]):
        raise BenchmarkError("arm roots must not contain one another")
    if len(fixture_digests) != 1:
        raise BenchmarkError("all arms must use identical fixture contents")
    return by_arm


def validate_candidate_evidence(evidence: Mapping[str, Any], faber_root: Path,
                                fixture_id: str = FIXTURE_ID) -> dict[str, Any]:
    """Require hub-attached candidate mount, cache/offload, request and drain proof."""
    _, profile = _manifest_row()
    if evidence.get("schema_version") != 1 or evidence.get("arm") != "faber":
        raise BenchmarkError("candidate evidence has wrong schema or arm identity")
    if evidence.get("fixture_id") != fixture_id or fixture_id != FIXTURE_ID:
        raise BenchmarkError("candidate evidence has wrong fixture identity")
    if evidence.get("cache_profile") != "daemon_exercising":
        raise BenchmarkError("candidate cache profile is not daemon_exercising")
    expected_settings = {key: value for key, value in profile.items() if key != "id"}
    if evidence.get("cache_settings") != expected_settings:
        raise BenchmarkError("candidate cache settings do not match daemon_exercising")
    if evidence.get("offload_settings") != {
            "enabled": False, "kernel_passthrough": False}:
        raise BenchmarkError("candidate offload settings do not match the non-passthrough row")
    mounted_root = evidence.get("mounted_root")
    try:
        actual_root = Path(mounted_root).expanduser().resolve(strict=True)
    except (TypeError, OSError) as error:
        raise BenchmarkError(f"candidate mounted root is unavailable: {error}") from error
    if (evidence.get("mounted") is not True
            or actual_root != Path(faber_root).expanduser().resolve(strict=True)):
        raise BenchmarkError("candidate evidence does not identify the prepared Faber mount root")
    if not isinstance(evidence.get("mount_table_entry"), str) or not evidence["mount_table_entry"].strip():
        raise BenchmarkError("candidate mount-table evidence is missing")

    identity = evidence.get("candidate_identity")
    if not isinstance(identity, Mapping) or any(
            not isinstance(identity.get(key), str) or not HEX_256.fullmatch(identity[key])
            for key in ("source_sha256", "build_sha256", "options_sha256")):
        raise BenchmarkError("candidate source/build/options SHA-256 identities are required")

    request = evidence.get("request_evidence")
    if not isinstance(request, Mapping):
        raise BenchmarkError("candidate request evidence is missing")
    if (request.get("scope") != "candidate_smoke"
            or request.get("arm") != "faber"
            or request.get("fixture_id") != fixture_id
            or not isinstance(request.get("request_count"), int)
            or isinstance(request.get("request_count"), bool)
            or request["request_count"] <= 0):
        raise BenchmarkError("candidate daemon request evidence is invalid")
    _check_evidence_file(request, "request")

    drain = evidence.get("drain_evidence")
    if (not isinstance(drain, Mapping) or drain.get("complete") is not True
            or drain.get("arm") != "faber" or drain.get("fixture_id") != fixture_id):
        raise BenchmarkError("candidate drain evidence is missing or incomplete")
    for key in ("live_requests", "live_handles", "live_conversations"):
        value = drain.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value != 0:
            raise BenchmarkError(f"candidate resource drain is not clean: {key}")
    _check_evidence_file(drain, "drain")
    return dict(evidence)


def _check_evidence_file(item: Mapping[str, Any], kind: str) -> None:
    try:
        path = Path(item["evidence_file"]).expanduser().resolve(strict=True)
    except (KeyError, OSError, TypeError) as error:
        raise BenchmarkError(f"candidate {kind} evidence file is missing: {error}") from error
    expected = item.get("sha256")
    if not isinstance(expected, str) or not HEX_256.fullmatch(expected) or sha256(path) != expected:
        raise BenchmarkError(f"candidate {kind} evidence file hash mismatch")
    actual = _read_json(path)
    if not isinstance(actual, Mapping):
        raise BenchmarkError(f"candidate {kind} evidence file must contain a JSON object")
    fields = (("scope", "arm", "fixture_id", "request_count") if kind == "request"
              else ("arm", "fixture_id", "complete", "live_requests",
                    "live_handles", "live_conversations"))
    if any(actual.get(key) != item.get(key) for key in fields):
        raise BenchmarkError(f"candidate {kind} evidence file contents do not match its receipt")


def validate_pins(prefix: Path, pins: Mapping[str, Any], pins_path: Path | None = None) -> dict[str, Any]:
    manifest = load_manifest()
    expected_pins = prefix / "bin/pins.json"
    if pins_path is not None and pins_path.resolve() != expected_pins.resolve():
        raise BenchmarkError("--pins must be the pinned prefix's bin/pins.json")
    if pins.get("linux_dependencies") != manifest["linux_dependencies"]:
        raise BenchmarkError("hub baseline pins differ from the frozen benchmark manifest")
    if pins.get("performance_acceptance") != "not_run":
        raise BenchmarkError("baseline pins must not claim performance acceptance")
    binary_hashes = pins.get("binary_sha256")
    if not isinstance(binary_hashes, Mapping):
        raise BenchmarkError("baseline binary identities are missing")
    for binary in ("fio", "passthrough_ll", "passthrough_hp"):
        path = prefix / "bin" / binary
        if not path.is_file() or sha256(path) != binary_hashes.get(binary):
            raise BenchmarkError(f"hub-pinned {binary} binary is missing or changed")
    build_script = HERE / "baseline/build.sh"
    if sha256(build_script) != pins.get("build_script_sha256"):
        raise BenchmarkError("baseline build script differs from the hub pin")
    return {
        "pins": dict(pins),
        "pins_sha256": sha256(prefix / "bin/pins.json"),
        "baseline_build_script_sha256": sha256(build_script),
        "baseline_binary_sha256": dict(binary_hashes),
        "fio_path": str((prefix / "bin/fio").resolve()),
    }


def parse_fio_result(raw: Any, *, arm: str, fixture_id: str, jobname: str,
                     expected_bytes: int = FIXTURE_BYTES) -> float:
    """Validate one fio JSON read job and return MiB/s; never trust failed jobs."""
    if arm not in ARMS or fixture_id != FIXTURE_ID:
        raise BenchmarkError("fio result has wrong arm or fixture identity")
    if not isinstance(raw, Mapping):
        raise BenchmarkError("fio output is not a JSON object")
    jobs = raw.get("jobs")
    if not isinstance(jobs, list) or len(jobs) != 1:
        raise BenchmarkError("fio output must contain exactly one job")
    job = jobs[0]
    if not isinstance(job, Mapping) or job.get("jobname") != jobname:
        raise BenchmarkError("fio job identity does not match this arm/repetition")
    if job.get("error") != 0:
        raise BenchmarkError(f"fio job failed with error {job.get('error')!r}")
    read = job.get("read")
    write = job.get("write")
    if not isinstance(read, Mapping) or not isinstance(write, Mapping):
        raise BenchmarkError("fio read/write metrics are missing")
    if read.get("io_bytes") != expected_bytes or write.get("io_bytes") != 0:
        raise BenchmarkError("fio job did not read the exact fixture without writes")
    bandwidth = read.get("bw_bytes")
    if isinstance(bandwidth, bool) or not isinstance(bandwidth, (int, float)):
        raise BenchmarkError("fio read bandwidth is missing")
    if not math.isfinite(bandwidth) or bandwidth <= 0:
        raise BenchmarkError("fio read bandwidth must be finite and positive")
    return float(bandwidth) / MIB


def summarize_rates(rates: list[float]) -> dict[str, float]:
    if len(rates) != REPETITIONS or any(not math.isfinite(rate) or rate <= 0 for rate in rates):
        raise BenchmarkError("each arm requires exactly five successful measured rates")
    median = statistics.median(rates)
    deviations = [abs(rate - median) for rate in rates]
    return {
        "median_mib_s": median,
        "dispersion_mad_mib_s": statistics.median(deviations),
        "population_stdev_mib_s": statistics.pstdev(rates),
        "min_mib_s": min(rates),
        "max_mib_s": max(rates),
    }


def _fio_command(fio: Path, fixture: Path, arm: str, label: str) -> list[str]:
    jobname = f"{WORKLOAD}__{arm}__{label}"
    return [str(fio), f"--name={jobname}", f"--filename={fixture}", "--rw=read",
            f"--bs={REQUEST_BYTES}", f"--size={FIXTURE_BYTES}", "--ioengine=sync",
            "--iodepth=1", "--numjobs=1", "--direct=0", "--group_reporting=1",
            "--time_based=0", "--output-format=json"]


def _run_fio(command: list[str], timeout: int, stdout_path: Path,
             stderr_path: Path) -> tuple[int | None, str | None]:
    """Run an owned process group and preserve output even for timeout/failure."""
    try:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   start_new_session=True)
    except OSError as error:
        stdout_path.write_bytes(b"")
        stderr_path.write_text(str(error), encoding="utf-8")
        return None, f"could not start fio: {error}"
    try:
        stdout, stderr = process.communicate(timeout=timeout)
        stdout_path.write_bytes(stdout)
        stderr_path.write_bytes(stderr)
        return process.returncode, None
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        stdout, stderr = process.communicate()
        # TimeoutExpired output may be bytes or str; communicate returns full output.
        stdout_path.write_bytes(stdout or b"")
        stderr_path.write_bytes(stderr or b"")
        return None, f"timed out after {timeout} seconds"


def _run_record(fio: Path, arm_info: Mapping[str, Any], arm: str, label: str,
                repetition: int | None, out: Path,
                expected_mount_entries: Mapping[str, str] | None = None) -> dict[str, Any]:
    run_id = f"{arm}__{label}"
    directory = out / "runs" / run_id
    directory.mkdir(parents=True, exist_ok=True)
    command = _fio_command(fio, arm_info["fixture"], arm, label)
    record: dict[str, Any] = {
        "arm": arm, "fixture_id": FIXTURE_ID, "fixture_sha256": arm_info["fixture_sha256"],
        "fixture_path": str(arm_info["fixture"]), "jobname": f"{WORKLOAD}__{arm}__{label}",
        "kind": "warmup" if repetition is None else "measured",
        "repetition": repetition, "command": command, "command_shell_quoted": shlex.join(command),
        "timeout_seconds": FIO_TIMEOUT_SECONDS,
        "raw_json": str(directory / "fio.json"),
        "stderr": str(directory / "fio.stderr"),
    }
    (directory / "command.json").write_text(json.dumps(record, indent=2) + "\n")
    if arm != "direct_storage":
        try:
            expected_mount = (expected_mount_entries or {}).get(arm)
            if current_fuse_mount_entry(arm_info["root"]) != expected_mount:
                raise BenchmarkError(f"{arm} FUSE mount changed before fio invocation")
        except BenchmarkError as error:
            record["failure"] = str(error)
            (directory / "fio.json").write_text("")
            (directory / "fio.stderr").write_text("")
            return record
    returncode, timeout_error = _run_fio(command, FIO_TIMEOUT_SECONDS,
                                        directory / "fio.json", directory / "fio.stderr")
    record["return_code"] = returncode
    if timeout_error:
        record["failure"] = timeout_error
        return record
    if arm != "direct_storage":
        try:
            expected_mount = (expected_mount_entries or {}).get(arm)
            if current_fuse_mount_entry(arm_info["root"]) != expected_mount:
                record["failure"] = f"{arm} FUSE mount changed during fio invocation"
                return record
        except BenchmarkError as error:
            record["failure"] = str(error)
            return record
    if returncode != 0:
        record["failure"] = f"fio exited with status {returncode}"
        return record
    try:
        record["rate_mib_s"] = parse_fio_result(
            _read_json(directory / "fio.json"), arm=arm, fixture_id=FIXTURE_ID,
            jobname=record["jobname"])
    except (BenchmarkError, OSError) as error:
        record["failure"] = str(error)
    return record


def _ordered_arms(measured_repetition: int) -> tuple[str, ...]:
    return ARMS if measured_repetition % 2 == 1 else tuple(reversed(ARMS))


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    out = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    receipt_path = out / "receipt.json"
    receipt: dict[str, Any] = {
        "schema_version": 1, "workload": WORKLOAD, "clients": 1,
        "cache_profile": "daemon_exercising", "fixture_id": FIXTURE_ID,
        "fixture_size_bytes": FIXTURE_BYTES, "request_bytes": REQUEST_BYTES,
        "warmup_runs_per_arm": WARMUPS, "measured_repetitions": REPETITIONS,
        "arm_order_measured": {str(rep): list(_ordered_arms(rep))
                                for rep in range(1, REPETITIONS + 1)},
        "fio_timeout_seconds": FIO_TIMEOUT_SECONDS,
        "performance_acceptance": "not_run",
        "matched_load_p99": "not_run", "resource_acceptance": "not_run",
        "remaining_rows": "not_run", "full_acceptance": "not_run",
        "mounted_by_runner": False, "status": "inconclusive", "runs": [],
        "source_sha256": sha256(Path(__file__)),
        "driver_command": [str(HERE / "sequential_read_benchmark.py"), *sys.argv[1:]],
        "manifest_sha256": sha256(HERE / "benchmark.json"),
        "host": {"platform": platform.platform(), "kernel": platform.release()},
    }
    try:
        config = _read_json(args.arms)
        arm_info = validate_arm_config(config)
        pins = _read_json(args.pins)
        baseline_identities = validate_pins(
            args.baseline_prefix.resolve(), pins, args.pins)
        receipt["baseline_identities"] = baseline_identities
        fio = Path(baseline_identities["fio_path"])
        evidence = _read_json(args.candidate_evidence)
        receipt["candidate_evidence"] = validate_candidate_evidence(
            evidence, arm_info["faber"]["root"])
        receipt["arm_config_path"] = str(args.arms.resolve())
        receipt["arm_config_sha256"] = sha256(args.arms)
        receipt["candidate_evidence_path"] = str(args.candidate_evidence.resolve())
        receipt["candidate_evidence_sha256"] = sha256(args.candidate_evidence)
        receipt["candidate_identity"] = dict(evidence["candidate_identity"])
        arm_mount_entries: dict[str, str] = {}
        for arm in ARMS:
            if arm == "direct_storage":
                details = current_mount_details(arm_info[arm]["root"])
                if details is None or details["filesystem_type"].startswith("fuse"):
                    raise BenchmarkError("direct_storage root must be on a non-FUSE filesystem")
                arm_mount_entries[arm] = details["line"]
            else:
                entry = current_fuse_mount_entry(arm_info[arm]["root"])
                if entry is None:
                    raise BenchmarkError(f"{arm} root is not a live FUSE mount")
                arm_mount_entries[arm] = entry
        if arm_mount_entries["faber"] != evidence["mount_table_entry"]:
            raise BenchmarkError("Faber root is not the evidenced live FUSE mount")
        receipt["arm_mount_table_entries"] = arm_mount_entries
        receipt["faber_mount_table_entry"] = arm_mount_entries["faber"]
        receipt["fio_version_command"] = [str(fio), "--version"]
        receipt["fio_version_timeout_seconds"] = 5
        version, version_err = _version(fio)
        expected_version = "fio-" + pins["linux_dependencies"]["fio"]["version"]
        if version != expected_version:
            raise BenchmarkError(f"pinned fio version mismatch: expected {expected_version}, got {version!r} {version_err}")
        receipt["fio_version"] = version
        receipt["fio_options"] = {
            "rw": "read", "bs": REQUEST_BYTES, "size": FIXTURE_BYTES,
            "ioengine": "sync", "iodepth": 1, "numjobs": 1, "direct": 0,
            "time_based": 0, "group_reporting": 1,
        }
        receipt["fixture_identities_before"] = {
            arm: file_identity(info["fixture"]) for arm, info in arm_info.items()}

        # A declared warmup per arm, then five alternating forward/reverse measured sweeps.
        schedule = [(arm, "warmup", None) for arm in ARMS]
        for repetition in range(1, REPETITIONS + 1):
            schedule.extend((arm, "measured", repetition)
                            for arm in _ordered_arms(repetition))
        for arm, _kind, repetition in schedule:
            label = "warmup" if repetition is None else f"rep_{repetition:02d}"
            record = _run_record(fio, arm_info[arm], arm, label, repetition, out,
                                 receipt["arm_mount_table_entries"])
            receipt["runs"].append(record)
            # Continue after a failed job to retain the complete evidence schedule.

        receipt["fixture_identities_after"] = {
            arm: file_identity(info["fixture"]) for arm, info in arm_info.items()}
        unchanged = receipt["fixture_identities_before"] == receipt["fixture_identities_after"]
        receipt["fixtures_unchanged"] = unchanged
        receipt["per_arm"] = {}
        for arm in ARMS:
            run_rates = [record["rate_mib_s"] for record in receipt["runs"]
                         if record["arm"] == arm and record.get("kind") == "measured"
                         and "rate_mib_s" in record]
            try:
                receipt["per_arm"][arm] = {
                    "per_run_mib_s": run_rates, **summarize_rates(run_rates)}
            except BenchmarkError as error:
                receipt["per_arm"][arm] = {"per_run_mib_s": run_rates, "failure": str(error)}
        if all("median_mib_s" in receipt["per_arm"][arm] for arm in ARMS):
            receipt["faber_to_passthrough_ll_median_rate_ratio"] = (
                receipt["per_arm"]["faber"]["median_mib_s"] /
                receipt["per_arm"]["passthrough_ll"]["median_mib_s"])
        failed_runs = [run for run in receipt["runs"] if "failure" in run]
        if failed_runs:
            receipt["failures"] = [{"arm": run["arm"], "kind": run["kind"],
                                    "repetition": run["repetition"],
                                    "reason": run["failure"], "raw_json": run["raw_json"],
                                    "stderr": run["stderr"]} for run in failed_runs]
        valid = (not failed_runs and unchanged and all(
            len(receipt["per_arm"][arm].get("per_run_mib_s", [])) == REPETITIONS
            and "median_mib_s" in receipt["per_arm"][arm] for arm in ARMS))
        receipt["status"] = "valid_throughput_row" if valid else "inconclusive"
    except (BenchmarkError, OSError, KeyError, TypeError, ValueError) as error:
        receipt["error"] = str(error)
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True,
                                       allow_nan=False) + "\n", encoding="utf-8")
    return receipt


def current_mount_details(path: Path) -> dict[str, Any] | None:
    """Find the most-specific Linux mount covering path; this never mounts."""
    mountinfo = Path("/proc/self/mountinfo")
    if not mountinfo.is_file():
        raise BenchmarkError("Linux /proc/self/mountinfo is required for this benchmark")
    path = path.resolve(strict=True)
    matches = []
    for line in mountinfo.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) < 10 or "-" not in fields:
            continue
        target = Path(re.sub(r"\\([0-7]{3})",
                             lambda match: chr(int(match[1], 8)), fields[4]))
        try:
            path.relative_to(target)
        except ValueError:
            continue
        separator = fields.index("-")
        if separator + 1 >= len(fields):
            continue
        matches.append((len(target.parts), target == path, {
            "line": line, "mountpoint": str(target),
            "filesystem_type": fields[separator + 1], "exact": target == path,
        }))
    return max(matches, key=lambda match: match[0])[2] if matches else None


def current_fuse_mount_entry(mountpoint: Path) -> str | None:
    """Return the exact current FUSE mountinfo line for a mountpoint."""
    details = current_mount_details(mountpoint)
    if (details is None or not details["exact"]
            or not details["filesystem_type"].startswith("fuse")):
        return None
    return details["line"]


def _version(fio: Path) -> tuple[str, str]:
    try:
        process = subprocess.run([str(fio), "--version"], capture_output=True, text=True,
                                 timeout=5, check=False, start_new_session=True)
    except (OSError, subprocess.TimeoutExpired) as error:
        return "", str(error)
    return process.stdout.strip(), process.stderr.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-prefix", type=Path, required=True,
                        help="hub-owned pinned baseline prefix")
    parser.add_argument("--pins", type=Path, required=True,
                        help="that prefix's bin/pins.json")
    parser.add_argument("--arms", type=Path, required=True,
                        help="hub-prepared explicit roots/fixtures JSON")
    parser.add_argument("--candidate-evidence", type=Path, required=True,
                        help="hub-attached Faber mount/request/drain evidence JSON")
    parser.add_argument("--out", type=Path, required=True,
                        help="new or existing directory for the retained receipt and raw runs")
    args = parser.parse_args()
    receipt = run_benchmark(args)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0 if receipt.get("status") == "valid_throughput_row" else 1


if __name__ == "__main__":
    raise SystemExit(main())
