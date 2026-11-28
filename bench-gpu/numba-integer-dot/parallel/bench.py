#!/usr/bin/env python3
"""Secondary exact-dot scaling pass: real CPU-device lanes, partitions and clusters."""
import argparse
import json
import os
import subprocess
from pathlib import Path
import statistics
import sys
import time
import tomllib

sys.dont_write_bytecode = True
SCENARIO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCENARIO))
from common import ROOT, OUT, THREAD_ENV, fixture, sha, host_state, integration_identity
from check import expected
from benchmark import execute, parse_output, assess_run
from parallel.inputs import prepare as prepare_inputs
from parallel.topology import prepare as prepare_topology


def device_output(text, oracle, windows, stats):
    """Validate the complete protocol plus the CLI's exact file-stats footer."""
    count = len(oracle) + windows * (1 + len(oracle))
    lines = text.splitlines()
    peak = stats["device"]["runtime"]["peak_allocated_bytes"]
    if lines[count:] != ["device: dispatched (measured)", f"device: peak allocated {peak} bytes"]:
        raise ValueError("unexpected device statistics framing or incomplete output")
    return parse_output("\n".join(lines[:count]) + "\n", oracle, windows)


def validate_device(stats, threads, partitions, placement, compiler_hash=None):
    device = stats["device"]
    runtime = device["runtime"]
    if stats["run"]["exit"] != 0:
        raise ValueError("device run did not succeed")
    if placement == "shared":
        cpu = runtime["cpu_partitions"]
        if cpu["workers"] != threads or cpu["partitions"] != partitions:
            raise ValueError("observed CPU topology differs from requested budget")
        if len(cpu["worker_priorities"]) != threads or any(
                q != "macos-qos=17,relative=0" for q in cpu["worker_priorities"]):
            raise ValueError("CPU worker utility priorities are not verified")
        launches = cpu["launches"]
        if not launches or any(not row["complete"] or row["faulted"] for row in launches):
            raise ValueError("incomplete/faulted device launch")
        return {"engine": "cpu-device-mir (interpreted)", "observed_workers": threads,
                "partitions": partitions, "memory_model": cpu["memory_model"],
                "product_stage": "workgroup-scheduled lanes",
                "reduction_stage": "whole-call operation on workgroup-zero worker",
                "worker_priorities": cpu["worker_priorities"]}
    # Cluster metadata is validated from live worker receipts, never topology files alone.
    cluster = device.get("cluster")
    if not cluster:
        raise ValueError("cluster run supplied no live cluster receipt")
    workers = cluster["workers"]
    if cluster["configured_workers"] != 2 or len(workers) != 2 or cluster["global_partitions"] != partitions or cluster["global_threads"] != threads:
        raise ValueError("cluster global worker/partition/thread budget mismatch")
    if compiler_hash and cluster["worker_image_sha256"] != compiler_hash:
        raise ValueError("cluster worker image differs from measured compiler")
    if sum(w["threads"] for w in workers) != threads or sum(w["configured_threads"] for w in workers) != threads:
        raise ValueError("live cluster worker threads differ from configuration")
    if len({w["worker_id"] for w in workers}) != 2:
        raise ValueError("cluster worker identities are duplicated")
    pids = {w["process_id"] for w in workers}
    if any(type(pid) is not int or pid <= 0 for pid in pids) or len(pids) != (2 if placement == "private-process" else 1):
        raise ValueError("live worker processes do not prove requested placement")
    parts = [p for w in workers for p in w["partitions"]]
    if len(parts) != partitions or sum(p["threads"] for p in parts) != threads or {p["id"] for p in parts} != set(range(partitions)):
        raise ValueError("cluster partition coverage is incomplete")
    for part in parts:
        if part["threads"] != part["configured_threads"] or len(part["worker_priorities"]) != part["threads"] or any(
                q != "macos-qos=17,relative=0" for q in part["worker_priorities"]):
            raise ValueError("cluster live worker utility priorities/budgets not verified")
    if not cluster["completed_logical_calls"] or any(not w["completed_launches"] for w in workers):
        raise ValueError("cluster has no completed work on every worker")
    return {"engine": "cpu-device-mir cluster (interpreted)", "observed_workers": threads,
            "worker_endpoints": len(workers), "worker_processes": len(pids),
            "reduction_stage": "whole-call operation, not an independently parallel fused row dot",
            "cluster": cluster}



def summarize(runs, processes):
    good = len(runs) == 2 * processes and all(r.get("validity", {}).get("valid") for r in runs)
    result = {"classification": "exploratory" if good else "invalid", "competitors": {}}
    for name in ("faber", "numba"):
        rows = [r for r in runs if r["competitor"] == name and r.get("validity", {}).get("valid")]
        samples = [v for row in rows for v in row["warm_nanoseconds"]]
        if samples:
            result["competitors"][name] = {"count": len(samples), "min_ns": min(samples),
                "median_ns": statistics.median(samples), "max_ns": max(samples)}
        good = good and len(rows) == processes
    if good:
        result["faber_over_numba_median_time"] = result["competitors"]["faber"]["median_ns"] / result["competitors"]["numba"]["median_ns"]
    else:
        result["classification"] = "invalid"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=("smoke", "medium", "large"), default="medium")
    parser.add_argument("--threads", type=int, choices=(1, 2, 4, 8), default=2)
    parser.add_argument("--partitions", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--placement", choices=("shared", "private-local", "private-process"), default="shared")
    parser.add_argument("--processes", type=int, default=3)
    parser.add_argument("--seconds", type=int, default=240, help="total session budget, 5..240 seconds")
    parser.add_argument("--windows", type=int, default=5)
    args = parser.parse_args()
    if not 5 <= args.seconds <= 240:
        parser.error("session budget must be 5..240 seconds")
    if not 2 <= args.processes <= 4 or not 1 <= args.windows <= 7:
        parser.error("use 2..4 fresh processes and 1..7 windows")
    if args.placement != "shared" and (args.threads < 2 or args.partitions != 2):
        parser.error("two-endpoint cluster cases require --partitions 2 and even thread budget")
    manifest = tomllib.loads((SCENARIO / "case.toml").read_text())
    batch, length = (int(x) for x in manifest["perf"]["sizes"][args.size]["parameters"].split())
    size = {"name": args.size, "batch": batch, "length": length}
    destination = OUT / "parallel/runs" / f"{time.time_ns()}-{args.size}-t{args.threads}-p{args.partitions}-{args.placement}"
    destination.mkdir(parents=True)
    data = destination / "input.txt"
    fixture(data, size["batch"], size["length"])
    inputs = prepare_inputs(data, destination / "inputs")
    oracle = expected(data)
    package = SCENARIO / "parallel/faber"
    if args.size != "smoke":
        package = package / args.size
    compiler = ROOT / "target/release/faber"
    python = OUT / "venv/bin/python"
    identity = integration_identity()
    receipt = {"schema_version": 1, "scenario": "numba-integer-dot-secondary-parallel",
        "size": size, "threads": args.threads, "partitions": args.partitions,
        "placement": args.placement, "processes_per_competitor": args.processes,
        "windows_per_process": args.windows, "compiler_sha256": sha(compiler),
        **identity,
        "scenario_git_status": subprocess.check_output(["git", "status", "--short", "--", SCENARIO], cwd=ROOT, text=True),
        "source_sha256": {str(p.relative_to(SCENARIO)): sha(p)
                           for p in [SCENARIO / "common.py",
                                     *sorted((SCENARIO / "parallel").rglob("*"))]
                           if p.is_file()},
        "input_sha256": sha(data), "binary_sha256": {p.name: sha(p) for p in inputs.iterdir()},
        "oracle": oracle, "instrumentation": "Faber file stats enabled; timings use program SAMPLE intervals, not diagnostic function timings",
        "boundaries": "complete new scratch/output allocation, product lanes, grouped reduction, synchronization/readback and fresh host result; inputs resident after warmup",
        "first_output_note": "CLI output can be buffered; raw delivery timestamps are not cold startup metrics",
        "limitations": ["CPU device MIR is interpreted", "grouped reduction is whole-call on one CPU worker", "no reserved quiet host window", "cluster RSS is coordinator-only"],
        "reproduction": f"target/performance/numba-integer-dot/venv/bin/python bench-gpu/numba-integer-dot/parallel/bench.py --size {args.size} --threads {args.threads} --partitions {args.partitions} --placement {args.placement} --processes {args.processes} --windows {args.windows} --seconds {args.seconds}",
        "runs": []}
    deadline = time.monotonic() + args.seconds
    try:
        for pair in range(args.processes):
            for name in (("faber", "numba") if pair % 2 == 0 else ("numba", "faber")):
                directory = destination / f"{pair}-{name}"
                directory.mkdir()
                temporary = directory / "tmp"
                temporary.mkdir()
                env = dict(THREAD_ENV, NUMBA_NUM_THREADS=str(args.threads), TMPDIR=str(temporary))
                if name == "faber":
                    command = [compiler, "run", package, "--device", "cpu", "--threads", str(args.threads),
                               "--partitions", str(args.partitions), "--stats-file", directory / "stats.json"]
                    if args.placement != "shared":
                        config = prepare_topology(ROOT, directory, args.threads, args.placement)
                        command = [compiler, "run", package, "--device", "cpu", "--cluster", config, "--stats-file", directory / "stats.json"]
                    command += ["--", inputs, str(args.windows)]
                else:
                    command = [python, "-u", SCENARIO / "parallel/baseline.py", inputs,
                               directory / "environment.json", str(args.windows), str(args.threads)]
                remaining = deadline - time.monotonic()
                if remaining < 1:
                    raise TimeoutError("secondary benchmark exhausted its declared session budget")
                row = {"competitor": name, "pair": pair, "host_before": host_state()}
                receipt["runs"].append(row)
                observed, text = execute(command, directory, size["batch"], min(90, remaining), env=env)
                row.update(observed)
                row["host_after"] = host_state()
                if row["exit_status"] or row["timeout"]:
                    raise ValueError("competitor failed or timed out")
                if name == "faber":
                    stats = json.loads((directory / "stats.json").read_text())
                    row["warm_nanoseconds"] = device_output(text, oracle, args.windows, stats)
                    row["execution"] = validate_device(stats, args.threads, args.partitions, args.placement, receipt["compiler_sha256"])
                else:
                    row["warm_nanoseconds"] = parse_output(text, oracle, args.windows)
                    metadata = json.loads((directory / "environment.json").read_text())
                    if metadata["numba_threads_after_warmup"] != args.threads or not metadata["qos_matching"]["matched"]:
                        raise ValueError("Numba pool budget/utility priority not verified")
                    row["execution"] = metadata
                row["validity"] = assess_run(row["host_before"], row["host_after"], row["warm_nanoseconds"])
                if not row["peak_rss_bytes"]:
                    row["validity"] = {"valid": False, "classification": "invalid", "reasons": ["missing process memory evidence"]}
                print(f"{args.size} t{args.threads} p{args.partitions} {args.placement}: pair{pair} {name} {row['host_before']['power_source']}→{row['host_after']['power_source']}", flush=True)
    except Exception as error:
        receipt["failure"] = f"{type(error).__name__}: {error}"
        if receipt["runs"] and "host_after" not in receipt["runs"][-1]:
            receipt["runs"][-1]["host_after"] = host_state()
    receipt["summary"] = summarize(receipt["runs"], args.processes)
    if "failure" in receipt:
        receipt["summary"]["classification"] = "invalid"
        receipt["summary"].pop("faber_over_numba_median_time", None)
    (destination / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(destination / "receipt.json")
    if receipt["summary"]["classification"] == "invalid":
        print(receipt.get("failure", "invalid metadata"), file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
