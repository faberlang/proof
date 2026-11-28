#!/usr/bin/env python3
"""Targeted diagnostic launch phases, not a performance acceptance benchmark.

Build faber once, then:
  python3 bench-gpu/device-launch-latency/measure.py --faber "$CARGO_TARGET_DIR/debug/faber" --output /tmp/launch-phases.json

Fresh processes rotate CPU (1/4/18 workers) and Metal after one discarded warmup.
Each retained run checks its complete stdout against the reference oracle, outside
its process timer. Stats arm Metal GPU sampling and perturb small launches; the
separate uninstrumented runs establish the wall-time distribution, not a speedup.
Raw stats and output are kept alongside the JSON report. No suite is discovered.
"""

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PROBE = Path(__file__).with_name("probe.fab")
DRONE = ROOT / "simulations/drone-mission/src/sweep.fab"
CONTEXTS = [("cpu", 1), ("cpu", 4), ("cpu", 18), ("metal", None)]


def normalized(stdout):
    # Stats-file runs prepend three human device receipts to stdout. Preserve every
    # program row (including the complete drone summary), but not those receipts or
    # the drone's own elapsed-time section.
    program = "\n".join(line for line in stdout.splitlines() if not line.startswith((
        "device: dispatched (measured)", "device: launches ", "device: peak allocated ",
    )))
    return program.split("== time\n", 1)[0].strip()


def run(faber, source, args, device, threads=None, stats=None):
    command = [str(faber), "run", "--device", device]
    if threads is not None:
        command += ["--threads", str(threads)]
    if stats is not None:
        command += ["--stats-file", str(stats)]
    command += [str(source), "--", *map(str, args)]
    started = time.perf_counter_ns()
    result = subprocess.run(command, capture_output=True, text=True, timeout=90, cwd=ROOT)
    wall_ns = time.perf_counter_ns() - started
    if result.returncode:
        raise RuntimeError(f"{command}: {result.returncode}\n{result.stderr}\n{result.stdout}")
    return result, wall_ns


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faber", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=5)
    options = parser.parse_args()
    if options.repetitions < 1:
        parser.error("repetitions must be positive")
    faber = options.faber.resolve()
    output = options.output.resolve()
    raw = output.with_suffix(".runs")
    raw.mkdir(parents=True, exist_ok=True)
    report = {
        "host": platform.platform(),
        "load_start": os.getloadavg(),
        "faber_sha256": hashlib.sha256(faber.read_bytes()).hexdigest(),
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "cases": [],
    }
    # The probe's fixed point is exactly 0.5. No interpreter is timed. The drone oracle
    # is checked once and never used as a timing baseline.
    drone_oracle, _ = run(faber, DRONE, [1, 1], "reference")
    scenarios = [(f"probe-{width}-{count}", PROBE, [count, width], "0.5")
                 for width in [12, 24] for count in [1, 1000]]
    scenarios += [("drone-bisection", DRONE, [1, 5], normalized(drone_oracle.stdout))]
    for name, source, args, expected in scenarios:
        rows = {context: [] for context in CONTEXTS}
        for context in CONTEXTS:
            warmup, _ = run(faber, source, args, *context)
            if normalized(warmup.stdout) != expected:
                raise AssertionError((name, context, warmup.stdout, expected))
        # Alternate ordinary and measured processes; rotate context order to avoid
        # assigning drift to one backend. Samples stay paired, not subtracted.
        for repetition in range(options.repetitions):
            order = CONTEXTS[repetition % len(CONTEXTS):] + CONTEXTS[:repetition % len(CONTEXTS)]
            for context in order:
                device, threads = context
                label = f"{name}-{device}-{threads}-{repetition}"
                stats = raw / f"{label}.json"
                sample = {}
                for measured in ([False, True] if repetition % 2 == 0 else [True, False]):
                    result, wall_ns = run(faber, source, args, *context, stats=stats if measured else None)
                    if normalized(result.stdout) != expected:
                        raise AssertionError((label, result.stdout, expected))
                    suffix = "stats" if measured else "plain"
                    (raw / f"{label}-{suffix}.out").write_text(result.stdout)
                    (raw / f"{label}-{suffix}.err").write_text(result.stderr)
                    sample[f"{suffix}_wall_ns"] = wall_ns
                    if measured:
                        sample["device"] = json.loads(stats.read_text())["device"]
                rows[context].append(sample)
        for (device, threads), samples in rows.items():
            row = {"case": name, "device": device, "threads": threads, "samples": samples,
                   "plain_wall_median_ns": statistics.median(s["plain_wall_ns"] for s in samples)}
            report["cases"].append(row)
            print(json.dumps({key: value for key, value in row.items() if key != "samples"}), flush=True)
        output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
