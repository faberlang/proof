#!/usr/bin/env python3
"""Correctness-only i64-row-sum proof for the parallel CPU route."""
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
SCENARIO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCENARIO))
from check import expected
from common import OUT, ROOT, THREAD_ENV, host_state, run, sha
from parallel.bench import device_output, parse_output, validate_device
from parallel.inputs import prepare as prepare_inputs

BATCH, LENGTH = 16, 8191
INT32_MAX = (1 << 31) - 1


def make_fixture(path):
    with Path(path).open("w") as stream:
        stream.write(f"{BATCH}\n{LENGTH}\n")
        stream.writelines("1000\n" for _ in range(LENGTH))
        for row in range(BATCH):
            sign = 1 if row % 2 == 0 else -1
            stream.write(f"{sign * (1000 - row)}\n")
            stream.writelines(f"{sign * 1000}\n" for _ in range(LENGTH - 1))


def main():
    work = OUT / "parallel/wide"
    work.mkdir(parents=True, exist_ok=True)
    fixture = work / "input.txt"
    make_fixture(fixture)
    oracle = expected(fixture)
    if len(oracle) != BATCH or not (min(oracle) < -INT32_MAX and max(oracle) > INT32_MAX):
        raise ValueError("wide fixture does not exercise signed-int32 overflow in row sums")
    inputs = prepare_inputs(fixture, work / "inputs")
    compiler, package = ROOT / "target/release/faber", SCENARIO / "parallel/faber/medium"
    receipt = {"kind": "correctness-only-wide-int64", "windows": 0, "batch": BATCH,
        "length": LENGTH, "oracle": oracle, "fixture_sha256": sha(fixture),
        "input_sha256": {p.name: sha(p) for p in inputs.iterdir()},
        "compiler_sha256": sha(compiler), "verifier_sha256": sha(__file__),
        "source_sha256": {str(p.relative_to(SCENARIO)): sha(p) for p in (
            package / "faber.toml", package / "src/main.fab", SCENARIO / "parallel/baseline.py",
            SCENARIO / "parallel/inputs.py", SCENARIO / "parallel/bench.py",
            SCENARIO / "parallel/priority.py", SCENARIO / "check.py", SCENARIO / "common.py")},
        "runs": []}
    failed = False
    for workers in (1, 4):
        for competitor in ("faber", "numba"):
            directory = work / f"{competitor}-t{workers}"
            directory.mkdir(exist_ok=True)
            stats, environment = directory / "stats.json", directory / "environment.json"
            env = dict(THREAD_ENV, NUMBA_NUM_THREADS=str(workers))
            command = ([compiler, "run", package, "--device", "cpu", "--threads", str(workers),
                        "--stats-file", stats, "--", inputs, "0"] if competitor == "faber" else
                       [OUT / "venv/bin/python", SCENARIO / "parallel/baseline.py", inputs,
                        environment, "0", str(workers)])
            before = host_state()
            error = None
            try:
                with (directory / "stdout.txt").open("w") as stdout, (directory / "stderr.txt").open("w") as stderr:
                    run(command, env=env, stdout=stdout, stderr=stderr, timeout=30)
                output = (directory / "stdout.txt").read_text()
                if competitor == "faber":
                    device_stats = json.loads(stats.read_text())
                    device_output(output, oracle, 0, device_stats)
                    route = validate_device(device_stats, workers, 1, "shared")
                else:
                    parse_output(output, oracle, 0)
                    metadata = json.loads(environment.read_text())
                    if metadata["workers_requested"] != workers or metadata["numba_threads_after_warmup"] != workers or not metadata["parallel"]:
                        raise ValueError("Numba worker pool did not match the requested budget")
                    route = {"workers_requested": workers, "workers_observed": metadata["numba_threads_after_warmup"],
                             "parallel": metadata["parallel"]}
            except Exception as exc:
                failed, error, route = True, f"{type(exc).__name__}: {exc}", None
            after = host_state()
            receipt["runs"].append({"competitor": competitor, "workers": workers,
                "directory": str(directory.relative_to(ROOT)), "host_before": before, "host_after": after, "passed": error is None, "error": error,
                "route": route, "stdout_sha256": sha(directory / "stdout.txt") if (directory / "stdout.txt").exists() else None,
                "stderr_sha256": sha(directory / "stderr.txt") if (directory / "stderr.txt").exists() else None,
                "stats_sha256": sha(stats) if stats.exists() else None,
                "environment_sha256": sha(environment) if environment.exists() else None})
            (work / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(work / "receipt.json")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
