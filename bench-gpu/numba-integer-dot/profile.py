#!/usr/bin/env python3
"""Sample repeated native Faber work at a bounded elapsed delay; no timing claims."""
import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time

sys.dont_write_bytecode = True
from common import ROOT, SCENARIO, OUT, THREAD_ENV, host_state, sha
from benchmark import parse_output
from check import expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", help="prepared Faber native artifact to sample directly")
    parser.add_argument("--compiler", default=str(ROOT / "target/debug/faber"))
    parser.add_argument("--windows", type=int, default=50)
    parser.add_argument("--delay", type=float, default=4)
    args = parser.parse_args()
    if not 1 <= args.windows <= 1000 or not 0 <= args.delay <= 8:
        parser.error("use 1..1000 windows and 0..8 seconds sampling delay")
    destination = OUT / "profiles" / str(time.time_ns())
    destination.mkdir(parents=True)
    fixture = OUT / "large/input.txt"
    oracle = expected(fixture)
    command = [args.compiler, "run", str(SCENARIO / "faber"),
               "--target", "clif-jit", "--", str(fixture), str(args.windows)]
    if args.executable:
        command = [args.executable, str(fixture), str(args.windows)]
    before = host_state()
    launched = time.monotonic()
    rows = []
    expired = threading.Event()
    with (destination / "stderr.txt").open("w") as error:
        process = subprocess.Popen(command, cwd=ROOT, env=THREAD_ENV, stdout=subprocess.PIPE,
                                   stderr=error, text=True, start_new_session=True)

        def consume():
            for line in process.stdout:
                rows.append(line)
            process.stdout.close()

        def kill():
            expired.set()
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

        reader = threading.Thread(target=consume)
        timer = threading.Timer(25, kill)
        reader.start()
        timer.start()
        try:
            # CLI output can be buffered until execution ends. Sample by elapsed
            # launch time instead; the repeated large workload runs ~8 seconds.
            time.sleep(max(0, args.delay - (time.monotonic() - launched)))
            if process.poll() is not None:
                raise RuntimeError("process ended before sampling")
            started = time.monotonic()
            sampler = subprocess.run(["/usr/bin/sample", str(process.pid), "3", "1", "-file",
                                      str(destination / "sample.txt")], cwd=ROOT,
                                     capture_output=True, text=True, timeout=8)
            (destination / "sample-command.txt").write_text(sampler.stdout + sampler.stderr)
            status = process.wait(timeout=12)
            reader.join(timeout=2)
            text = "".join(rows)
            (destination / "stdout.txt").write_text(text)
            samples = parse_output(text, oracle, args.windows)
            receipt = {"purpose": "stack attribution only; sampling perturbs execution",
                       "sampling_delay_seconds": args.delay, "sampling_duration_seconds": 3,
                       "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                       "compiler_sha256": sha(args.compiler),
                       "executable_sha256": sha(args.executable) if args.executable else None,
                       "profile_script_sha256": sha(__file__), "input_sha256": sha(fixture),
                       "faber_source_sha256": sha(SCENARIO / "faber/src/main.fab"),
                       "command": command, "pid": process.pid, "exit_status": status,
                       "sampler_status": sampler.returncode, "timeout": expired.is_set(),
                       "seconds_after_sampling_started": time.monotonic() - started,
                       "vectors_validated": args.windows + 1, "warm_nanoseconds": samples,
                       "host_before": before, "host_after": host_state()}
            (destination / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
            print(destination)
            if status or sampler.returncode or expired.is_set():
                raise RuntimeError("profile run failed; inspect preserved logs")
        finally:
            timer.cancel()
            timer.join()
            if process.poll() is None:
                kill()
                process.wait()
            reader.join(timeout=2)


if __name__ == "__main__":
    main()
