"""Fresh-process parallel baseline using the scalar worker's output format."""
import json
import os
import platform
import sys
import time

import numba

from parallel import complete
from parallel_priority import prepare_parallel_threads


def main():
    if len(sys.argv) != 5:
        raise SystemExit("expected rows cols steps samples")

    rows, cols, steps, samples = map(int, sys.argv[1:])
    if rows < 3:
        raise SystemExit("rows must be at least 3")
    if cols < 3:
        raise SystemExit("cols must be at least 3")
    if steps < 0 or samples < 1:
        raise SystemExit("steps must be nonnegative; samples must be positive")

    configured_threads = os.environ.get("NUMBA_NUM_THREADS")
    if configured_threads is None:
        raise SystemExit("NUMBA_NUM_THREADS must be set explicitly")
    configured_threads = int(configured_threads)
    if configured_threads < 1:
        raise SystemExit("NUMBA_NUM_THREADS must be positive")

    requested_policy = os.environ.get(
        "PARALLEL_QOS", "utility" if platform.system() == "Darwin" else "default"
    )
    prep_started = time.perf_counter_ns()
    worker_qos = prepare_parallel_threads(rows, configured_threads, requested_policy)
    prep_ns = time.perf_counter_ns() - prep_started

    for sample in range(samples + 1):
        started = time.perf_counter_ns()
        output = complete(rows, cols, steps)
        elapsed = time.perf_counter_ns() - started
        print(elapsed)
        for value in output:
            print(int(value))

        if sample == 1:
            actual_threads = numba.get_num_threads()
            if actual_threads != configured_threads:
                raise RuntimeError(
                    f"configured {configured_threads} Numba threads, got {actual_threads}")
            metadata = {
                "numba_version": numba.__version__,
                "requested_threads": configured_threads,
                "actual_threads": actual_threads,
                "threading_layer": numba.threading_layer(),
                "nice": os.getpriority(os.PRIO_PROCESS, 0),
                "worker_qos": worker_qos,
                "prep_ns": prep_ns,
                "cold_boundary_note": (
                    "QoS setup, Numba pool startup, and worker-probe JIT/run are outside "
                    "complete-call timers; the first complete call includes production "
                    "solver JIT compilation and execution."
                ),
                "parallel": True,
                "fastmath": False,
            }
            print("PARALLEL_METADATA " + json.dumps(metadata, sort_keys=True),
                  file=sys.stderr, flush=True)
        del output


if __name__ == "__main__":
    main()
