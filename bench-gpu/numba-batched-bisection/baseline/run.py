#!/usr/bin/env python3
"""Warm Numba prange baseline for the full 12-search mode-1 workload."""
import argparse
import json
import statistics
import time
import numba
import numpy as np
import llvmlite
from sweep_numba import bisect, bisect_output, env_table, ocv_tables, param_table, phase_table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--samples', type=int, default=7)
    parser.add_argument('--receipt')
    parser.add_argument('--threads', type=int, default=18)
    parser.add_argument('--repetitions', type=int, default=1)
    args = parser.parse_args()
    if args.samples < 1 or args.threads < 1 or args.repetitions < 1:
        parser.error('--samples, --threads and --repetitions must be positive')
    numba.set_num_threads(args.threads)
    prm, ph = param_table(), phase_table()
    ocv_soc, ocv_volts = ocv_tables()
    env = env_table()
    # Compilation and runtime initialization are excluded from warm samples.
    bisect(prm, ph, ocv_soc, ocv_volts, env)
    samples = []
    for _ in range(args.samples):
        batch = []
        for _ in range(args.repetitions):
            start = time.perf_counter_ns()
            answers = bisect(prm, ph, ocv_soc, ocv_volts, env)
            batch.append(time.perf_counter_ns() - start)
        samples.append(batch)
    print(bisect_output(prm, ph, ocv_soc, ocv_volts, env), end='')
    receipt = {'route': 'numba-prange-cpu', 'launch_count_per_solve': 8,
               'lane_probes_per_solve': 108, 'repetitions_per_sample': args.repetitions,
               'samples_ns': samples,
               'median_s_per_solve': statistics.median(x for batch in samples for x in batch)/1e9,
               'warmup': 'one complete bisect; Numba compilation excluded',
               'python': __import__('platform').python_version(),
               'numpy': np.__version__, 'numba': numba.__version__,
               'llvmlite': llvmlite.__version__, 'numba_threads': numba.get_num_threads(),
               'answer_count': len(answers)}
    if args.receipt:
        with open(args.receipt, 'w') as stream:
            json.dump(receipt, stream, indent=2)
            stream.write('\n')
    print('== benchmark', file=__import__('sys').stderr)
    print(json.dumps(receipt), file=__import__('sys').stderr)


if __name__ == '__main__':
    main()
