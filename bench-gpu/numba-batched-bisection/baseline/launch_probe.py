#!/usr/bin/env python3
"""Fit Numba parallel dispatch fixed cost and incremental lane work."""
import argparse
import json
import statistics
import time
import numba
import numpy as np
from numba import njit, prange


@njit(parallel=True)
def launch_probe(out, count):
    for _ in range(count):
        for i in prange(out.size):
            out[i] = out[i] * 0.5 + 0.25


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--threads', type=int, default=18)
    parser.add_argument('--repeats', type=int, default=2)
    args = parser.parse_args()
    numba.set_num_threads(args.threads)
    xs, ys = [], {1: [], 12: []}
    for count in (8, 16, 32):
        xs.append(count)
        for width in (1, 12):
            out = np.full(width, 0.5, dtype=np.float32)
            launch_probe(out, 1)  # compile/warm before measurement
            samples = []
            for _ in range(args.repeats):
                start = time.perf_counter_ns()
                launch_probe(out, count)
                elapsed = time.perf_counter_ns()-start
                if not np.all(out == np.float32(0.5)):
                    raise AssertionError('calibration probe output corrupted')
                samples.append(elapsed)
            ys[width].append(statistics.median(samples))
    def slope(values):
        xm = statistics.mean(xs)
        ym = statistics.mean(values)
        return sum((x-xm)*(y-ym) for x, y in zip(xs, values))/sum((x-xm)**2 for x in xs)
    fixed = slope(ys[1])
    print(json.dumps({'fixed_ns_per_launch': fixed,
                      'incremental_ns_per_lane': (slope(ys[12])-fixed)/11,
                      'probe_launches': xs, 'probe_wall_ns': ys,
                      'threads': args.threads,
                      'interpretation': 'width-1 parallel probe slope estimates dispatch plus one lane'}))


if __name__ == '__main__':
    main()
