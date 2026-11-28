"""Fresh-process baseline with the same timing boundary and protocol as Faber.

Usage: worker.py <n> <samples>. Input construction is untimed; each timed
solve is one complete np.dot reduction. Prints `samples + 1` blocks of one
elapsed-nanoseconds line and the dot value.
"""
import sys
import time

from solve import dot, make_inputs


def main():
    if len(sys.argv) != 3:
        raise SystemExit('expected n samples')
    n, samples = int(sys.argv[1]), int(sys.argv[2])
    if n < 1 or samples < 0:
        raise SystemExit('n must be at least 1 and samples nonnegative')
    a, b = make_inputs(n)
    for _ in range(samples + 1):
        started = time.perf_counter_ns()
        value = dot(a, b)
        elapsed = time.perf_counter_ns() - started
        print(elapsed)
        print(float(value))


if __name__ == '__main__':
    main()
