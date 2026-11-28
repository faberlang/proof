"""Fresh-process baseline with the same timing boundary and protocol as Faber.

Usage: worker.py <n> <samples>. Prints `samples + 1` blocks of one elapsed
nanoseconds line followed by all n output values, then one consuming-token
line. Input construction is untimed; each timed solve allocates a fresh
output, adds, and performs one consuming middle read.
"""
import sys
import time

from solve import add, make_inputs


def main():
    if len(sys.argv) != 3:
        raise SystemExit('expected n samples')
    n, samples = int(sys.argv[1]), int(sys.argv[2])
    if n < 1 or samples < 0:
        raise SystemExit('n must be at least 1 and samples nonnegative')
    a, b = make_inputs(n)
    middle = n // 2
    token = 0.0
    for _ in range(samples + 1):
        started = time.perf_counter_ns()
        o = add(a, b)
        token += float(o[middle])
        elapsed = time.perf_counter_ns() - started
        print(elapsed)
        for value in o.tolist():
            print(value)
    print(token)


if __name__ == '__main__':
    main()
