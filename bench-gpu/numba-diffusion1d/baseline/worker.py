"""Fresh-process baseline, same complete-solve timing boundary as Faber."""
import sys
import time

from solve import complete


def main():
    if len(sys.argv) != 4:
        raise SystemExit('expected cells steps samples')
    cells, steps, samples = map(int, sys.argv[1:])
    if cells < 3 or steps < 0 or samples < 0:
        raise SystemExit('cells must be at least 3; steps and samples nonnegative')
    for _ in range(samples + 1):
        started = time.perf_counter_ns()
        output = complete(cells, steps)
        elapsed = time.perf_counter_ns() - started
        print(elapsed)
        for value in output:
            print(int(value))
        del output


if __name__ == '__main__':
    main()
