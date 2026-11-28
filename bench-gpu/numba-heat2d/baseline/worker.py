"""Fresh-process baseline, same complete-result timing boundary as Faber."""
import sys
import time
from solve import complete

rows, cols, steps, samples = map(int, sys.argv[1:])
for sample in range(samples + 1):
    started = time.perf_counter_ns()
    output = complete(rows, cols, steps)
    elapsed = time.perf_counter_ns() - started
    print(elapsed)
    for value in output:
        print(int(value))
    del output
