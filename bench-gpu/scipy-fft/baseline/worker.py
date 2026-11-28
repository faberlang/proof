"""Fresh-process SciPy timing worker; same wire protocol as the Faber package."""
import math
import sys
import time

import numpy as np
from run import transform


WORKER_CHOICES = (1, 2, 4, 8)


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if len(args) not in (3, 4):
        raise ValueError("usage: worker.py INPUT WINDOWS REPETITIONS [WORKERS]")
    input_path = args[0]
    windows, repetitions = map(int, args[1:3])
    workers = int(args[3]) if len(args) == 4 else 1
    if workers not in WORKER_CHOICES:
        raise ValueError(f"workers must be one of {WORKER_CHOICES}, got {workers}")
    lines = open(input_path).read().splitlines()
    batch, length = map(int, lines[:2])
    if batch <= 0 or length <= 0 or length & (length - 1) or windows < 0 or repetitions <= 0:
        raise ValueError('invalid dimensions or repetition count')
    data = np.asarray(lines[2:], dtype=np.float64).reshape(batch, length)
    if not np.isfinite(data).all():
        raise ValueError('non-finite input')
    start = time.perf_counter_ns()
    result = transform(data, workers=workers)
    end = time.perf_counter_ns()
    touch = 0.0
    if windows:
        print(f'F,{(end-start)/1e9:.17g}')
    for window in range(windows):
        start = time.perf_counter_ns()
        for _ in range(repetitions):
            result = transform(data, workers=workers)
            touch += float(result.real[0, 0])
        end = time.perf_counter_ns()
        print(f'T,{window},{(end-start)/1e9/repetitions:.17g}')
    if not math.isfinite(touch):
        raise ValueError('non-finite consumption')
    if windows:
        print(f'C,{touch:.17g}')
    for row in range(batch):
        for k in range(length):
            z = result[row, k]
            print(f'{row},{k},{z.real:.17g},{z.imag:.17g}')


if __name__ == '__main__':
    main()
