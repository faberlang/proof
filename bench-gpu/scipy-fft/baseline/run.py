"""Production SciPy batched FFT path; no Python scalar FFT loops."""
import json
import sys
import numpy as np
import scipy
from scipy.fft import fft

def transform(values, workers=1):
    return fft(np.asarray(values, dtype=np.float64), axis=-1, norm="backward", workers=workers)

if __name__ == "__main__":
    lines = open(sys.argv[1]).read().splitlines()
    batch, length = map(int, lines[:2])
    result = transform(np.array(lines[2:], dtype=np.float64).reshape(batch, length))
    print(json.dumps({"real": result.real.tolist(), "imag": result.imag.tolist(),
                      "numpy": np.__version__, "scipy": scipy.__version__, "workers": 1}, allow_nan=False))
