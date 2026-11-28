"""Production NumPy path; configuration capture is outside any future timing."""
import contextlib
import io
import json
from pathlib import Path
import platform
import sys

import numpy as np
from threadpoolctl import threadpool_info


def compute(fixture):
    a = np.asarray(fixture['a'], dtype=np.float32).reshape(fixture['m'], fixture['k'])
    b = np.asarray(fixture['b'], dtype=np.float32).reshape(fixture['k'], fixture['n'])
    c = np.matmul(a, b)  # Normal BLAS path, including result allocation.
    config = io.StringIO()
    with contextlib.redirect_stdout(config):
        np.show_config()
    return {
        'shape': list(c.shape), 'dtype': str(c.dtype), 'values': c.ravel().tolist(),
        'environment': {'python': platform.python_version(), 'numpy': np.__version__,
                        'threadpools': threadpool_info(), 'numpy_config': config.getvalue()},
    }


if __name__ == '__main__':
    print(json.dumps(compute(json.loads(Path(sys.argv[1]).read_text())), allow_nan=False))
