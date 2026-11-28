#!/usr/bin/env python3
"""Print pinned native numeric-stack and threading-backend configuration."""
import contextlib
import io
import json
import platform

import llvmlite
import numba
import numpy as np
from numba import njit, prange


@njit(parallel=True)
def initialize_threading_layer(values):
    for i in prange(values.size):
        values[i] = i


values = np.empty(16, dtype=np.int64)
initialize_threading_layer(values)
configuration = io.StringIO()
with contextlib.redirect_stdout(configuration):
    np.show_config()
print(json.dumps({
    "python": platform.python_version(),
    "machine": platform.machine(),
    "numba": numba.__version__,
    "numba_threads": numba.get_num_threads(),
    "numba_threading_layer": numba.threading_layer(),
    "llvmlite": llvmlite.__version__,
    "llvm": llvmlite.binding.llvm_version_info,
    "numpy": np.__version__,
    "numpy_show_config": configuration.getvalue(),
}, indent=2, default=list))
