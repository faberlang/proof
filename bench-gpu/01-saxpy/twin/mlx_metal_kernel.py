"""py-custom / MLX: a hand-written Metal kernel through mx.fast.metal_kernel.

The closest Python analogue of a generated kernel: one thread per element, one
launch per rep, no framework op on the hot path.
"""

import mlx.core as mx
import numpy as np

NUMERIC_MODE = "safe"
NOTES = {"precision": "f32 throughout; mx.fast.metal_kernel default math mode (safe)", "kernels_per_rep": "1 (custom)"}

SOURCE = """
    uint i = thread_position_in_grid.x;
    if (i < n_[0]) {
        o[i] = a_[0] * x[i] + y[i];
    }
"""


def versions():
    return {"mlx": mx.__version__}


def setup(request):
    n = request["params"]["n"]
    a = 2.02 if request["perturb"] else 2.0
    i = mx.arange(n, dtype=mx.int32)
    x = (i % 7).astype(mx.float32) * 0.25
    y = (i % 5).astype(mx.float32) * 0.5
    scalars = mx.array([a], dtype=mx.float32)
    count = mx.array([n], dtype=mx.uint32)
    mx.eval(x, y, scalars, count)
    kernel = mx.fast.metal_kernel(name="gpu_perf_saxpy", input_names=["x", "y", "a_", "n_"], output_names=["o"], source=SOURCE)
    return {"kernel": kernel, "x": x, "y": y, "a": scalars, "n": count, "size": n, "o": None}


def step(state):
    (o,) = state["kernel"](
        inputs=[state["x"], state["y"], state["a"], state["n"]],
        grid=(state["size"], 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(state["size"],)],
        output_dtypes=[mx.float32],
    )
    mx.async_eval(o)
    state["o"] = o


def sync(state):
    mx.eval(state["o"])


def output(state):
    return np.array(state["o"], dtype="<f4").tobytes()
