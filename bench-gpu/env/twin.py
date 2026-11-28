"""Host for Python tier scripts: runs under a pinned uv environment.

    <env python> -P gpuperf/twin.py <twin script> <request.json>

This file is standard library only and is executed directly, so it also runs
without ML packages (the unit tests drive it with a pure-Python twin). A twin
script is authored independently of the Faber source and defines:

    setup(request) -> state        build inputs and compile/trace; request["params"],
                                   request["dtype"], request["perturb"] (True: apply one
                                   deliberate wrong term so prove-broken can see the oracle red)
    step(state)                    one rep, queued asynchronously where the framework allows
    sync(state)                    block until the device finished every queued rep
                                   (mx.eval / torch.mps.synchronize / torch.cuda.synchronize)
    output(state) -> bytes         verify mode: the full output vector, raw little-endian
    oracle(request) -> bytes       oracle mode only: the NumPy f64 reference vector
    versions() -> dict             framework versions (optional)
    NUMERIC_MODE = "safe"|"fast"   recorded, never gated (optional)
    NOTES = {...}                  precision notes: TF32/bf16 off, fast-math defaults (optional)

Modes (request["mode"]): oracle, verify, time. In time mode the cost order is
import, setup, one first call (cold, includes JIT/compile), `warmup` reps, then
`windows` windows of `reps` reps, each closed by sync(). Output is one framed
line `gpu-perf: result <json>`.
"""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import sys
import time

PROTOCOL = "gpu-perf-worker-v1"


def _load(path: str):
    spec = importlib.util.spec_from_file_location("gpu_perf_twin", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write(path: str, data: bytes) -> None:
    with open(path, "wb") as handle:
        handle.write(data)


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("usage: twin.py <twin script> <request.json>", file=sys.stderr)
        return 2
    script, request_path = argv[1], argv[2]
    with open(request_path, encoding="utf-8") as handle:
        request = json.load(handle)
    mode = request["mode"]
    result: dict = {"protocol": PROTOCOL, "mode": mode}
    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))  # helpers beside the twin script

    started = time.perf_counter_ns()
    module = _load(script)
    result["import_ns"] = time.perf_counter_ns() - started

    if mode == "oracle":
        _write(request["out_path"], module.oracle(request))
    else:
        started = time.perf_counter_ns()
        state = module.setup(request)
        result["setup_ns"] = time.perf_counter_ns() - started
        started = time.perf_counter_ns()
        module.step(state)
        module.sync(state)
        result["first_call_ns"] = time.perf_counter_ns() - started
        if mode == "verify":
            _write(request["out_path"], module.output(state))
        elif mode == "time":
            for _ in range(request["warmup"]):
                module.step(state)
            module.sync(state)
            reps = request["reps"]
            windows = []
            for _ in range(request["windows"]):
                started = time.perf_counter_ns()
                for _ in range(reps):
                    module.step(state)
                module.sync(state)
                windows.append(time.perf_counter_ns() - started)
            result["windows_ns"] = windows
            result["reps_per_window"] = reps
        else:
            raise ValueError(f"unknown mode {mode!r}")

    versions = {"python": platform.python_version()}
    if hasattr(module, "versions"):
        versions.update(module.versions())
    result["versions"] = versions
    result["numeric_mode"] = getattr(module, "NUMERIC_MODE", "unknown")
    result["notes"] = getattr(module, "NOTES", {})
    print("gpu-perf: result " + json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
