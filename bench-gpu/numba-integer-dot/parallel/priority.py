"""macOS utility-QoS control and observation for Numba worker threads."""
import ctypes
import platform
import time

from llvmlite import ir
import numba
import numpy as np
from numba import get_thread_id, njit, prange, types
from numba.extending import intrinsic

QOS_UTILITY = 0x11


@intrinsic
def _pthread_self(typing_context):
    signature = types.uintp()

    def codegen(context, builder, signature, args):
        return_type = context.get_value_type(signature.return_type)
        function_type = ir.FunctionType(return_type, [])
        function = builder.module.globals.get("pthread_self")
        if function is None:
            function = ir.Function(builder.module, function_type, name="pthread_self")
        return builder.call(function, [])

    return signature, codegen


@intrinsic
def _pthread_set_qos_class_self(typing_context, qos_class, relative_priority):
    signature = types.int32(types.uint32, types.int32)

    def codegen(context, builder, signature, args):
        return_type = context.get_value_type(signature.return_type)
        argument_types = [context.get_value_type(value) for value in signature.args]
        function_type = ir.FunctionType(return_type, argument_types)
        function = builder.module.globals.get("pthread_set_qos_class_self_np")
        if function is None:
            function = ir.Function(
                builder.module, function_type, name="pthread_set_qos_class_self_np"
            )
        return builder.call(function, args)

    return signature, codegen


@njit(parallel=True, fastmath=False, cache=False)
def _observe_parallel_threads(thread_ids, native_ids, set_results, qos_class):
    for index in prange(thread_ids.shape[0]):
        thread_ids[index] = get_thread_id()
        native_ids[index] = _pthread_self()
        set_results[index] = _pthread_set_qos_class_self(qos_class, 0)


def configure_main_thread_utility():
    if platform.system() != "Darwin":
        return {
            "supported": False,
            "status": "unsupported",
            "matched": False,
            "requested_class": "utility",
            "qos_class_value": QOS_UTILITY,
            "relative_priority": 0,
            "reason": "macOS pthread QoS APIs are unavailable on this platform",
        }

    thread_id = native_thread_id()
    before = thread_qos_for(thread_id)
    set_current_thread_qos(QOS_UTILITY, 0)
    after = thread_qos_for(thread_id)
    if after.get("class") != "utility" or after.get("relative_priority") != 0:
        raise RuntimeError("could not verify utility QoS on the Numba main thread")
    return {
        "supported": True,
        "status": "main-thread-configured",
        "matched": False,
        "requested_class": "utility",
        "qos_class_value": QOS_UTILITY,
        "relative_priority": 0,
        "native_pthread_id": hex(thread_id),
        "main_thread_qos_before": before,
        "main_thread_qos_after_request": after,
    }


def observe_numba_workers(worker_budget, loop_extent):
    if platform.system() != "Darwin":
        return {
            "supported": False,
            "status": "unsupported",
            "matched": False,
            "requested_class": "utility",
            "qos_class_value": QOS_UTILITY,
            "relative_priority": 0,
            "worker_budget": worker_budget,
            "loop_extent": loop_extent,
            "actual_numba_threads": numba.get_num_threads(),
            "native_worker_ids": [],
            "observed_compute_threads": None,
            "reason": "macOS pthread QoS APIs are unavailable on this platform",
        }
    if loop_extent < 1:
        raise ValueError("the production prange extent must be positive")

    thread_ids = np.empty(loop_extent, dtype=np.int64)
    native_ids = np.empty(loop_extent, dtype=np.uintp)
    set_results = np.zeros(loop_extent, dtype=np.int32)
    signature = (
        types.int64[::1], types.uintp[::1], types.int32[::1], types.uint32
    )
    compile_seconds = 0.0
    if not _observe_parallel_threads.nopython_signatures:
        started = time.perf_counter()
        _observe_parallel_threads.compile(signature)
        compile_seconds = time.perf_counter() - started

    started = time.perf_counter()
    _observe_parallel_threads(
        thread_ids, native_ids, set_results, np.uint32(QOS_UTILITY)
    )
    probe_seconds = time.perf_counter() - started
    actual_threads = numba.get_num_threads()
    if actual_threads != worker_budget:
        raise RuntimeError(
            f"requested {worker_budget} Numba workers but observed budget {actual_threads}"
        )
    if not _observe_parallel_threads.nopython_signatures:
        raise RuntimeError("Numba worker QoS probe did not compile in nopython mode")

    failures = sorted({int(value) for value in set_results if value != 0})
    if failures:
        raise RuntimeError(
            "pthread_set_qos_class_self_np failed on Numba workers: "
            + ", ".join(map(str, failures))
        )

    pairs = sorted({(int(thread), int(native)) for thread, native in zip(thread_ids, native_ids)})
    if not pairs:
        raise RuntimeError("Numba worker QoS probe observed no compute threads")
    native_worker_ids = sorted({native for _, native in pairs})
    thread_id_map = {native: thread for thread, native in pairs}
    concurrency_bound = min(worker_budget, loop_extent)
    if len(native_worker_ids) < concurrency_bound:
        raise RuntimeError(
            f"Numba worker QoS probe observed {len(native_worker_ids)} workers; "
            f"expected at least {concurrency_bound} for this prange extent"
        )

    workers = []
    for native_id in native_worker_ids:
        observed = thread_qos_for(native_id)
        if observed.get("class") != "utility" or observed.get("relative_priority") != 0:
            raise RuntimeError(
                "could not verify utility QoS for Numba worker " + hex(native_id)
            )
        workers.append({
            "numba_thread_id": thread_id_map[native_id],
            "native_pthread_id": hex(native_id),
            "qos": observed,
            "setting_applied": True,
        })

    main_thread_id = native_thread_id()
    main_after_pool = thread_qos_for(main_thread_id)
    if main_after_pool.get("class") != "utility" or main_after_pool.get("relative_priority") != 0:
        raise RuntimeError("main-thread utility QoS changed during Numba pool setup")

    return {
        "supported": True,
        "status": "matched",
        "matched": True,
        "requested_class": "utility",
        "qos_class_value": QOS_UTILITY,
        "relative_priority": 0,
        "worker_budget": worker_budget,
        "actual_numba_threads": actual_threads,
        "loop_extent": loop_extent,
        "concurrency_bound": concurrency_bound,
        "observed_compute_threads": len(native_worker_ids),
        "numba_thread_ids": sorted({thread for thread, _ in pairs}),
        "native_worker_ids": [hex(value) for value in native_worker_ids],
        "workers": workers,
        "main_thread_qos_after_pool_init": main_after_pool,
        "probe_compile_seconds": compile_seconds,
        "probe_seconds": probe_seconds,
        "observation": "distinct native pthread identities observed and set in an untimed prange probe",
    }


def native_thread_id():
    try:
        function = system_library().pthread_self
    except AttributeError as error:
        raise RuntimeError("pthread_self is unavailable") from error
    function.argtypes = []
    function.restype = ctypes.c_void_p
    value = function()
    if value is None:
        raise RuntimeError("pthread_self returned no thread identity")
    return int(value)


def thread_qos_for(thread_id):
    if platform.system() != "Darwin":
        return {"class": "unavailable", "relative_priority": None}
    try:
        function = system_library().pthread_get_qos_class_np
        function.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint),
            ctypes.POINTER(ctypes.c_int),
        ]
        function.restype = ctypes.c_int
        qos_class = ctypes.c_uint()
        relative = ctypes.c_int()
        result = int(function(
            ctypes.c_void_p(thread_id), ctypes.byref(qos_class), ctypes.byref(relative)
        ))
        if result != 0:
            return {
                "class": "unavailable",
                "relative_priority": None,
                "error": f"pthread_get_qos_class_np returned code {result}",
            }
    except (AttributeError, OSError, TypeError, ValueError) as error:
        return {"class": "unavailable", "relative_priority": None, "error": str(error)}

    names = {
        0x00: "unspecified",
        0x09: "background",
        0x11: "utility",
        0x15: "default",
        0x19: "user-initiated",
        0x21: "user-interactive",
    }
    return {
        "class": names.get(int(qos_class.value), "unknown"),
        "class_value": int(qos_class.value),
        "relative_priority": int(relative.value),
    }


def set_current_thread_qos(qos_class, relative_priority):
    try:
        function = system_library().pthread_set_qos_class_self_np
    except AttributeError as error:
        raise RuntimeError("pthread_set_qos_class_self_np is unavailable") from error
    function.argtypes = [ctypes.c_uint, ctypes.c_int]
    function.restype = ctypes.c_int
    result = int(function(qos_class, relative_priority))
    if result != 0:
        raise RuntimeError(f"pthread_set_qos_class_self_np failed with code {result}")


def system_library():
    path = "/usr/lib/libSystem.B.dylib" if platform.system() == "Darwin" else None
    try:
        return ctypes.CDLL(path) if path else ctypes.CDLL(None)
    except OSError as error:
        raise RuntimeError("system pthread library is unavailable") from error
