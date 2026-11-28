"""Set and verify QoS for the Numba process and its actual worker threads."""
import ctypes
import platform

import numba
import numpy as np
from llvmlite import ir
from numba import types
from numba.extending import intrinsic


_QOS_UTILITY = 0x11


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


@numba.njit(parallel=True, fastmath=False, cache=False)
def _observe_parallel_threads(thread_ids, native_ids, seen, set_results,
                              iteration_count, qos_class):
    for _ in numba.prange(iteration_count):
        thread_id = numba.get_thread_id()
        thread_ids[thread_id] = thread_id
        native_ids[thread_id] = _pthread_self()
        seen[thread_id] = 1
        result = 0
        if qos_class != 0:
            result = _pthread_set_qos_class_self(qos_class, 0)
        set_results[thread_id] = result


def prepare_parallel_threads(rows, requested_threads, requested_policy):
    """Start the Numba pool and explicitly apply/verify Utility when requested."""
    if requested_policy not in ("utility", "default"):
        raise ValueError("PARALLEL_QOS must be 'utility' or 'default'")
    if requested_policy == "utility" and platform.system() != "Darwin":
        raise RuntimeError("PARALLEL_QOS=utility is supported only on macOS")

    actual_threads = numba.get_num_threads()
    if actual_threads != requested_threads:
        raise RuntimeError(
            f"configured {requested_threads} Numba threads, got {actual_threads}"
        )

    main_native_id = native_thread_id()
    main_before = thread_qos_for(main_native_id)
    main_setting_applied = requested_policy == "utility"
    if main_setting_applied:
        set_current_thread_qos(_QOS_UTILITY, 0)
    main_after = thread_qos_for(main_native_id)
    if main_setting_applied and not _is_utility(main_after):
        raise RuntimeError("could not verify utility QoS on the main thread")

    thread_ids = np.full(requested_threads, -1, dtype=np.int32)
    native_ids = np.zeros(requested_threads, dtype=np.uint64)
    seen = np.zeros(requested_threads, dtype=np.int32)
    set_results = np.zeros(requested_threads, dtype=np.int32)
    qos_class = np.uint32(_QOS_UTILITY if requested_policy == "utility" else 0)
    iteration_count = max(rows - 2, requested_threads * 32)
    _observe_parallel_threads(
        thread_ids, native_ids, seen, set_results, iteration_count, qos_class
    )

    if not np.all(seen == 1):
        missing = np.flatnonzero(seen != 1).tolist()
        raise RuntimeError("Numba QoS probe missed worker thread ids: " + str(missing))
    failed_set_results = np.flatnonzero(set_results != 0).tolist()
    if failed_set_results:
        raise RuntimeError(
            "pthread_set_qos_class_self_np failed in Numba worker ids: "
            + str(failed_set_results)
        )

    observed_native_ids = [int(value) for value in native_ids]
    if len(set(observed_native_ids)) != requested_threads:
        raise RuntimeError("Numba thread ids did not map to distinct native pthreads")

    compute_threads = []
    for thread_id, native_id in zip(thread_ids, observed_native_ids):
        observed = thread_qos_for(native_id)
        setting_applied = requested_policy == "utility"
        if setting_applied and not _is_utility(observed):
            raise RuntimeError(
                "could not verify utility QoS for Numba worker " + hex(native_id)
            )
        compute_threads.append({
            "numba_thread_id": int(thread_id),
            "native_thread_id": hex(native_id),
            "observed_qos": observed,
            "setting_applied": setting_applied,
        })

    return {
        "requested_policy": requested_policy,
        "main_thread_control": (
            "pthread_set_qos_class_self_np" if main_setting_applied else "inherited"
        ),
        "main_thread_setting_applied": main_setting_applied,
        "main_thread_qos_before_pool_init": main_before,
        "main_thread_qos_after_request": main_after,
        "compute_thread_probe_extent": iteration_count,
        "compute_threads": compute_threads,
        "compute_thread_qos_observation": (
            "pthread_get_qos_class_np"
            if platform.system() == "Darwin"
            else "unsupported-on-platform"
        ),
    }


def native_thread_id():
    function = system_library().pthread_self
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
    except AttributeError as error:
        raise RuntimeError("pthread_get_qos_class_np is unavailable") from error
    function.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint),
        ctypes.POINTER(ctypes.c_int),
    ]
    function.restype = ctypes.c_int
    qos_class = ctypes.c_uint()
    relative_priority = ctypes.c_int()
    result = int(function(
        ctypes.c_void_p(thread_id),
        ctypes.byref(qos_class),
        ctypes.byref(relative_priority),
    ))
    if result != 0:
        raise RuntimeError(
            f"pthread_get_qos_class_np failed for {hex(thread_id)} with code {result}"
        )
    names = {
        0x00: "unspecified",
        0x09: "background",
        0x11: "utility",
        0x15: "default",
        0x19: "user-initiated",
        0x21: "user-interactive",
    }
    value = int(qos_class.value)
    return {
        "class": names.get(value, "unknown"),
        "class_value": value,
        "relative_priority": int(relative_priority.value),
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
        raise RuntimeError("pthread_set_qos_class_self_np failed with code " + str(result))


def system_library():
    path = "/usr/lib/libSystem.B.dylib" if platform.system() == "Darwin" else None
    try:
        return ctypes.CDLL(path) if path else ctypes.CDLL(None)
    except OSError as error:
        raise RuntimeError("system pthread library is unavailable") from error


def _is_utility(observed):
    return observed.get("class") == "utility" and observed.get("relative_priority") == 0
