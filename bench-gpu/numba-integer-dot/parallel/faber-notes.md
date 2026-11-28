# Parallel Faber CPU-device route

The three real Faber packages are `parallel/faber/` (smoke), `parallel/faber/medium/`, and `parallel/faber/large/`. They read the parent-prepared directory format: `shape.txt`, little-endian signed int32 `a.i32`, and little-endian signed int32 `b.i32`. The packages verify the shape in `shape.txt` and decode the raw arrays with `↦ tensor<i32, [...]> via le`.

Each package uses the admitted two-pass dot pattern from `corpus-product/kernel-dot-product/src/main.fab`:

1. A `thread lane` kernel multiplies each i32 matrix element by the matching i32 vector element and stores the exact product into an i64 scratch tensor.
2. A grouped `reduce via sum ... per row thread lane` returns one i64 sum for each row.

The smoke and medium lengths are not multiples of the threaded reduction's 32 element alignment. The scratch uses the next power-of-two extent: 33→64, 8191→8192, and 131072→131072. `empty` zero-initializes the scratch, so the unfilled tail contributes exact zeros. The CPU kernel checker retains checked index access for the padded output in smoke and medium; it reports `WARN033:unproven_kernel_index`. No bounds checks were removed.

`dot_rows` allocates fresh product and output tensors for every call, dispatches the device region, and flattens the completed sums into a fresh host list before it returns. The benchmark loop starts its end timestamp after this call, so the intended timed boundary includes scratch/output allocation, kernel dispatch, synchronization/readback, and usable output materialization. Input file reads and byte decoding remain outside that interval.

## Shape limitation found

A single dynamic-shape version using `let size B`, `N`, and a runtime padded `P` fails checking the grouped reduction with `SEM010:reducta_group_extent_unknown`; replacing the explicit grouped reduction with `products.sum(axis 1)` gives the same type error. The smoke, medium, and large entries therefore use separate literal shapes. The check also reports checked `WARN033` indexing for the padded product rows in smoke/medium. The large shape has no padding.

## CPU placement facts

- Source `thread lane` clauses describe the logical work items. `--device cpu --threads 2` supplies a two-worker CPU pool; the smoke and medium proofs used one logical partition.
- The live CPU runtime uses one worker pool shared across CPU partitions. `--partitions` divides workgroups into contiguous logical ranges; it does not add CPU workers. This candidate uses one partition.
- `crates/faber/src/package/device/cpu_engine.rs` identifies the CPU device engine as interpreted device-form MIR. This is a CPU-device secondary route, not the native Rust application path.
- `faber check --device cpu` advises that `sum_rows` runs as one sequential whole-call CPU worker. The product lane kernel is workgroup-scheduled; this pass does not establish that the full dot reduction runs concurrently or yields a speedup.
- The cluster CLI is a separate explicit CPU topology and worker-process route. It was not used here. Owned-slab storage is distinct from workgroup scheduling. The live test `a_launch_that_binds_a_slab_is_refused_before_any_child_runs` in `crates/radix-device-core/src/span_slab_test.rs` verifies the current `slab_buffer_in_launch` refusal before any child executes; it does not say that ordinary contiguous workgroup ranges are unavailable.

## Checks and correctness

Compiler used: `target/release/faber` 1.18.1, SHA256
`39a98618228ee436e7c9a460716f99ed23ec1a706d8ad2bb01b895073fc112c8`.

All three packages passed these device-aware checks. Smoke and medium also ran on the CPU device with two workers. No large execution, timing window, benchmark, or compiler build was run.

```sh
target/release/faber check bench-gpu/numba-integer-dot/parallel/faber --device cpu
target/release/faber check bench-gpu/numba-integer-dot/parallel/faber/medium --device cpu
target/release/faber check bench-gpu/numba-integer-dot/parallel/faber/large --device cpu
timeout 30 target/release/faber run --device cpu --threads 2 --stats-file target/performance/numba-integer-dot/parallel/binary-smoke-stats.json bench-gpu/numba-integer-dot/parallel/faber -- target/performance/numba-integer-dot/parallel/inputs/smoke 0 > target/performance/numba-integer-dot/parallel/binary-smoke.stdout 2> target/performance/numba-integer-dot/parallel/binary-smoke.stderr
timeout 30 target/release/faber run --device cpu --threads 2 bench-gpu/numba-integer-dot/parallel/faber/medium -- target/performance/numba-integer-dot/parallel/inputs/medium 0 > target/performance/numba-integer-dot/parallel/binary-medium.stdout 2> target/performance/numba-integer-dot/parallel/binary-medium.stderr
```

The independent checker inputs `smoke-binary-oracle-input.txt` and `medium-binary-oracle-input.txt` were reconstructed from the exact parent-provided binary directories and shape headers. It validates the scenario bounds, distinct rows, and every result using arbitrary-precision Python sums. It reported 4 smoke outputs and 16 medium outputs correct.

```sh
PYTHONDONTWRITEBYTECODE=1 target/performance/numba-integer-dot/venv/bin/python -c 'import sys; sys.path.insert(0,"bench-gpu/numba-integer-dot"); from check import check; print(check("target/performance/numba-integer-dot/parallel/smoke-binary-oracle-input.txt", "target/performance/numba-integer-dot/parallel/binary-smoke-results.txt"))'
PYTHONDONTWRITEBYTECODE=1 target/performance/numba-integer-dot/venv/bin/python -c 'import sys; sys.path.insert(0,"bench-gpu/numba-integer-dot"); from check import check; print(check("target/performance/numba-integer-dot/parallel/medium-binary-oracle-input.txt", "target/performance/numba-integer-dot/parallel/binary-medium.stdout"))'
```

The stats-enabled smoke stdout retains the original numeric prefix and the two known CLI suffix lines (`device: dispatched (measured)` and `device: peak allocated … bytes`). The command below reconstructs ASCII oracle inputs from the exact parent-provided little-endian arrays and verifies the full suffix against the stats receipt before writing the result prefix for `check.py`. The unmodified stdout and stderr remain under the parallel target directory.

```sh
PYTHONDONTWRITEBYTECODE=1 target/performance/numba-integer-dot/venv/bin/python - <<'PY'
from pathlib import Path
import json
import re
import struct
root = Path("target/performance/numba-integer-dot/parallel")
for name in ("smoke", "medium"):
    directory = root / "inputs" / name
    batch, length = map(int, (directory / "shape.txt").read_text().splitlines())
    b = struct.unpack(f"<{length}i", (directory / "b.i32").read_bytes())
    a = struct.unpack(f"<{batch * length}i", (directory / "a.i32").read_bytes())
    (root / f"{name}-binary-oracle-input.txt").write_text(
        "\n".join(map(str, (batch, length, *b, *a))) + "\n")
    if name == "smoke":
        lines = (root / "binary-smoke.stdout").read_text().splitlines()
        assert lines[batch] == "device: dispatched (measured)"
        peak = re.fullmatch(r"device: peak allocated ([0-9]+) bytes", lines[batch + 1])
        stats = json.loads((root / "binary-smoke-stats.json").read_text())
        assert peak and len(lines) == batch + 2
        assert int(peak.group(1)) == stats["device"]["runtime"]["peak_allocated_bytes"]
        (root / "binary-smoke-results.txt").write_text("\n".join(lines[:batch]) + "\n")
        runtime = stats["device"]["runtime"]
        cpu = runtime["cpu_partitions"]
        print("workers/partitions:", cpu["workers"], cpu["partitions"])
        print("uploads/downloads:", stats["device"]["uploads"], stats["device"]["uploaded_bytes"], stats["device"]["downloads"], stats["device"]["downloaded_bytes"])
        print("waits/submissions:", runtime["blocking_wait_count"], runtime["command_submit_count"])
        print("launch entries:", [(e["entry"], e["scheduled_workgroups"], e["completed_workgroups"]) for e in cpu["entries"]])
PY
```

The smoke and medium checker commands printed `4` and `16`. The stats receipt records two CPU workers, one partition, four uploads totaling 2,740 bytes, one download of 32 bytes, two blocking waits, two submissions, and launch entries `k0` (2 workgroups), `k1` (4), and `k1_combine` (4). CPU shared-store host/device transfer-byte counters are zero.

No workload timing samples were collected. No source outside `parallel/faber/**` and this notes file was edited; no Git operation was run.
