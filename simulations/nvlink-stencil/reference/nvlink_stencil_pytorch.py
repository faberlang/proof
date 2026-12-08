#!/usr/bin/env python3
"""Cleaned PyTorch GPU baseline (eager + torch.compile + NCCL halo) for nvlink-stencil.

Fixes from Review #1/#2:
  - In-place strided checkerboard initialization (ZERO retained `checker` tensor,
    zero temporary int64 broadcast buffers).
  - Isolated per-(P, compiled) subprocesses so parent never holds CUDA memory.
  - N repetitions with median / min / max reporting for both GPU event span and wall time,
    plus peak allocated VRAM and optional JSON output.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time

W = 65536


def step_into(src, dst_int) -> None:
    cur = src[1:-1]
    up = src[:-2]
    dn = src[2:]
    flat = src.view(-1)
    n_int = cur.numel()
    lf = flat[W - 1 : W - 1 + n_int].view_as(cur)
    rt = flat[W + 1 : W + 1 + n_int].view_as(cur)
    avg = (up + dn + lf + rt) * 0.25
    dst_int.copy_(cur + (avg - cur) * 0.25)


def _collect_runtime_metadata(torch_mod, world_size: int, distributed_mode: bool) -> dict:
    nccl_version = None
    try:
        ver = torch_mod.cuda.nccl.version()
        if isinstance(ver, (tuple, list)):
            nccl_version = ".".join(str(x) for x in ver)
        elif ver is not None:
            nccl_version = str(ver)
    except Exception:
        nccl_version = None

    triton_version = None
    try:
        import triton
        triton_version = getattr(triton, "__version__", None)
    except Exception:
        triton_version = None

    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", str(world_size)))
    return {
        "pytorch_version": getattr(torch_mod, "__version__", None),
        "cuda_version": getattr(getattr(torch_mod, "version", None), "cuda", None),
        "nccl_version": nccl_version,
        "triton_version": triton_version,
        "world_size": world_size,
        "local_world_size": local_world_size,
        "distributed_mode": distributed_mode,
        "nccl_ib_disable": os.environ.get("NCCL_IB_DISABLE"),
        "nccl_socket_ifname": os.environ.get("NCCL_SOCKET_IFNAME"),
    }


def _worker(
    rank: int,
    world_size: int,
    port: int,
    cases: list[tuple],
    compiled: bool,
    reps: int,
    json_out: str | None,
    local_rank: int | None = None,
    distributed_mode: bool = False,
) -> None:
    import torch
    import torch.distributed as dist

    if not distributed_mode:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
    dev_idx = rank if local_rank is None else local_rank
    torch.cuda.set_device(dev_idx)
    dev = torch.device(f"cuda:{dev_idx}")
    if world_size > 1:
        try:
            dist.init_process_group(
                "nccl", init_method="env://", rank=rank, world_size=world_size, device_id=dev
            )
        except TypeError:
            dist.init_process_group("nccl", init_method="env://", rank=rank, world_size=world_size)

    runtime_meta = _collect_runtime_metadata(torch, world_size, distributed_mode)
    tag = "PyTorch compile" if compiled else "PyTorch eager  "
    records = []

    for label, total_rows, warmup, steps in cases:
        base = total_rows // world_size
        rem = total_rows % world_size
        row_start = rank * base + min(rank, rem)
        local_rows = base + (1 if rank < rem else 0)

        a = b = None
        alloc_ok = 1
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        try:
            a = torch.empty((local_rows + 2, W), dtype=torch.float64, device=dev)
            b = torch.empty((local_rows + 2, W), dtype=torch.float64, device=dev)
        except torch.cuda.OutOfMemoryError:
            alloc_ok = 0
            del a, b
            a = b = None
            torch.cuda.empty_cache()

        if world_size > 1:
            ok_t = torch.tensor([alloc_ok], dtype=torch.int64, device=dev)
            dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
            alloc_ok = int(ok_t.item())
        if alloc_ok == 0:
            if rank == 0:
                print(f"  {label:12s} P={world_size} ({tag}): OOM (alloc)", flush=True)
                records.append({
                    "label": label, "rows": total_rows, "partitions": world_size,
                    "compiled": compiled, "status": "OOM", **runtime_meta,
                })
            del a, b
            torch.cuda.empty_cache()
            continue

        if compiled:
            torch._dynamo.reset()
            fn = torch.compile(step_into)
        else:
            fn = step_into

        try:
            def reset():
                interior = a[1:-1]
                p0 = 1.0 if (row_start & 1) == 0 else -1.0
                interior[0::2, 0::2].fill_(p0)
                interior[0::2, 1::2].fill_(-p0)
                interior[1::2, 0::2].fill_(-p0)
                interior[1::2, 1::2].fill_(p0)
                a[0].copy_(a[1])
                a[-1].copy_(a[-2])

            def exchange(buf):
                if world_size == 1:
                    buf[0].copy_(buf[1])
                    buf[-1].copy_(buf[-2])
                    return
                ops = []
                if rank > 0:
                    ops.append(dist.P2POp(dist.isend, buf[1], rank - 1))
                    ops.append(dist.P2POp(dist.irecv, buf[0], rank - 1))
                else:
                    buf[0].copy_(buf[1])
                if rank + 1 < world_size:
                    ops.append(dist.P2POp(dist.isend, buf[-2], rank + 1))
                    ops.append(dist.P2POp(dist.irecv, buf[-1], rank + 1))
                else:
                    buf[-1].copy_(buf[-2])
                if ops:
                    for req in dist.batch_isend_irecv(ops):
                        req.wait()

            # Warmup (triggers Triton compile once)
            reset()
            for s in range(warmup):
                src, dst = (a, b) if (s & 1) == 0 else (b, a)
                exchange(src)
                fn(src, dst[1:-1])
            torch.cuda.synchronize(dev)
            if world_size > 1:
                dist.barrier()

            gpu_samples = []
            wall_samples = []
            checked = mm = 0
            max_err = 0.0
            for _ in range(reps):
                reset()
                torch.cuda.synchronize(dev)
                if world_size > 1:
                    dist.barrier()
                e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
                t0 = time.perf_counter()
                e0.record()
                for s in range(steps):
                    src, dst = (a, b) if (s & 1) == 0 else (b, a)
                    exchange(src)
                    fn(src, dst[1:-1])
                e1.record()
                torch.cuda.synchronize(dev)
                if world_size > 1:
                    dist.barrier()
                t1 = time.perf_counter()

                local_gpu_ms = e0.elapsed_time(e1) / steps
                wall_ms = (t1 - t0) * 1000.0 / steps
                if world_size > 1:
                    tg = torch.tensor([local_gpu_ms], dtype=torch.float64, device=dev)
                    dist.all_reduce(tg, op=dist.ReduceOp.MAX)
                    max_gpu_ms = float(tg.item())
                else:
                    max_gpu_ms = local_gpu_ms
                gpu_samples.append(max_gpu_ms)
                wall_samples.append(wall_ms)

            # Verify 21 interior seam checks on final rep
            amp = 0.5 ** steps
            final_buf = a if (steps & 1) == 0 else b
            local_checked, local_mm, local_err = 0, 0, 0.0
            for k in range(1, 8):
                for dr in (-1, 0, 1):
                    row = (k * total_rows) // 8 + dr
                    if steps + 1 <= row < total_rows - steps - 1 and row_start <= row < row_start + local_rows:
                        col = 32768 + k * 13
                        got = float(final_buf[row - row_start + 1, col].item())
                        want = (1.0 if ((row + col) & 1) == 0 else -1.0) * amp
                        err = abs(got - want)
                        local_err = max(local_err, err)
                        if err > 1e-12:
                            local_mm += 1
                        local_checked += 1

            if world_size > 1:
                st = torch.tensor([local_checked, local_mm], dtype=torch.int64, device=dev)
                dist.all_reduce(st, op=dist.ReduceOp.SUM)
                er = torch.tensor([local_err], dtype=torch.float64, device=dev)
                dist.all_reduce(er, op=dist.ReduceOp.MAX)
                checked, mm, max_err = int(st[0].item()), int(st[1].item()), float(er[0].item())
            else:
                checked, mm, max_err = local_checked, local_mm, local_err

            peak_gb = torch.cuda.max_memory_allocated(dev) / 1e9
            if world_size > 1:
                pk = torch.tensor([peak_gb], dtype=torch.float64, device=dev)
                dist.all_reduce(pk, op=dist.ReduceOp.SUM)
                peak_gb_total = float(pk[0].item())
            else:
                peak_gb_total = peak_gb
            if rank == 0:
                med_gpu = statistics.median(gpu_samples)
                med_wall = statistics.median(wall_samples)
                cells = total_rows * W
                gcells = (cells / (med_gpu / 1e3)) / 1e9
                eff_gpu = (cells * 16.0 / (med_gpu / 1e3)) / 1e9
                print(
                    f"  {label:12s} P={world_size} ({tag}): gpu={med_gpu:7.3f} ms [{min(gpu_samples):.3f}..{max(gpu_samples):.3f}] "
                    f"({gcells:6.2f} Gcells/s | {eff_gpu:7.1f} GB/s) | wall={med_wall:7.3f} ms | peak={peak_gb:.2f} GB/GPU ({peak_gb_total:.2f} GB total) | seams={checked} mm={mm} err={max_err:.1e}",
                    flush=True,
                )
                records.append({
                    "label": label, "rows": total_rows, "partitions": world_size, "compiled": compiled, "status": "ok",
                    "reps": reps, "steps": steps,
                    "gpu_ms_median": round(med_gpu, 4), "gpu_ms_samples": [round(x, 4) for x in gpu_samples],
                    "wall_ms_median": round(med_wall, 4), "wall_ms_samples": [round(x, 4) for x in wall_samples],
                    "gcells_per_s": round(gcells, 3), "eff_gb_per_s": round(eff_gpu, 2),
                    "peak_gb_per_gpu": round(peak_gb, 3), "peak_gb_total": round(peak_gb_total, 3),
                    "seams": checked, "mismatches": mm, "max_err": max_err,
                    **runtime_meta,
                })
        except torch.cuda.OutOfMemoryError:
            if rank == 0:
                print(f"  {label:12s} P={world_size} ({tag}): OOM", flush=True)
                records.append({
                    "label": label, "rows": total_rows, "partitions": world_size,
                    "compiled": compiled, "status": "OOM", **runtime_meta,
                })
            if world_size > 1:
                if rank == 0 and json_out:
                    _append_json(json_out, records)
                sys.stdout.flush()
                os._exit(0)
        except Exception as ex:
            msg = str(ex).splitlines()[0]
            if rank == 0:
                print(f"  {label:12s} P={world_size} ({tag}): ERR {msg}", flush=True)
                records.append({
                    "label": label, "rows": total_rows, "partitions": world_size,
                    "compiled": compiled, "status": "ERR", "error": msg, **runtime_meta,
                })
            if world_size > 1:
                if rank == 0 and json_out:
                    _append_json(json_out, records)
                sys.stdout.flush()
                os._exit(0)
        finally:
            del a, b
            torch.cuda.empty_cache()

    if rank == 0 and json_out:
        _append_json(json_out, records)
    if world_size > 1:
        dist.destroy_process_group()


def _append_json(path: str, records: list[dict]) -> None:
    existing = []
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                existing = json.load(f)
        except Exception:
            existing = []
    existing.extend(records)
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2)


def run_isolated(
    mode: str,
    p: int,
    port: int,
    compiled: bool,
    reps: int,
    json_out: str | None,
    rows: str | None = None,
    warmup: int | None = None,
    steps: int | None = None,
) -> None:
    cmd = [
        sys.executable, os.path.abspath(__file__),
        "--mode", mode, "--single-p", str(p), "--port", str(port), "--reps", str(reps),
    ]
    if compiled:
        cmd.append("--compiled")
    if rows is not None:
        cmd += ["--rows", rows]
    if warmup is not None:
        cmd += ["--warmup", str(warmup)]
    if steps is not None:
        cmd += ["--steps", str(steps)]
    if json_out:
        cmd += ["--json-out", json_out]
    try:
        subprocess.run(cmd, timeout=240, check=False)
    except subprocess.TimeoutExpired:
        tag = "PyTorch compile" if compiled else "PyTorch eager  "
        print(f"  mode={mode:8s} P={p} ({tag}): TIMEOUT", flush=True)


def get_cases(mode: str) -> list[tuple]:
    if mode == "rtx5070":
        return [("rows=1024", 1024, 5, 30), ("rows=4096", 4096, 5, 30), ("rows=8192", 8192, 5, 30)]
    if mode == "2x":
        return [("rows=32760", 32760, 5, 40)]
    return [("rows=32760", 32760, 5, 60)]


def build_cases(args: argparse.Namespace, ap: argparse.ArgumentParser) -> list[tuple]:
    if args.rows is not None:
        try:
            row_list = [int(x.strip()) for x in args.rows.split(",") if x.strip()]
        except ValueError as exc:
            ap.error(f"invalid --rows value {args.rows!r}: {exc}")
        if not row_list or any(r <= 0 for r in row_list):
            ap.error("--rows must list one or more positive integers")
        warmup = args.warmup if args.warmup is not None else 5
        steps = args.steps if args.steps is not None else 40
        return [(f"rows={r}", r, warmup, steps) for r in row_list]
    if args.mode == "custom":
        ap.error("--mode custom requires --rows")
    base_cases = get_cases(args.mode)
    if args.warmup is None and args.steps is None:
        return base_cases
    return [
        (
            label,
            rows,
            args.warmup if args.warmup is not None else default_warmup,
            args.steps if args.steps is not None else default_steps,
        )
        for label, rows, default_warmup, default_steps in base_cases
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["rtx5070", "2x", "b300", "custom"], default="rtx5070")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--single-p", type=int, default=0)
    ap.add_argument("--port", type=int, default=29601)
    ap.add_argument("--compiled", action="store_true", help="Use torch.compile(step_into)")
    ap.add_argument("--eager", action="store_true", help="Use eager PyTorch step_into (mutually exclusive with --compiled)")
    ap.add_argument(
        "--distributed",
        action="store_true",
        help="Multi-node distributed mode (reads RANK, LOCAL_RANK, WORLD_SIZE, MASTER_ADDR, MASTER_PORT from env)",
    )
    ap.add_argument(
        "--rows",
        type=str,
        default=None,
        help="Comma-separated grid row count(s) overriding mode defaults, e.g. '4096' or '4096,16384,32760'",
    )
    ap.add_argument("--warmup", type=int, default=None, help="Override warmup steps per case (default: 5 in custom mode)")
    ap.add_argument("--steps", type=int, default=None, help="Override timed steps per repetition (default: 40 in custom mode)")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    if args.compiled and args.eager:
        ap.error("--compiled and --eager are mutually exclusive")

    if args.distributed:
        cases = build_cases(args, ap)
        rank = int(os.environ.get("RANK", "0"))
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
        if world_size > 1:
            missing = [var for var in ("MASTER_ADDR", "MASTER_PORT") if not os.environ.get(var)]
            if missing:
                ap.error(f"--distributed with WORLD_SIZE={world_size} requires env var(s): {', '.join(missing)}")
        _worker(
            rank=rank,
            world_size=world_size,
            port=args.port,
            cases=cases,
            compiled=bool(args.compiled),
            reps=args.reps,
            json_out=args.json_out,
            local_rank=local_rank,
            distributed_mode=True,
        )
        return

    if args.single_p > 0:
        import torch.multiprocessing as mp
        cases = build_cases(args, ap)
        if args.single_p == 1:
            _worker(0, 1, args.port, cases, args.compiled, args.reps, args.json_out)
        else:
            mp.spawn(_worker, args=(args.single_p, args.port, cases, args.compiled, args.reps, args.json_out), nprocs=args.single_p, join=True)
        return

    # Validate custom args before touching nvidia-smi or json_out
    build_cases(args, ap)

    if args.json_out and os.path.exists(args.json_out):
        os.unlink(args.json_out)
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], text=True)
    n_gpus = len([line for line in out.splitlines() if line.strip()])
    compiled_variants = [True] if args.compiled else ([False] if args.eager else [False, True])
    if args.mode == "rtx5070":
        for idx, is_comp in enumerate(compiled_variants):
            run_isolated("rtx5070", 1, 29601 + idx, is_comp, args.reps, args.json_out, args.rows, args.warmup, args.steps)
    elif args.mode == "2x":
        for p in ([1, 2] if n_gpus >= 2 else [1]):
            for idx, is_comp in enumerate(compiled_variants):
                run_isolated("2x", p, 29610 + 10 * idx + p, is_comp, args.reps, args.json_out, args.rows, args.warmup, args.steps)
    else:
        for p in [x for x in (1, 2, 4, 8) if x <= n_gpus]:
            for idx, is_comp in enumerate(compiled_variants):
                run_isolated(args.mode, p, 29630 + 10 * idx + p, is_comp, args.reps, args.json_out, args.rows, args.warmup, args.steps)


if __name__ == "__main__":
    main()
