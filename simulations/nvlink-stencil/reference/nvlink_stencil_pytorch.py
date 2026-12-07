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


def _worker(rank: int, world_size: int, port: int, cases: list[tuple], compiled: bool, reps: int, json_out: str | None) -> None:
    import torch
    import torch.distributed as dist

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    if world_size > 1:
        dist.init_process_group("nccl", rank=rank, world_size=world_size, device_id=dev)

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
                records.append({"label": label, "rows": total_rows, "partitions": world_size, "compiled": compiled, "status": "OOM"})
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
            if rank == 0:
                med_gpu = statistics.median(gpu_samples)
                med_wall = statistics.median(wall_samples)
                cells = total_rows * W
                gcells = (cells / (med_gpu / 1e3)) / 1e9
                eff_gpu = (cells * 16.0 / (med_gpu / 1e3)) / 1e9
                print(
                    f"  {label:12s} P={world_size} ({tag}): gpu={med_gpu:7.3f} ms [{min(gpu_samples):.3f}..{max(gpu_samples):.3f}] "
                    f"({gcells:6.2f} Gcells/s | {eff_gpu:7.1f} GB/s) | wall={med_wall:7.3f} ms | peak={peak_gb:.2f} GB/GPU | seams={checked} mm={mm} err={max_err:.1e}",
                    flush=True,
                )
                records.append({
                    "label": label, "rows": total_rows, "partitions": world_size, "compiled": compiled, "status": "ok",
                    "reps": reps, "steps": steps,
                    "gpu_ms_median": round(med_gpu, 4), "gpu_ms_samples": [round(x, 4) for x in gpu_samples],
                    "wall_ms_median": round(med_wall, 4), "wall_ms_samples": [round(x, 4) for x in wall_samples],
                    "gcells_per_s": round(gcells, 3), "eff_gb_per_s": round(eff_gpu, 2),
                    "peak_gb_per_gpu": round(peak_gb, 3), "seams": checked, "mismatches": mm, "max_err": max_err,
                })
        except torch.cuda.OutOfMemoryError:
            if rank == 0:
                print(f"  {label:12s} P={world_size} ({tag}): OOM", flush=True)
                records.append({"label": label, "rows": total_rows, "partitions": world_size, "compiled": compiled, "status": "OOM"})
            if world_size > 1:
                if rank == 0 and json_out:
                    _append_json(json_out, records)
                os._exit(0)
        except Exception as ex:
            msg = str(ex).splitlines()[0]
            if rank == 0:
                print(f"  {label:12s} P={world_size} ({tag}): ERR {msg}", flush=True)
                records.append({"label": label, "rows": total_rows, "partitions": world_size, "compiled": compiled, "status": "ERR", "error": msg})
            if world_size > 1:
                if rank == 0 and json_out:
                    _append_json(json_out, records)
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
            existing = json.load(open(path))
        except Exception:
            existing = []
    existing.extend(records)
    with open(path, "w") as f:
        json.dump(existing, f, indent=2)


def run_isolated(mode: str, p: int, port: int, compiled: bool, reps: int, json_out: str | None) -> None:
    cmd = [
        sys.executable, os.path.abspath(__file__),
        "--mode", mode, "--single-p", str(p), "--port", str(port), "--reps", str(reps),
    ]
    if compiled:
        cmd.append("--compiled")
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["rtx5070", "2x", "b300"], default="rtx5070")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--single-p", type=int, default=0)
    ap.add_argument("--port", type=int, default=29601)
    ap.add_argument("--compiled", action="store_true")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    if args.single_p > 0:
        import torch.multiprocessing as mp
        cases = get_cases(args.mode)
        if args.single_p == 1:
            _worker(0, 1, args.port, cases, args.compiled, args.reps, args.json_out)
        else:
            mp.spawn(_worker, args=(args.single_p, args.port, cases, args.compiled, args.reps, args.json_out), nprocs=args.single_p, join=True)
        return

    if args.json_out and os.path.exists(args.json_out):
        os.unlink(args.json_out)
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], text=True)
    n_gpus = len([line for line in out.splitlines() if line.strip()])
    if args.mode == "rtx5070":
        run_isolated("rtx5070", 1, 29601, False, args.reps, args.json_out)
        run_isolated("rtx5070", 1, 29602, True, args.reps, args.json_out)
    elif args.mode == "2x":
        for p in ([1, 2] if n_gpus >= 2 else [1]):
            run_isolated("2x", p, 29610 + p, False, args.reps, args.json_out)
            run_isolated("2x", p, 29620 + p, True, args.reps, args.json_out)
    else:
        for p in [x for x in (1, 2, 4, 8) if x <= n_gpus]:
            run_isolated("b300", p, 29630 + p, False, args.reps, args.json_out)
            run_isolated("b300", p, 29640 + p, True, args.reps, args.json_out)


if __name__ == "__main__":
    main()
