#!/usr/bin/env python3
"""PyTorch GPU baseline (eager + torch.compile + torch.distributed NCCL halo) for nvlink-stencil."""
import argparse
import os
import subprocess
import sys
import time

W = 65536


def step_into(src, dst_int) -> None:
    # Writes directly into dst_int (view of dst[1:-1]) so torch.compile fuses into 1 kernel with zero temp copy
    cur = src[1:-1]
    up = src[:-2]
    dn = src[2:]
    flat = src.view(-1)
    n_int = cur.numel()
    lf = flat[W - 1 : W - 1 + n_int].view_as(cur)
    rt = flat[W + 1 : W + 1 + n_int].view_as(cur)
    avg = (up + dn + lf + rt) * 0.25
    dst_int.copy_(cur + (avg - cur) * 0.25)


def _worker(rank: int, world_size: int, port: int, cases: list[tuple], compiled: bool) -> None:
    import torch
    import torch.distributed as dist

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    if world_size > 1:
        dist.init_process_group("nccl", rank=rank, world_size=world_size, device_id=dev)

    fn = torch.compile(step_into) if compiled else step_into
    tag = "PyTorch compile" if compiled else "PyTorch eager  "

    for label, total_rows, warmup, steps in cases:
        base = total_rows // world_size
        rem = total_rows % world_size
        row_start = rank * base + min(rank, rem)
        local_rows = base + (1 if rank < rem else 0)

        a = b = checker = r_idx = c_idx = None
        alloc_ok = 1
        err_msg = ""
        try:
            a = torch.empty((local_rows + 2, W), dtype=torch.float64, device=dev)
            b = torch.empty((local_rows + 2, W), dtype=torch.float64, device=dev)
            r_idx = torch.arange(row_start, row_start + local_rows, dtype=torch.int64, device=dev)[:, None]
            c_idx = torch.arange(W, dtype=torch.int64, device=dev)[None, :]
            checker = torch.where(((r_idx + c_idx) & 1) == 0, 1.0, -1.0)
        except torch.cuda.OutOfMemoryError:
            alloc_ok = 0
            err_msg = "OOM"
            del a, b, checker, r_idx, c_idx
            a = b = checker = r_idx = c_idx = None
            torch.cuda.empty_cache()

        if world_size > 1:
            ok_t = torch.tensor([alloc_ok], dtype=torch.int64, device=dev)
            dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
            alloc_ok = int(ok_t.item())
        if alloc_ok == 0:
            if rank == 0:
                print(f"  {label:12s} P={world_size} ({tag}): OOM", flush=True)
            del a, b, checker, r_idx, c_idx
            torch.cuda.empty_cache()
            continue

        try:
            def reset():
                a[1:-1].copy_(checker)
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
                    reqs = dist.batch_isend_irecv(ops)
                    for req in reqs:
                        req.wait()

            reset()
            for s in range(warmup):
                src, dst = (a, b) if (s & 1) == 0 else (b, a)
                exchange(src)
                fn(src, dst[1:-1])
            torch.cuda.synchronize(dev)
            if world_size > 1:
                dist.barrier()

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

            if rank == 0:
                cells = total_rows * W
                gcells = (cells / (max_gpu_ms / 1e3)) / 1e9
                eff_gpu = (cells * 16.0 / (max_gpu_ms / 1e3)) / 1e9
                eff_wall = (cells * 16.0 / (wall_ms / 1e3)) / 1e9
                print(
                    f"  {label:12s} P={world_size} ({tag}): gpu={max_gpu_ms:7.3f} ms ({gcells:6.2f} Gcells/s | {eff_gpu:7.1f} GB/s eff) | "
                    f"wall={wall_ms:7.3f} ms ({eff_wall:7.1f} GB/s eff) | seams={checked} mm={mm} err={max_err:.1e}",
                    flush=True,
                )
        except torch.cuda.OutOfMemoryError:
            if rank == 0:
                print(f"  {label:12s} P={world_size} ({tag}): OOM", flush=True)
            os._exit(0)
        except Exception as ex:
            if rank == 0:
                print(f"  {label:12s} P={world_size} ({tag}): ERR {str(ex).splitlines()[0]}", flush=True)
            os._exit(0)
        finally:
            del a, b, checker, r_idx, c_idx
            torch.cuda.empty_cache()

    if world_size > 1:
        dist.destroy_process_group()


def run_isolated(mode: str, p: int, port: int, compiled: bool) -> None:
    cmd = [
        sys.executable, os.path.abspath(__file__),
        "--mode", mode,
        "--single-p", str(p),
        "--port", str(port),
    ]
    if compiled:
        cmd.append("--compiled")
    try:
        subprocess.run(cmd, timeout=180, check=False)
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
    ap.add_argument("--single-p", type=int, default=0)
    ap.add_argument("--port", type=int, default=29601)
    ap.add_argument("--compiled", action="store_true")
    args = ap.parse_args()

    if args.single_p > 0:
        import torch.multiprocessing as mp
        cases = get_cases(args.mode)
        if args.single_p == 1:
            _worker(0, 1, args.port, cases, args.compiled)
        else:
            mp.spawn(_worker, args=(args.single_p, args.port, cases, args.compiled), nprocs=args.single_p, join=True)
        return

    # Parent never initializes CUDA — query GPU count via nvidia-smi
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], text=True)
    n_gpus = len([line for line in out.splitlines() if line.strip()])
    if args.mode == "rtx5070":
        run_isolated("rtx5070", 1, 29601, False)
        run_isolated("rtx5070", 1, 29602, True)
    elif args.mode == "2x":
        for p in ([1, 2] if n_gpus >= 2 else [1]):
            run_isolated("2x", p, 29610 + p, False)
            run_isolated("2x", p, 29620 + p, True)
    else:
        for p in [x for x in (1, 2, 4, 8) if x <= n_gpus]:
            run_isolated("b300", p, 29630 + p, False)
            run_isolated("b300", p, 29640 + p, True)


if __name__ == "__main__":
    main()
