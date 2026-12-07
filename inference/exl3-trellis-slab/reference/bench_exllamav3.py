#!/usr/bin/env python3
"""Official ExLlamaV3 (exllamav3_ext.exl3_gemm) comparison harness (v1.33.0 suite).

Adds:
  - N repetitions (--reps 3) with median / min / max for both GPU event span and wall time
  - Optional cuobjdump SASS MMA opcode inspection on exllamav3_ext (--inspect-sass)
  - Machine-readable JSON output (--json-out)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def inspect_exl3_sass() -> dict:
    import exllamav3_ext as ext
    so_path = ext.__file__
    out = {"so_path": so_path, "inspected_kernels": [], "mma_opcodes": {}}
    cuobjdump = "cuobjdump"
    for cand in ("/usr/local/cuda/bin/cuobjdump", "/opt/cuda/bin/cuobjdump"):
        if os.path.exists(cand):
            cuobjdump = cand
            break
    try:
        listing = subprocess.check_output(
            [cuobjdump, "--list-text", so_path], text=True, stderr=subprocess.DEVNULL, timeout=30,
        )
        # Extract up to 4 distinct exl3_gemm_kernel symbol names (fast targeted SASS dump)
        syms: list[str] = []
        for line in listing.splitlines():
            m = re.search(r"x-([A-Za-z0-9_]+exl3_gemm_kernel[A-Za-z0-9_]+)\.", line)
            if m and m.group(1) not in syms:
                syms.append(m.group(1))
                if len(syms) >= 4:
                    break
        out["inspected_kernels"] = syms
        counts: dict[str, int] = {}
        for sym in syms:
            sass = subprocess.check_output(
                [cuobjdump, "--dump-sass", "-fun", sym, so_path],
                text=True, stderr=subprocess.DEVNULL, timeout=30,
            )
            for m in re.finditer(r"\b(HMMA|QGMMA|UTCOMMA|TCGEN05|WGMMA|IMMA|IDP4A|SHF)[A-Z0-9._]*", sass):
                op = m.group(0)
                counts[op] = counts.get(op, 0) + 1
        top = dict(sorted(counts.items(), key=lambda kv: -kv[1])[:20])
        out["mma_opcodes"] = top
        print("EXL3_SASS_OPCODES:", json.dumps(top), flush=True)
    except Exception as e:
        out["error"] = str(e)
    return out


def _worker(rank: int, world_size: int, port: int, cases: list[tuple], reps: int, json_out: str | None) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    if world_size > 1:
        dist.init_process_group("nccl", rank=rank, world_size=world_size, device_id=dev)
    import exllamav3_ext as ext

    K = 16384
    recs = []
    for label, total_rows, layers, shapes, warmup, iters, mul1 in cases:
        N = total_rows // world_size
        cb_name = "MUL1" if mul1 else "3INST"
        A = torch.randn((1, K), dtype=torch.float16, device=dev)
        A_had = torch.empty_like(A)
        suh = torch.ones((K,), dtype=torch.float16, device=dev)
        svh = torch.ones((N,), dtype=torch.float16, device=dev)
        C = torch.empty((1, N), dtype=torch.float16, device=dev)
        bank0 = torch.randint(-32768, 32768, (K // 16, N // 16, 16 * 4), dtype=torch.int16, device=dev)
        banks = [bank0]
        for _ in range(1, layers):
            b = torch.empty_like(bank0)
            b.copy_(bank0)
            banks.append(b)
        torch.cuda.synchronize(dev)
        if world_size > 1:
            dist.barrier()

        rb_gb = (layers * (total_rows * K * 0.5 + total_rows * 4.0) + K * 4.0) / 1e9
        vram_gb = torch.cuda.max_memory_allocated(dev) / 1e9

        for shape in shapes:
            try:
                for _ in range(warmup):
                    if world_size > 1:
                        dist.broadcast(A, src=0)
                    for b in banks:
                        ext.exl3_gemm(A, b, C, suh, A_had, svh, shape, False, mul1, 0)
                torch.cuda.synchronize(dev)
                if world_size > 1:
                    dist.barrier()

                gpu_s, wall_s = [], []
                for _ in range(reps):
                    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
                    t0 = time.perf_counter()
                    e0.record()
                    for _ in range(iters):
                        if world_size > 1:
                            dist.broadcast(A, src=0)
                        for b in banks:
                            ext.exl3_gemm(A, b, C, suh, A_had, svh, shape, False, mul1, 0)
                    e1.record()
                    torch.cuda.synchronize(dev)
                    if world_size > 1:
                        dist.barrier()
                    t1 = time.perf_counter()
                    local_gpu = e0.elapsed_time(e1) / iters
                    wall_ms = (t1 - t0) * 1000.0 / iters
                    if world_size > 1:
                        tg = torch.tensor([local_gpu], dtype=torch.float64, device=dev)
                        dist.all_reduce(tg, op=dist.ReduceOp.MAX)
                        max_gpu = float(tg.item())
                    else:
                        max_gpu = local_gpu
                    gpu_s.append(max_gpu)
                    wall_s.append(wall_ms)

                if rank == 0:
                    med_gpu = statistics.median(gpu_s)
                    med_wall = statistics.median(wall_s)
                    gbs = rb_gb / (med_gpu / 1e3)
                    print(
                        f"  {label:14s} P={world_size} (ExL3 {cb_name} s={shape}): "
                        f"gpu={med_gpu:7.3f} ms [{min(gpu_s):.3f}..{max(gpu_s):.3f}] ({gbs:7.1f} GB/s real) | wall={med_wall:7.3f} ms | vram={vram_gb:6.2f} GB/GPU",
                        flush=True,
                    )
                    recs.append({
                        "label": label, "partitions": world_size, "rows": total_rows, "layers": layers,
                        "shape": shape, "codebook": cb_name, "reps": reps, "iters": iters, "status": "ok",
                        "gpu_ms_median": round(med_gpu, 4), "gpu_ms_samples": [round(x, 4) for x in gpu_s],
                        "wall_ms_median": round(med_wall, 4), "wall_ms_samples": [round(x, 4) for x in wall_s],
                        "real_gb_per_s": round(gbs, 2), "vram_gb_per_gpu": round(vram_gb, 3),
                    })
            except Exception as ex:
                msg = str(ex).splitlines()[0]
                if rank == 0:
                    print(f"  {label:14s} P={world_size} (ExL3 {cb_name} s={shape}): ERR {msg}", flush=True)
                    recs.append({"label": label, "partitions": world_size, "rows": total_rows, "layers": layers, "shape": shape, "status": "ERR", "error": msg})
                break

        if rank == 0 and json_out:
            doc = json.load(open(json_out)) if os.path.exists(json_out) else {"ok": True, "rows": []}
            if isinstance(doc, list):
                doc = {"ok": True, "rows": doc}
            doc["rows"].extend(recs)
            recs.clear()
            json.dump(doc, open(json_out, "w"), indent=2)

        try:
            del banks, bank0, A, A_had, suh, svh, C
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
        except Exception:
            break
        if world_size > 1:
            dist.barrier()

    if rank == 0 and json_out and recs:
        doc = json.load(open(json_out)) if os.path.exists(json_out) else {"ok": True, "rows": []}
        if isinstance(doc, list):
            doc = {"ok": True, "rows": doc}
        doc["rows"].extend(recs)
        json.dump(doc, open(json_out, "w"), indent=2)
    if world_size > 1:
        try:
            dist.destroy_process_group()
        except Exception:
            pass


def run_group(p: int, port: int, cases: list[tuple], reps: int, json_out: str | None) -> None:
    if p == 1:
        _worker(0, 1, port, cases, reps, json_out)
    else:
        mp.spawn(_worker, args=(p, port, cases, reps, json_out), nprocs=p, join=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["rtx5070", "b300"], default="rtx5070")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--inspect-sass", action="store_true")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    sass_info = None
    if args.inspect_sass:
        sass_info = inspect_exl3_sass()
    if args.json_out:
        json.dump({"ok": True, "sass_audit": sass_info, "rows": []}, open(args.json_out, "w"), indent=2)

    if args.mode == "rtx5070":
        cases = [
            ("16Kx16Kx16",   16384,  16, [0],    10, 40, True),
            ("16Kx16Kx32",   16384,  32, [0],    10, 25, True),
            ("537MB_1.1B",   65536,   1, [0, 3], 15, 80, True),
            ("2.15GB_4.3B",  262144,  1, [0, 3], 10, 40, True),
            ("4.30GB_8.6B",  262144,  2, [0, 3], 10, 25, True),
            ("8.59GB_17.2B", 1048576, 1, [0, 3],  5, 15, True),
        ]
        run_group(1, 29500, cases, args.reps, args.json_out)
        return

    run_group(1, 29511, [
        ("16Kx16Kx32",   16384,   32, [0], 10, 50, True),
        ("16Kx16Kx128",  16384,  128, [0],  5, 25, True),
        ("34.4GB_68.7B", 1048576,  4, [0],  3, 25, True),
        ("137.4GB_275B", 1048576, 16, [0],  2, 10, True),
    ], args.reps, args.json_out)
    run_group(2, 29512, [
        ("34.4GB_68.7B", 1048576,  4, [0],  5, 50, True),
        ("343.7GB_687B", 1048576, 40, [0],  2, 10, True),
    ], args.reps, args.json_out)
    run_group(4, 29514, [
        ("34.4GB_68.7B",  1048576,  4, [0],  5, 100, True),
        ("343.7GB_687B",  1048576, 40, [0],  2,  20, True),
        ("687.4GB_1.37T", 1048576, 80, [0],  2,  10, True),
    ], args.reps, args.json_out)
    run_group(8, 29518, [
        ("16Kx16Kx32",    16384,   32, [0], 10,  50, True),
        ("16Kx16Kx128",   16384,  128, [0],  5,  25, True),
        ("34.4GB_68.7B",  1048576,  4, [0],  5, 150, True),
        ("137.4GB_275B",  1048576, 16, [0],  5,  60, True),
        ("343.7GB_687B",  1048576, 40, [0],  3,  40, True),
        ("687.4GB_1.37T", 1048576, 80, [0],  2,  25, True),
        ("1.10TB_2.20T",  1048576, 128, [0], 2,  18, True),
        ("1.92TB_3.85T",  1048576, 224, [0], 2,  12, True),
    ], args.reps, args.json_out)


if __name__ == "__main__":
    main()
