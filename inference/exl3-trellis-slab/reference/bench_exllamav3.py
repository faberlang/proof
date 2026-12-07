#!/usr/bin/env python3
"""Official ExLlamaV3 v1.7.0 (exllamav3_ext.exl3_gemm) comparison harness.

Benchmarks K=4 MUL1 (4.000 bpw, K=16,384, m=1) on either a single 12 GB GPU
(--mode rtx5070) or an 8x HBM3e cluster via torch.distributed NCCL (--mode b300).

Prerequisites:
  - PyTorch with CUDA support
  - Official ExLlamaV3 wheel providing `exllamav3_ext` (e.g., v1.7.0)
"""
from __future__ import annotations

import argparse
import os
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _worker(rank: int, world_size: int, port: int, cases: list[tuple]) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    if world_size > 1:
        dist.init_process_group("nccl", rank=rank, world_size=world_size)
    import exllamav3_ext as ext

    K = 16384
    for label, total_rows, layers, shapes, warmup, iters, mul1 in cases:
        if total_rows % world_size != 0:
            raise ValueError(f"{total_rows} not divisible by world_size={world_size}")
        N = total_rows // world_size
        if N % 256 != 0:
            raise ValueError(f"ExLlamaV3 requires N_per_gpu % 256 == 0 (got {N})")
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
        fb_gb = (layers * (total_rows * K * 2.0 + total_rows * 4.0) + K * 4.0) / 1e9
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

                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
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

                local_gpu_ms = e0.elapsed_time(e1) / iters
                wall_ms = (t1 - t0) * 1000.0 / iters
                if world_size > 1:
                    t_gpu = torch.tensor([local_gpu_ms], dtype=torch.float64, device=dev)
                    dist.all_reduce(t_gpu, op=dist.ReduceOp.MAX)
                    max_gpu_ms = float(t_gpu.item())
                else:
                    max_gpu_ms = local_gpu_ms

                if rank == 0:
                    gbs_gpu = rb_gb / (max_gpu_ms / 1e3)
                    fgbs_gpu = fb_gb / (max_gpu_ms / 1e3)
                    gbs_wall = rb_gb / (wall_ms / 1e3)
                    fgbs_wall = fb_gb / (wall_ms / 1e3)
                    print(
                        f"  {label:14s} P={world_size} (ExLlamaV3 {cb_name:5s} s={shape}): "
                        f"gpu={max_gpu_ms:7.3f} ms ({1000.0/max_gpu_ms:7.1f} tok/s | {gbs_gpu:7.1f} GB/s real | {fgbs_gpu/1e3:5.2f} TB/s FP16-eq) | "
                        f"wall={wall_ms:7.3f} ms ({gbs_wall:7.1f} GB/s real | {fgbs_wall/1e3:5.2f} TB/s FP16-eq) | vram={vram_gb:6.2f} GB/GPU",
                        flush=True,
                    )
            except Exception as ex:
                if rank == 0:
                    print(f"  {label:14s} P={world_size} (ExLlamaV3 {cb_name:5s} s={shape}): ERR {str(ex).splitlines()[0]}", flush=True)
                break

        del banks, bank0, A, A_had, suh, svh, C
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
        except Exception:
            pass
        if world_size > 1:
            dist.barrier()

    if world_size > 1:
        dist.destroy_process_group()


def run_group(world_size: int, port: int, cases: list[tuple]) -> None:
    if world_size == 1:
        _worker(0, 1, port, cases)
    else:
        mp.spawn(_worker, args=(world_size, port, cases), nprocs=world_size, join=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark official ExLlamaV3 ext.exl3_gemm against exl3-trellis-slab")
    ap.add_argument("--mode", choices=["rtx5070", "b300"], default="rtx5070")
    args = ap.parse_args()

    if args.mode == "rtx5070":
        print("=== Official ExLlamaV3 (P=1, 12 GB ladder, MUL1) ===", flush=True)
        run_group(1, 29501, [
            ("16Kx16Kx16",    16384, 16, [0, 3], 10, 40, True),
            ("16Kx16Kx32",    16384, 32, [0, 3], 10, 25, True),
            ("537MB_1.1B",    65536,  1, [0, 3], 15, 100, True),
            ("2.15GB_4.3B",  262144,  1, [0, 3], 10, 40, True),
            ("4.30GB_8.6B",  262144,  2, [0, 3], 10, 25, True),
            ("8.59GB_17.2B", 1048576, 1, [0],     5, 15, True),
        ])
        return

    # 1,048,576 = 4096 * 256 (+0.024% vs 1,048,320; required by ExLlamaV3's 256-row tile divisibility)
    print("=== Official ExLlamaV3 (P=1, B300, MUL1 shape=0) ===", flush=True)
    run_group(1, 29501, [
        ("16Kx16Kx32",    16384,  32, [0], 5, 30, True),
        ("16Kx16Kx128",   16384, 128, [0], 3, 20, True),
        ("34.4GB_68.7B", 1048576,  4, [0], 3, 20, True),
        ("68.7GB_137B",  1048576,  8, [0], 3, 15, True),
        ("137.4GB_275B", 1048576, 16, [0], 2, 10, True),
    ])

    print("\n=== Official ExLlamaV3 (P=2 NCCL, B300, MUL1 shape=0) ===", flush=True)
    run_group(2, 29502, [
        ("34.4GB_68.7B", 1048576,  4, [0], 5, 40, True),
        ("68.7GB_137B",  1048576,  8, [0], 3, 25, True),
        ("137.4GB_275B", 1048576, 16, [0], 3, 15, True),
        ("343.7GB_687B", 1048576, 40, [0], 2, 10, True),
    ])

    print("\n=== Official ExLlamaV3 (P=4 NCCL, B300, MUL1 shape=0) ===", flush=True)
    run_group(4, 29504, [
        ("34.4GB_68.7B", 1048576,  4, [0], 5, 60, True),
        ("68.7GB_137B",  1048576,  8, [0], 5, 40, True),
        ("137.4GB_275B", 1048576, 16, [0], 3, 25, True),
        ("343.7GB_687B", 1048576, 40, [0], 2, 16, True),
        ("687.4GB_1.37T", 1048576, 80, [0], 2, 10, True),
    ])

    print("\n=== Official ExLlamaV3 (P=8 NCCL, B300, MUL1 shape=0) ===", flush=True)
    run_group(8, 29508, [
        ("16Kx16Kx32",    16384,   32, [0], 5, 40, True),
        ("16Kx16Kx128",   16384,  128, [0], 3, 25, True),
        ("34.4GB_68.7B", 1048576,   4, [0], 5, 80, True),
        ("68.7GB_137B",  1048576,   8, [0], 5, 60, True),
        ("137.4GB_275B", 1048576,  16, [0], 3, 40, True),
        ("343.7GB_687B", 1048576,  40, [0], 3, 25, True),
        ("687.4GB_1.37T", 1048576, 80, [0], 2, 16, True),
        ("1.10TB_2.20T", 1048576, 128, [0], 2, 12, True),
        ("1.92TB_3.85T", 1048576, 224, [0], 2,  8, True),
    ])


if __name__ == "__main__":
    main()
