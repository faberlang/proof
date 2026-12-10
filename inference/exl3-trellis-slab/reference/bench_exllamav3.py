#!/usr/bin/env python3
"""Official ExLlamaV3 (exllamav3_ext.exl3_gemm) comparison harness (v1.33.0 suite).

Adds:
  - N repetitions (--reps 3) with median / min / max for both GPU event span and wall time
  - Optional cuobjdump SASS MMA opcode inspection on exllamav3_ext (--inspect-sass)
  - Machine-readable JSON output (--json-out)
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import statistics
import subprocess
import time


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

    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", str(world_size)))
    return {
        "pytorch_version": getattr(torch_mod, "__version__", None),
        "cuda_version": getattr(getattr(torch_mod, "version", None), "cuda", None),
        "nccl_version": nccl_version,
        "world_size": world_size,
        "local_world_size": local_world_size,
        "distributed_mode": distributed_mode,
        "nccl_ib_disable": os.environ.get("NCCL_IB_DISABLE"),
        "nccl_socket_ifname": os.environ.get("NCCL_SOCKET_IFNAME"),
    }


def _write_json_records(path: str, recs: list[dict], runtime_meta: dict) -> None:
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                doc = json.load(f)
        except Exception:
            doc = {"ok": True, "rows": []}
    else:
        doc = {"ok": True, "rows": []}
    if isinstance(doc, list):
        doc = {"ok": True, "rows": doc}
    for k, v in runtime_meta.items():
        doc[k] = v
    doc.setdefault("rows", []).extend(recs)
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)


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


def _worker(
    rank: int,
    world_size: int,
    port: int,
    cases: list[tuple],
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
    import exllamav3_ext as ext

    runtime_meta = _collect_runtime_metadata(torch, world_size, distributed_mode)
    K = 16384
    recs = []

    def _run_case(label: str, total_rows: int, layers: int, shapes: list, warmup: int, iters: int, mul1: bool) -> list[dict]:
        case_recs: list[dict] = []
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
            bank_copy = torch.empty_like(bank0)
            bank_copy.copy_(bank0)
            banks.append(bank_copy)
        torch.cuda.synchronize(dev)
        if world_size > 1:
            dist.barrier()

        rb_gb = (layers * (total_rows * K * 0.5 + total_rows * 4.0) + K * 4.0) / 1e9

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

                vram_gb = torch.cuda.max_memory_allocated(dev) / 1e9
                if world_size > 1:
                    vt = torch.tensor([vram_gb], dtype=torch.float64, device=dev)
                    dist.all_reduce(vt, op=dist.ReduceOp.SUM)
                    vram_gb_total = float(vt[0].item())
                else:
                    vram_gb_total = vram_gb

                if rank == 0:
                    med_gpu = statistics.median(gpu_s)
                    med_wall = statistics.median(wall_s)
                    gbs = rb_gb / (med_gpu / 1e3)
                    print(
                        f"  {label:14s} P={world_size} (ExL3 {cb_name} s={shape}): "
                        f"gpu={med_gpu:7.3f} ms [{min(gpu_s):.3f}..{max(gpu_s):.3f}] ({gbs:7.1f} GB/s real) | wall={med_wall:7.3f} ms | vram={vram_gb:6.2f} GB/GPU",
                        flush=True,
                    )
                    case_recs.append({
                        "label": label, "partitions": world_size, "rows": total_rows, "layers": layers,
                        "shape": shape, "codebook": cb_name, "reps": reps, "iters": iters, "status": "ok",
                        "gpu_ms_median": round(med_gpu, 4), "gpu_ms_samples": [round(x, 4) for x in gpu_s],
                        "wall_ms_median": round(med_wall, 4), "wall_ms_samples": [round(x, 4) for x in wall_s],
                        "real_gb_per_s": round(gbs, 2), "vram_gb_per_gpu": round(vram_gb, 3),
                        "vram_gb_total": round(vram_gb_total, 3),
                        **runtime_meta,
                    })
            except Exception as ex:
                msg = str(ex).splitlines()[0]
                if rank == 0:
                    print(f"  {label:14s} P={world_size} (ExL3 {cb_name} s={shape}): ERR {msg}", flush=True)
                    case_recs.append({
                        "label": label, "partitions": world_size, "rows": total_rows, "layers": layers,
                        "shape": shape, "status": "ERR", "error": msg, **runtime_meta,
                    })
                break

        return case_recs

    for label, total_rows, layers, shapes, warmup, iters, mul1 in cases:
        if total_rows % (world_size * 16) != 0:
            raise ValueError(
                f"case {label!r}: total_rows={total_rows} must be divisible by world_size*16 ({world_size * 16})"
            )
        try:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
        except Exception:
            break

        recs.extend(_run_case(label, total_rows, layers, shapes, warmup, iters, mul1))

        if rank == 0 and json_out:
            _write_json_records(json_out, recs, runtime_meta)
            recs.clear()

        try:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
        except Exception:
            break
        if world_size > 1:
            dist.barrier()

    if rank == 0 and json_out and recs:
        _write_json_records(json_out, recs, runtime_meta)
    if world_size > 1:
        try:
            dist.destroy_process_group()
        except Exception:
            pass


def run_group(p: int, port: int, cases: list[tuple], reps: int, json_out: str | None) -> None:
    if p == 1:
        _worker(0, 1, port, cases, reps, json_out)
    else:
        import torch.multiprocessing as mp
        mp.spawn(_worker, args=(p, port, cases, reps, json_out), nprocs=p, join=True)


def _parse_shapes(raw_shape: str | None, ap: argparse.ArgumentParser) -> list[int] | None:
    if raw_shape is None:
        return None
    try:
        vals = [int(x.strip()) for x in raw_shape.split(",") if x.strip()]
    except ValueError as exc:
        ap.error(f"invalid --shape value {raw_shape!r}: {exc}")
    if not vals:
        ap.error("--shape must specify at least one integer shape ID")
    return vals


def _apply_case_overrides(
    cases: list[tuple],
    layers: int | None,
    shapes: list[int] | None,
    warmup: int | None,
    iters: int | None,
) -> list[tuple]:
    if layers is None and shapes is None and warmup is None and iters is None:
        return cases
    return [
        (
            label,
            rows,
            layers if layers is not None else def_layers,
            shapes if shapes is not None else def_shapes,
            warmup if warmup is not None else def_warmup,
            iters if iters is not None else def_iters,
            mul1,
        )
        for label, rows, def_layers, def_shapes, def_warmup, def_iters, mul1 in cases
    ]


def _default_rtx5070_cases() -> list[tuple]:
    return [
        ("16Kx16Kx16",   16384,  16, [0],    10, 40, True),
        ("16Kx16Kx32",   16384,  32, [0],    10, 25, True),
        ("537MB_1.1B",   65536,   1, [0, 3], 15, 80, True),
        ("2.15GB_4.3B",  262144,  1, [0, 3], 10, 40, True),
        ("4.30GB_8.6B",  262144,  2, [0, 3], 10, 25, True),
        ("8.59GB_17.2B", 1048576, 1, [0, 3],  5, 15, True),
    ]


def _default_b300_groups() -> list[tuple[int, int, list[tuple]]]:
    return [
        (1, 29511, [
            ("16Kx16Kx32",   16384,   32, [0], 10, 50, True),
            ("16Kx16Kx128",  16384,  128, [0],  5, 25, True),
            ("34.4GB_68.7B", 1048576,  4, [0],  3, 25, True),
            ("137.4GB_275B", 1048576, 16, [0],  2, 10, True),
        ]),
        (2, 29512, [
            ("34.4GB_68.7B", 1048576,  4, [0],  5, 50, True),
            ("343.7GB_687B", 1048576, 40, [0],  2, 10, True),
        ]),
        (4, 29514, [
            ("34.4GB_68.7B",  1048576,  4, [0],  5, 100, True),
            ("343.7GB_687B",  1048576, 40, [0],  2,  20, True),
            ("687.4GB_1.37T", 1048576, 80, [0],  2,  10, True),
        ]),
        (8, 29518, [
            ("16Kx16Kx32",    16384,   32, [0], 10,  50, True),
            ("16Kx16Kx128",   16384,  128, [0],  5,  25, True),
            ("34.4GB_68.7B",  1048576,  4, [0],  5, 150, True),
            ("137.4GB_275B",  1048576, 16, [0],  5,  60, True),
            ("343.7GB_687B",  1048576, 40, [0],  3,  40, True),
            ("687.4GB_1.37T", 1048576, 80, [0],  2,  25, True),
            ("1.10TB_2.20T",  1048576, 128, [0], 2,  18, True),
            ("1.92TB_3.85T",  1048576, 224, [0], 2,  12, True),
        ]),
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["rtx5070", "b300", "custom"], default="rtx5070")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--inspect-sass", action="store_true")
    ap.add_argument(
        "--distributed",
        action="store_true",
        help="Multi-node distributed mode (reads RANK, LOCAL_RANK, WORLD_SIZE, MASTER_ADDR, MASTER_PORT from env)",
    )
    ap.add_argument("--rows", type=int, default=None, help="Custom total row count N_total (divisible by world_size * 16)")
    ap.add_argument("--layers", type=int, default=None, help="Custom layer count (default: 1 with --rows)")
    ap.add_argument("--shape", type=str, default=None, help="Comma-separated ExL3 shape ID(s), e.g. '0' or '0,3' (default: '0')")
    ap.add_argument("--warmup", type=int, default=None, help="Override warmup iterations per case (default: 5 with --rows)")
    ap.add_argument("--iters", type=int, default=None, help="Override timed iterations per repetition (default: 25 with --rows)")
    ap.add_argument("--label", type=str, default=None, help="Optional case label when --rows is specified")
    ap.add_argument("--codebook", choices=["MUL1", "3INST"], default="MUL1", help="Codebook variant for custom cases")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    shapes = _parse_shapes(args.shape, ap)
    if args.mode == "custom" and args.rows is None:
        ap.error("--mode custom requires --rows")
    if args.rows is not None and args.rows <= 0:
        ap.error("--rows must be a positive integer")
    if args.layers is not None and args.layers <= 0:
        ap.error("--layers must be a positive integer")

    if args.distributed:
        rank = int(os.environ.get("RANK", "0"))
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
        if world_size > 1:
            missing = [var for var in ("MASTER_ADDR", "MASTER_PORT") if not os.environ.get(var)]
            if missing:
                ap.error(f"--distributed with WORLD_SIZE={world_size} requires env var(s): {', '.join(missing)}")

        sass_info = None
        if args.inspect_sass and rank == 0:
            sass_info = inspect_exl3_sass()
        if args.json_out and rank == 0:
            parent = os.path.dirname(os.path.abspath(args.json_out))
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(args.json_out, "w", encoding="utf-8") as f:
                json.dump({"ok": True, "sass_audit": sass_info, "rows": []}, f, indent=2)

        if args.rows is not None:
            layers = args.layers if args.layers is not None else 1
            case_shapes = shapes if shapes is not None else [0]
            warmup = args.warmup if args.warmup is not None else 5
            iters = args.iters if args.iters is not None else 25
            mul1 = args.codebook == "MUL1"
            label = args.label or f"rows={args.rows}_L={layers}"
            cases = [(label, args.rows, layers, case_shapes, warmup, iters, mul1)]
        elif args.mode == "rtx5070":
            cases = _apply_case_overrides(_default_rtx5070_cases(), args.layers, shapes, args.warmup, args.iters)
        else:
            groups_by_p = {p: gcases for p, _port, gcases in _default_b300_groups()}
            base_cases = groups_by_p.get(world_size, groups_by_p[8])
            cases = _apply_case_overrides(base_cases, args.layers, shapes, args.warmup, args.iters)

        _worker(
            rank=rank,
            world_size=world_size,
            port=29500,
            cases=cases,
            reps=args.reps,
            json_out=args.json_out,
            local_rank=local_rank,
            distributed_mode=True,
        )
        return

    sass_info = None
    if args.inspect_sass:
        sass_info = inspect_exl3_sass()
    if args.json_out:
        parent = os.path.dirname(os.path.abspath(args.json_out))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump({"ok": True, "sass_audit": sass_info, "rows": []}, f, indent=2)

    if args.rows is not None:
        layers = args.layers if args.layers is not None else 1
        case_shapes = shapes if shapes is not None else [0]
        warmup = args.warmup if args.warmup is not None else 5
        iters = args.iters if args.iters is not None else 25
        mul1 = args.codebook == "MUL1"
        label = args.label or f"rows={args.rows}_L={layers}"
        run_group(1, 29500, [(label, args.rows, layers, case_shapes, warmup, iters, mul1)], args.reps, args.json_out)
        return

    if args.mode == "rtx5070":
        cases = _apply_case_overrides(_default_rtx5070_cases(), args.layers, shapes, args.warmup, args.iters)
        run_group(1, 29500, cases, args.reps, args.json_out)
        return

    for p, port, gcases in _default_b300_groups():
        run_group(
            p,
            port,
            _apply_case_overrides(gcases, args.layers, shapes, args.warmup, args.iters),
            args.reps,
            args.json_out,
        )


if __name__ == "__main__":
    main()
