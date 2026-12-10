#!/usr/bin/env python3
"""Deterministic Hugging Face dataset exporter for faberlang/paper-01-gpu-scaling.

Reads manifest.toml and all 15 pinned raw JSON receipts from faberlang/proof,
validates every source SHA-256 digest, and emits flat, Arrow/Parquet-safe JSONL
splits for six Hugging Face configs:
  - summary (default cross-workload comparison table)
  - exl3_trellis_slab
  - nvlink_stencil
  - global_flood
  - fusion_containment
  - environments

Modes:
  python3 datasets/paper-01-gpu-scaling/export.py
  python3 datasets/paper-01-gpu-scaling/export.py --check
  python3 datasets/paper-01-gpu-scaling/export.py --stage /tmp/hf-stage-paper-01
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tomllib
from pathlib import Path
from typing import Any

DATASET_DIR = Path(__file__).resolve().parent
REPO_ROOT = DATASET_DIR.parent.parent
MANIFEST_PATH = DATASET_DIR / "manifest.toml"

TIER_ORDER = {
    "apple_m1": 0,
    "apple_m5_max": 1,
    "rtx5070": 2,
    "a100_1x": 3,
    "a100_2x": 4,
    "b300_1x": 5,
    "b300_8x": 6,
}

WORKLOAD_ORDER = {
    "exl3_trellis_slab": 0,
    "nvlink_stencil": 1,
    "global_flood": 2,
    "fusion_containment": 3,
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def med(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, dict):
        m = val.get("median")
        return float(m) if m is not None else None
    return float(val)


def fnum(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, str):
        return float(val)
    return float(val)


def inum(val: Any) -> int | None:
    if val is None:
        return None
    return int(val)


def norm_status(val: Any, ok_flag: Any = None) -> str:
    if isinstance(val, str) and val:
        low = val.lower()
        if low == "ok":
            return "ok"
        if low == "oom":
            return "oom"
        return "error"
    if ok_flag is False:
        return "error"
    return "ok"


def fusion_label_from_args(args: list[int], partitions: int) -> str:
    p_per_bank = args[0]
    steps = args[1]
    banks = args[3]
    if p_per_bank == 4194304:
        p_str = "4.19M"
    elif p_per_bank == 16777216:
        p_str = "16.8M"
    elif p_per_bank == 33554432:
        p_str = "33.6M"
    elif p_per_bank == 134217728:
        p_str = "134.2M"
    elif p_per_bank == 262144000:
        p_str = "262.1M"
    else:
        p_str = f"{p_per_bank / 1e6:.1f}M"
    if partitions > 1:
        return f"{p_str}x{banks}_P{partitions}"
    return f"{p_str}x{banks}_S{steps}"


def load_verified_sources(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    sources: dict[str, dict[str, Any]] = {}
    for entry in manifest["source_runs"]:
        rel = entry["path"]
        src = REPO_ROOT / rel
        if not src.is_file():
            raise FileNotFoundError(f"missing source run: {rel}")
        raw = src.read_bytes()
        actual = sha256_bytes(raw)
        if actual != entry["sha256"]:
            raise ValueError(f"sha256 mismatch for {rel}: expected {entry['sha256']}, got {actual}")
        sources[rel] = json.loads(raw.decode("utf-8"))
    return sources


def make_summary_row(
    *,
    workload: str,
    hardware_tier: str,
    backend: str,
    partitions: int,
    problem_label: str,
    dtype: str,
    framework: str,
    variant: str,
    status: str,
    primary_metric_name: str,
    primary_metric_value: float | None,
    primary_metric_unit: str,
    timing_scope: str,
    kernel_ms: float | None,
    exec_ms: float | None,
    wall_ms: float | None,
    peak_gb: float | None,
    forcing_mode: str,
    verified: bool | None,
    provenance_note: str,
    faber_release: str,
    faber_commit: str,
    raw_receipt: str,
) -> dict[str, Any]:
    return {
        "workload": workload,
        "hardware_tier": hardware_tier,
        "backend": backend,
        "partitions": partitions,
        "problem_label": problem_label,
        "dtype": dtype,
        "framework": framework,
        "variant": variant,
        "status": status,
        "primary_metric_name": primary_metric_name,
        "primary_metric_value": primary_metric_value,
        "primary_metric_unit": primary_metric_unit,
        "timing_scope": timing_scope,
        "kernel_ms": kernel_ms,
        "exec_ms": exec_ms,
        "wall_ms": wall_ms,
        "peak_gb": peak_gb,
        "forcing_mode": forcing_mode,
        "verified": verified,
        "provenance_note": provenance_note,
        "faber_release": faber_release,
        "faber_commit": faber_commit,
        "raw_receipt": raw_receipt,
    }


def make_env_row(
    *,
    workload: str,
    hardware_tier: str,
    backend: str,
    schema: str,
    date: str,
    faber_release: str,
    faber_target: str | None,
    faber_commit: str | None,
    faber_archive_sha256: str | None,
    faber_binary_sha256: str | None,
    hardware_summary: str,
    nvcc_version: str | None,
    torch_env: str | None,
    metal_stream_copy_peak_gb_s: float | None,
    metal_stream_copy_rungs_note: str,
    exllamav3_hmma_total: int | None,
    forcing_mode_nvcc: str,
    forcing_self_test_max_rel_err: float | None,
    provenance_note: str,
    raw_receipt: str,
) -> dict[str, Any]:
    return {
        "workload": workload,
        "hardware_tier": hardware_tier,
        "backend": backend,
        "schema": schema,
        "date": date,
        "faber_release": faber_release,
        "faber_target": faber_target,
        "faber_commit": faber_commit,
        "faber_archive_sha256": faber_archive_sha256,
        "faber_binary_sha256": faber_binary_sha256,
        "hardware_summary": hardware_summary,
        "nvcc_version": nvcc_version,
        "torch_env": torch_env,
        "metal_stream_copy_peak_gb_s": metal_stream_copy_peak_gb_s,
        "metal_stream_copy_rungs_note": metal_stream_copy_rungs_note,
        "exllamav3_hmma_total": exllamav3_hmma_total,
        "forcing_mode_nvcc": forcing_mode_nvcc,
        "forcing_self_test_max_rel_err": forcing_self_test_max_rel_err,
        "provenance_note": provenance_note,
        "raw_receipt": raw_receipt,
    }


def apple_hw_summary(hw: dict[str, Any]) -> str:
    mem_gb = round(int(hw["memsize_bytes"]) / (1024**3))
    cpu_brand = str(hw["cpu_brand"])
    chipset = str(hw["chipset_model"])
    chip_desc = f"{cpu_brand} (" if chipset == cpu_brand else f"{cpu_brand} ({chipset}, "
    return (
        f"{chip_desc}{hw['total_number_of_cores']} GPU cores, "
        f"{mem_gb} GiB unified, {hw['metal_support']}, {hw['os']})"
    )


def cuda_hw_summary(hw: dict[str, Any], tier: str) -> str:
    if tier == "b300_1x" and hw.get("gpus_csv_1x_gf"):
        csv_text = hw["gpus_csv_1x_gf"]
    else:
        csv_text = hw.get("gpus_csv") or hw.get("gpus_csv_1x_verify") or hw.get("gpus_csv_1x_gf") or ""
    lines = [line.strip() for line in csv_text.splitlines() if line.strip()]
    if lines and lines[0].lower().startswith("index,"):
        lines = lines[1:]
    if not lines:
        return "NVIDIA CUDA GPU"
    tier_counts = {"rtx5070": 1, "a100_1x": 1, "a100_2x": 2, "b300_1x": 1, "b300_8x": 8}
    count = tier_counts.get(tier, len(lines))
    parts = [p.strip() for p in lines[0].split(",")]
    if len(parts) >= 5:
        name, mem, driver, cc = parts[1], parts[2], parts[3], parts[4]
        return f"{count}x {name} ({mem}, CC {cc}, driver {driver})"
    return f"{count}x {lines[0]}"


def faber_meta(doc: dict[str, Any]) -> tuple[str, str | None, str | None, str | None, str | None]:
    fab = doc.get("faber") or {}
    ident = fab.get("identity") or {}
    return (
        fab.get("release_tag") or "faber-v1.33.0",
        fab.get("target"),
        ident.get("sourceCommit"),
        ident.get("archiveSha256") or fab.get("sha256"),
        ident.get("binarySha256"),
    )


def build_all_tables(manifest: dict[str, Any], sources: dict[str, dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    summary: list[dict[str, Any]] = []
    exl3_rows: list[dict[str, Any]] = []
    stencil_rows: list[dict[str, Any]] = []
    flood_rows: list[dict[str, Any]] = []
    fusion_rows: list[dict[str, Any]] = []
    env_rows: list[dict[str, Any]] = []

    fab_rel_default = manifest["faber_release"]
    fab_commit_default = manifest["faber_commit"]

    # 1. EXL3: Apple Silicon Metal (M1 + M5 Max)
    rel = "inference/exl3-trellis-slab/runs/2026-12-07-v1.33.0/apple_silicon_metal.json"
    doc = sources[rel]
    f_rel, f_tgt, f_commit, f_asha, f_bsha = faber_meta(doc)
    for tier in ("apple_m1", "apple_m5_max"):
        block = doc[tier]
        rungs = block["stream_metal"]["rungs"]
        peak_stream = max(r["median_gbs"] for r in rungs)
        stream_note = "; ".join(f"{r['mb_per_buffer']}MB={r['median_gbs']} GB/s" for r in rungs)
        env_rows.append(
            make_env_row(
                workload="exl3_trellis_slab",
                hardware_tier=tier,
                backend="metal",
                schema=doc["schema"],
                date=doc["date"],
                faber_release=f_rel,
                faber_target=f_tgt,
                faber_commit=f_commit,
                faber_archive_sha256=f_asha,
                faber_binary_sha256=f_bsha,
                hardware_summary=apple_hw_summary(block["hardware"]),
                nvcc_version=None,
                torch_env=None,
                metal_stream_copy_peak_gb_s=float(peak_stream),
                metal_stream_copy_rungs_note=stream_note,
                exllamav3_hmma_total=None,
                forcing_mode_nvcc="n/a",
                forcing_self_test_max_rel_err=None,
                provenance_note="Metal STREAM Copy measured via reference/stream_metal.swift",
                raw_receipt=rel,
            )
        )
        for r in block["exl3_metal"]:
            status = norm_status(None, r.get("ok"))
            verified = bool(r.get("ok")) and (r.get("verification") or {}).get("mismatches") == 0
            loop_ms = med(r.get("loop_gpu_ms"))
            exec_ms = med(r.get("exec_ms"))
            exl3_rows.append(
                {
                    "hardware_tier": tier,
                    "backend": "metal",
                    "framework": "faber",
                    "variant": "faber",
                    "label": r["label"],
                    "rows": int(r["rows"]),
                    "layers": int(r["layers"]),
                    "partitions": int(r["partitions"]),
                    "status": status,
                    "real_gb_s_loop": fnum(r.get("gbs_loop")),
                    "real_gb_s_exec": fnum(r.get("gbs_exec")),
                    "fp16_equiv_gb_s_loop": fnum(r.get("fgbs_loop")),
                    "loop_gpu_ms": loop_ms,
                    "exec_ms": exec_ms,
                    "gpu_ms_median": None,
                    "wall_ms_median": None,
                    "rb_gb": fnum(r.get("rb_gb")),
                    "peak_gb": fnum(r.get("peak_gb")),
                    "vram_per_gpu_gb": None,
                    "peer_bytes_per_iter": inum(med(r.get("peer_bytes_per_iter"))),
                    "host_link_bytes_total": inum(r.get("host_link_bytes_total")),
                    "codebook": "trellis_4bpw",
                    "shape_id": None,
                    "mismatches": inum((r.get("verification") or {}).get("mismatches")),
                    "verified": verified,
                    "provenance_note": "",
                    "raw_receipt": rel,
                }
            )
            summary.append(
                make_summary_row(
                    workload="exl3_trellis_slab",
                    hardware_tier=tier,
                    backend="metal",
                    partitions=int(r["partitions"]),
                    problem_label=r["label"],
                    dtype="exl3_4bpw",
                    framework="faber",
                    variant="faber",
                    status=status,
                    primary_metric_name="real_gb_s_loop",
                    primary_metric_value=fnum(r.get("gbs_loop")),
                    primary_metric_unit="GB/s",
                    timing_scope="loop_gpu",
                    kernel_ms=loop_ms,
                    exec_ms=exec_ms,
                    wall_ms=None,
                    peak_gb=fnum(r.get("peak_gb")),
                    forcing_mode="n/a",
                    verified=verified,
                    provenance_note="",
                    faber_release=f_rel,
                    faber_commit=f_commit or fab_commit_default,
                    raw_receipt=rel,
                )
            )

    # 2. EXL3: RTX 5070 + 8x B300 (v1.33.0)
    for tier, rel in (
        ("rtx5070", "inference/exl3-trellis-slab/runs/2026-12-07-v1.33.0/rtx5070_3way.json"),
        ("b300_8x", "inference/exl3-trellis-slab/runs/2026-12-07-v1.33.0/b300_8x_3way.json"),
    ):
        doc = sources[rel]
        f_rel, f_tgt, f_commit, f_asha, f_bsha = faber_meta(doc)
        exl = doc["exl3"]
        hmma_total = None
        note = exl.get("exllamav3_note") or ""
        if isinstance(exl.get("exllamav3"), dict):
            opcodes = (exl["exllamav3"].get("sass_audit") or {}).get("mma_opcodes") or {}
            hmma_total = sum(v for k, v in opcodes.items() if k.startswith("HMMA."))
            note = (
                f"cuobjdump SASS audit confirmed {hmma_total} HMMA tensor-core opcodes "
                f"across {len(exl['exllamav3']['sass_audit']['inspected_kernels'])} ExLlamaV3 kernels"
            )
        env_rows.append(
            make_env_row(
                workload="exl3_trellis_slab",
                hardware_tier=tier,
                backend="cuda",
                schema=doc["schema"],
                date=doc["date"],
                faber_release=f_rel,
                faber_target=f_tgt,
                faber_commit=f_commit,
                faber_archive_sha256=f_asha,
                faber_binary_sha256=f_bsha,
                hardware_summary=cuda_hw_summary(doc["hardware"], tier),
                nvcc_version=doc["hardware"].get("nvcc_version"),
                torch_env=doc.get("torch_env"),
                metal_stream_copy_peak_gb_s=None,
                metal_stream_copy_rungs_note="",
                exllamav3_hmma_total=hmma_total,
                forcing_mode_nvcc="n/a",
                forcing_self_test_max_rel_err=None,
                provenance_note=note,
                raw_receipt=rel,
            )
        )
        for r in exl["faber"]:
            status = norm_status(None, r.get("ok"))
            verified = bool(r.get("ok")) and (r.get("verification") or {}).get("mismatches") == 0
            loop_ms = med(r.get("loop_gpu_ms"))
            exec_ms = med(r.get("exec_ms"))
            exl3_rows.append(
                {
                    "hardware_tier": tier,
                    "backend": "cuda",
                    "framework": "faber",
                    "variant": "faber",
                    "label": r["label"],
                    "rows": int(r["rows"]),
                    "layers": int(r["layers"]),
                    "partitions": int(r["partitions"]),
                    "status": status,
                    "real_gb_s_loop": fnum(r.get("gbs_loop")),
                    "real_gb_s_exec": fnum(r.get("gbs_exec")),
                    "fp16_equiv_gb_s_loop": fnum(r.get("fgbs_loop")),
                    "loop_gpu_ms": loop_ms,
                    "exec_ms": exec_ms,
                    "gpu_ms_median": None,
                    "wall_ms_median": None,
                    "rb_gb": fnum(r.get("rb_gb")),
                    "peak_gb": fnum(r.get("peak_gb")),
                    "vram_per_gpu_gb": None,
                    "peer_bytes_per_iter": inum(med(r.get("peer_bytes_per_iter"))),
                    "host_link_bytes_total": inum(r.get("host_link_bytes_total")),
                    "codebook": "trellis_4bpw",
                    "shape_id": None,
                    "mismatches": inum((r.get("verification") or {}).get("mismatches")),
                    "verified": verified,
                    "provenance_note": "",
                    "raw_receipt": rel,
                }
            )
            summary.append(
                make_summary_row(
                    workload="exl3_trellis_slab",
                    hardware_tier=tier,
                    backend="cuda",
                    partitions=int(r["partitions"]),
                    problem_label=r["label"],
                    dtype="exl3_4bpw",
                    framework="faber",
                    variant="faber",
                    status=status,
                    primary_metric_name="real_gb_s_loop",
                    primary_metric_value=fnum(r.get("gbs_loop")),
                    primary_metric_unit="GB/s",
                    timing_scope="loop_gpu",
                    kernel_ms=loop_ms,
                    exec_ms=exec_ms,
                    wall_ms=None,
                    peak_gb=fnum(r.get("peak_gb")),
                    forcing_mode="n/a",
                    verified=verified,
                    provenance_note="",
                    faber_release=f_rel,
                    faber_commit=f_commit or fab_commit_default,
                    raw_receipt=rel,
                )
            )

        for nv_key, nv_note in (
            ("nvcc_default", "nvcc -O3 default register allocation"),
            ("nvcc_reg32", "nvcc -O3 --maxrregcount=32 ablation"),
        ):
            nv_status = "ok" if exl[nv_key].get("rc", 0) == 0 else "error"
            for r in exl[nv_key]["rows"]:
                gpu_ms = fnum(r.get("gpu_ms_median")) if nv_status == "ok" else None
                wall_ms = fnum(r.get("wall_ms_median")) if nv_status == "ok" else None
                real_gbs = fnum(r.get("real_gb_per_s")) if nv_status == "ok" else None
                rows_n = int(r["rows"])
                layers_n = int(r["layers"])
                fp16_gbs = (
                    round((rows_n * 16384 * layers_n * 2 / 1e9) / (gpu_ms / 1e3), 2)
                    if gpu_ms is not None and gpu_ms > 0
                    else None
                )
                exl3_rows.append(
                    {
                        "hardware_tier": tier,
                        "backend": "cuda",
                        "framework": "nvcc",
                        "variant": nv_key,
                        "label": r["label"],
                        "rows": rows_n,
                        "layers": layers_n,
                        "partitions": int(r["partitions"]),
                        "status": nv_status,
                        "real_gb_s_loop": real_gbs,
                        "real_gb_s_exec": None,
                        "fp16_equiv_gb_s_loop": fp16_gbs,
                        "loop_gpu_ms": None,
                        "exec_ms": None,
                        "gpu_ms_median": gpu_ms,
                        "wall_ms_median": wall_ms,
                        "rb_gb": None,
                        "peak_gb": None,
                        "vram_per_gpu_gb": None,
                        "peer_bytes_per_iter": None,
                        "host_link_bytes_total": None,
                        "codebook": "trellis_4bpw",
                        "shape_id": None,
                        "mismatches": None,
                        "verified": None,
                        "provenance_note": nv_note,
                        "raw_receipt": rel,
                    }
                )
                summary.append(
                    make_summary_row(
                        workload="exl3_trellis_slab",
                        hardware_tier=tier,
                        backend="cuda",
                        partitions=int(r["partitions"]),
                        problem_label=r["label"],
                        dtype="exl3_4bpw",
                        framework="nvcc",
                        variant=nv_key,
                        status=nv_status,
                        primary_metric_name="real_gb_s_loop",
                        primary_metric_value=real_gbs,
                        primary_metric_unit="GB/s",
                        timing_scope="loop_gpu",
                        kernel_ms=gpu_ms,
                        exec_ms=None,
                        wall_ms=wall_ms,
                        peak_gb=None,
                        forcing_mode="n/a",
                        verified=None,
                        provenance_note=nv_note,
                        faber_release=f_rel,
                        faber_commit=f_commit or fab_commit_default,
                        raw_receipt=rel,
                    )
                )

        if isinstance(exl.get("exllamav3"), dict):
            for r in exl["exllamav3"]["rows"]:
                status = norm_status(r.get("status"))
                shape_id = int(r["shape"])
                variant = f"exllamav3_shape{shape_id}"
                real_gbs = fnum(r.get("real_gb_per_s")) if status == "ok" else None
                gpu_ms = fnum(r.get("gpu_ms_median")) if status == "ok" else None
                wall_ms = fnum(r.get("wall_ms_median")) if status == "ok" else None
                vram = fnum(r.get("vram_gb_per_gpu")) if status == "ok" else None
                row_note = r.get("error") or f"ExLlamaV3 tensor-core HMMA kernel (shape={shape_id})"
                rows_n = int(r["rows"])
                layers_n = int(r["layers"])
                fp16_gbs = (
                    round((rows_n * 16384 * layers_n * 2 / 1e9) / (gpu_ms / 1e3), 2)
                    if gpu_ms is not None and gpu_ms > 0
                    else None
                )
                exl3_rows.append(
                    {
                        "hardware_tier": tier,
                        "backend": "cuda",
                        "framework": "exllamav3",
                        "variant": variant,
                        "label": r["label"],
                        "rows": rows_n,
                        "layers": layers_n,
                        "partitions": int(r["partitions"]),
                        "status": status,
                        "real_gb_s_loop": real_gbs,
                        "real_gb_s_exec": None,
                        "fp16_equiv_gb_s_loop": fp16_gbs,
                        "loop_gpu_ms": None,
                        "exec_ms": None,
                        "gpu_ms_median": gpu_ms,
                        "wall_ms_median": wall_ms,
                        "rb_gb": None,
                        "peak_gb": vram,
                        "vram_per_gpu_gb": vram,
                        "peer_bytes_per_iter": None,
                        "host_link_bytes_total": None,
                        "codebook": r.get("codebook") or "MUL1",
                        "shape_id": shape_id,
                        "mismatches": None,
                        "verified": None,
                        "provenance_note": row_note,
                        "raw_receipt": rel,
                    }
                )
                summary.append(
                    make_summary_row(
                        workload="exl3_trellis_slab",
                        hardware_tier=tier,
                        backend="cuda",
                        partitions=int(r["partitions"]),
                        problem_label=r["label"],
                        dtype="exl3_4bpw",
                        framework="exllamav3",
                        variant=variant,
                        status=status,
                        primary_metric_name="real_gb_s_loop",
                        primary_metric_value=real_gbs,
                        primary_metric_unit="GB/s",
                        timing_scope="loop_gpu",
                        kernel_ms=gpu_ms,
                        exec_ms=None,
                        wall_ms=wall_ms,
                        peak_gb=vram,
                        forcing_mode="n/a",
                        verified=None,
                        provenance_note=row_note,
                        faber_release=f_rel,
                        faber_commit=f_commit or fab_commit_default,
                        raw_receipt=rel,
                    )
                )

    # 3. EXL3 8x B300 ExLlamaV3 v1.7.0 baseline (CUDA 12.8 container referenced by Paper 01)
    rel = "inference/exl3-trellis-slab/runs/2026-12-07/b300_8x_baselines.json"
    doc = sources[rel]
    exl_v3 = doc["exllamav3"]
    exl_note = (
        f"ExLlamaV3 {exl_v3['version']} CUDA 12.8 container baseline; "
        f"{exl_v3.get('notes', '')}"
    ).strip()
    env_rows.append(
        make_env_row(
            workload="exl3_trellis_slab",
            hardware_tier="b300_8x",
            backend="cuda_cu128_exllamav3",
            schema="exl3-exllamav3-b300-8x-2026-12-07",
            date=doc["date"],
            faber_release=fab_rel_default,
            faber_target="x86_64-unknown-linux-gnu",
            faber_commit=fab_commit_default,
            faber_archive_sha256=None,
            faber_binary_sha256=None,
            hardware_summary=doc["hardware"],
            nvcc_version=None,
            torch_env=exl_v3["version"],
            metal_stream_copy_peak_gb_s=None,
            metal_stream_copy_rungs_note="",
            exllamav3_hmma_total=None,
            forcing_mode_nvcc="n/a",
            forcing_self_test_max_rel_err=None,
            provenance_note=exl_note,
            raw_receipt=rel,
        )
    )
    for r in exl_v3["runs"]:
        parts = int(r["partitions"])
        rows_n = int(r["rows"])
        layers_n = int(r["layers"])
        real_gbs = round(float(r["real_tbs"]) * 1000.0, 2)
        gpu_ms = fnum(r.get("gpu_ms"))
        fp16_gbs = (
            round((rows_n * 16384 * layers_n * 2 / 1e9) / (gpu_ms / 1e3), 2)
            if gpu_ms is not None and gpu_ms > 0
            else None
        )
        wall_ms = fnum(r.get("wall_ms"))
        vram_per_gpu = fnum(r.get("vram_per_gpu_gb"))
        total_vram = round(vram_per_gpu * parts, 3) if vram_per_gpu is not None else None
        exl3_rows.append(
            {
                "hardware_tier": "b300_8x",
                "backend": "cuda_cu128_exllamav3",
                "framework": "exllamav3",
                "variant": "exllamav3_shape0_cu128",
                "label": r["label"],
                "rows": rows_n,
                "layers": layers_n,
                "partitions": parts,
                "status": "ok",
                "real_gb_s_loop": real_gbs,
                "real_gb_s_exec": None,
                "fp16_equiv_gb_s_loop": fp16_gbs,
                "loop_gpu_ms": None,
                "exec_ms": None,
                "gpu_ms_median": gpu_ms,
                "wall_ms_median": wall_ms,
                "rb_gb": None,
                "peak_gb": total_vram,
                "vram_per_gpu_gb": vram_per_gpu,
                "peer_bytes_per_iter": None,
                "host_link_bytes_total": None,
                "codebook": exl_v3.get("codebook") or "MUL1",
                "shape_id": 0,
                "mismatches": None,
                "verified": None,
                "provenance_note": exl_note,
                "raw_receipt": rel,
            }
        )
        summary.append(
            make_summary_row(
                workload="exl3_trellis_slab",
                hardware_tier="b300_8x",
                backend="cuda_cu128_exllamav3",
                partitions=parts,
                problem_label=r["label"],
                dtype="exl3_4bpw",
                framework="exllamav3",
                variant="exllamav3_shape0_cu128",
                status="ok",
                primary_metric_name="real_gb_s_loop",
                primary_metric_value=real_gbs,
                primary_metric_unit="GB/s",
                timing_scope="loop_gpu",
                kernel_ms=gpu_ms,
                exec_ms=None,
                wall_ms=wall_ms,
                peak_gb=total_vram,
                forcing_mode="n/a",
                verified=None,
                provenance_note=exl_note,
                faber_release=fab_rel_default,
                faber_commit=fab_commit_default,
                raw_receipt=rel,
            )
        )

    # 4. NVLink Stencil: M5 Max CPU
    rel = "simulations/nvlink-stencil/runs/2026-12-07-v1.33.0/apple_m5_max_cpu.json"
    doc = sources[rel]
    f_rel, f_tgt, f_commit, f_asha, f_bsha = faber_meta(doc)
    env_rows.append(
        make_env_row(
            workload="nvlink_stencil",
            hardware_tier="apple_m5_max",
            backend="cpu",
            schema=doc["schema"],
            date=doc["date"],
            faber_release=f_rel,
            faber_target=f_tgt,
            faber_commit=f_commit,
            faber_archive_sha256=f_asha,
            faber_binary_sha256=f_bsha,
            hardware_summary=apple_hw_summary(doc["hardware"]),
            nvcc_version=None,
            torch_env=None,
            metal_stream_copy_peak_gb_s=None,
            metal_stream_copy_rungs_note="",
            exllamav3_hmma_total=None,
            forcing_mode_nvcc="n/a",
            forcing_self_test_max_rel_err=None,
            provenance_note="Multicore CPU backend (native f64; Metal lacks native f64)",
            raw_receipt=rel,
        )
    )
    for r in doc["nvlink_stencil_cpu"]:
        ver = r.get("verification") or {}
        verified = bool(r.get("ok")) and ver.get("mismatches") == 0
        exec_ms = med(r.get("exec_ms"))
        label = f"rows={r['rows']}"
        stencil_rows.append(
            {
                "hardware_tier": "apple_m5_max",
                "backend": "cpu",
                "framework": "faber",
                "variant": "faber_cpu",
                "label": label,
                "rows": int(r["rows"]),
                "cells": int(r["cells"]),
                "partitions": int(r["partitions"]),
                "status": norm_status(None, r.get("ok")),
                "loop_gpu_ms": None,
                "exec_ms": exec_ms,
                "gpu_ms_median": None,
                "wall_ms_median": None,
                "gcells_loop": None,
                "gcells_exec": fnum(r.get("gcells_exec")),
                "eff_gb_s": fnum(r.get("eff_gbs_exec")),
                "halo_mb_per_step": 0.0,
                "peer_bytes_per_iter": 0,
                "peer_bytes_total": int(r.get("peer_bytes_total", 0)),
                "host_link_bytes_total": int(r.get("host_link_bytes_total", 0)),
                "peak_gb": fnum(r.get("peak_gb")),
                "seams": None,
                "mismatches": inum(ver.get("mismatches")),
                "max_err": fnum(ver.get("max_err")),
                "verified": verified,
                "provenance_note": f"CPU threads={r.get('threads')}",
                "raw_receipt": rel,
            }
        )
        summary.append(
            make_summary_row(
                workload="nvlink_stencil",
                hardware_tier="apple_m5_max",
                backend="cpu",
                partitions=int(r["partitions"]),
                problem_label=label,
                dtype="f64",
                framework="faber",
                variant="faber_cpu",
                status=norm_status(None, r.get("ok")),
                primary_metric_name="step_ms",
                primary_metric_value=exec_ms,
                primary_metric_unit="ms",
                timing_scope="exec",
                kernel_ms=None,
                exec_ms=exec_ms,
                wall_ms=None,
                peak_gb=fnum(r.get("peak_gb")),
                forcing_mode="n/a",
                verified=verified,
                provenance_note=f"CPU threads={r.get('threads')}",
                faber_release=f_rel,
                faber_commit=f_commit or fab_commit_default,
                raw_receipt=rel,
            )
        )

    # 5. NVLink Stencil: RTX 5070, 2x A100, 8x B300
    for tier, rel in (
        ("rtx5070", "simulations/nvlink-stencil/runs/2026-12-07-v1.33.0/rtx5070_3way.json"),
        ("a100_2x", "simulations/nvlink-stencil/runs/2026-12-07-v1.33.0/a100_2x_3way.json"),
        ("b300_8x", "simulations/nvlink-stencil/runs/2026-12-07-v1.33.0/b300_8x_3way.json"),
    ):
        doc = sources[rel]
        f_rel, f_tgt, f_commit, f_asha, f_bsha = faber_meta(doc)
        env_rows.append(
            make_env_row(
                workload="nvlink_stencil",
                hardware_tier=tier,
                backend="cuda",
                schema=doc["schema"],
                date=doc["date"],
                faber_release=f_rel,
                faber_target=f_tgt,
                faber_commit=f_commit,
                faber_archive_sha256=f_asha,
                faber_binary_sha256=f_bsha,
                hardware_summary=cuda_hw_summary(doc["hardware"], tier),
                nvcc_version=doc["hardware"].get("nvcc_version"),
                torch_env=doc.get("torch_env"),
                metal_stream_copy_peak_gb_s=None,
                metal_stream_copy_rungs_note="",
                exllamav3_hmma_total=None,
                forcing_mode_nvcc="n/a",
                forcing_self_test_max_rel_err=None,
                provenance_note="",
                raw_receipt=rel,
            )
        )
        st = doc["nvlink_stencil"]
        for r in st["faber"]:
            ver = r.get("verification") or {}
            verified = bool(r.get("ok")) and ver.get("mismatches") == 0
            loop_ms = med(r.get("loop_gpu_ms"))
            exec_ms = med(r.get("exec_ms"))
            label = f"rows={r['rows']}"
            peer_iter = med(r.get("peer_bytes_per_iter"))
            gcells_loop = fnum(r.get("gcells_loop"))
            eff_gbs = round(gcells_loop * 16.0, 2) if gcells_loop is not None else None
            stencil_rows.append(
                {
                    "hardware_tier": tier,
                    "backend": "cuda",
                    "framework": "faber",
                    "variant": "faber",
                    "label": label,
                    "rows": int(r["rows"]),
                    "cells": int(r["cells"]),
                    "partitions": int(r["partitions"]),
                    "status": norm_status(None, r.get("ok")),
                    "loop_gpu_ms": loop_ms,
                    "exec_ms": exec_ms,
                    "gpu_ms_median": None,
                    "wall_ms_median": None,
                    "gcells_loop": gcells_loop,
                    "gcells_exec": fnum(r.get("gcells_exec")),
                    "eff_gb_s": eff_gbs,
                    "halo_mb_per_step": round(peer_iter / 1e6, 4) if peer_iter is not None else None,
                    "peer_bytes_per_iter": int(peer_iter) if peer_iter is not None else None,
                    "peer_bytes_total": int(r.get("peer_bytes_total", 0)),
                    "host_link_bytes_total": int(r.get("host_link_bytes_total", 0)),
                    "peak_gb": fnum(r.get("peak_gb")),
                    "seams": inum(ver.get("seams")),
                    "mismatches": inum(ver.get("mismatches")),
                    "max_err": fnum(ver.get("max_err")),
                    "verified": verified,
                    "provenance_note": "",
                    "raw_receipt": rel,
                }
            )
            summary.append(
                make_summary_row(
                    workload="nvlink_stencil",
                    hardware_tier=tier,
                    backend="cuda",
                    partitions=int(r["partitions"]),
                    problem_label=label,
                    dtype="f64",
                    framework="faber",
                    variant="faber",
                    status=norm_status(None, r.get("ok")),
                    primary_metric_name="step_ms",
                    primary_metric_value=loop_ms,
                    primary_metric_unit="ms",
                    timing_scope="loop_gpu",
                    kernel_ms=loop_ms,
                    exec_ms=exec_ms,
                    wall_ms=None,
                    peak_gb=fnum(r.get("peak_gb")),
                    forcing_mode="n/a",
                    verified=verified,
                    provenance_note="",
                    faber_release=f_rel,
                    faber_commit=f_commit or fab_commit_default,
                    raw_receipt=rel,
                )
            )
        for r in st["nvcc"]["rows"]:
            gpu_ms = fnum(r.get("gpu_ms_median"))
            wall_ms = fnum(r.get("wall_ms_median"))
            cells = int(r["rows"]) * 65536
            verified = r.get("mismatches") == 0
            stencil_rows.append(
                {
                    "hardware_tier": tier,
                    "backend": "cuda",
                    "framework": "nvcc",
                    "variant": "nvcc",
                    "label": r["label"],
                    "rows": int(r["rows"]),
                    "cells": cells,
                    "partitions": int(r["partitions"]),
                    "status": "ok",
                    "loop_gpu_ms": None,
                    "exec_ms": None,
                    "gpu_ms_median": gpu_ms,
                    "wall_ms_median": wall_ms,
                    "gcells_loop": fnum(r.get("gcells_per_s")),
                    "gcells_exec": None,
                    "eff_gb_s": fnum(r.get("eff_gb_per_s")),
                    "halo_mb_per_step": fnum(r.get("halo_mb_per_step")),
                    "peer_bytes_per_iter": None,
                    "peer_bytes_total": None,
                    "host_link_bytes_total": None,
                    "peak_gb": None,
                    "seams": inum(r.get("seams")),
                    "mismatches": inum(r.get("mismatches")),
                    "max_err": fnum(r.get("max_err")),
                    "verified": verified,
                    "provenance_note": "",
                    "raw_receipt": rel,
                }
            )
            summary.append(
                make_summary_row(
                    workload="nvlink_stencil",
                    hardware_tier=tier,
                    backend="cuda",
                    partitions=int(r["partitions"]),
                    problem_label=r["label"],
                    dtype="f64",
                    framework="nvcc",
                    variant="nvcc",
                    status="ok",
                    primary_metric_name="step_ms",
                    primary_metric_value=gpu_ms,
                    primary_metric_unit="ms",
                    timing_scope="loop_gpu",
                    kernel_ms=gpu_ms,
                    exec_ms=None,
                    wall_ms=wall_ms,
                    peak_gb=None,
                    forcing_mode="n/a",
                    verified=verified,
                    provenance_note="",
                    faber_release=f_rel,
                    faber_commit=f_commit or fab_commit_default,
                    raw_receipt=rel,
                )
            )
        for r in st["pytorch"]:
            status = norm_status(r.get("status"))
            variant = "pytorch_compile" if r.get("compiled") else "pytorch_eager"
            gpu_ms = fnum(r.get("gpu_ms_median")) if status == "ok" else None
            wall_ms = fnum(r.get("wall_ms_median")) if status == "ok" else None
            parts = int(r["partitions"])
            peak_per = fnum(r.get("peak_gb_per_gpu")) if status == "ok" else None
            peak_total = round(peak_per * parts, 3) if peak_per is not None else None
            cells = int(r["rows"]) * 65536
            verified = (r.get("mismatches") == 0) if status == "ok" else None
            note = "Out of memory on GPU" if status == "oom" else ""
            stencil_rows.append(
                {
                    "hardware_tier": tier,
                    "backend": "cuda",
                    "framework": "pytorch",
                    "variant": variant,
                    "label": r["label"],
                    "rows": int(r["rows"]),
                    "cells": cells,
                    "partitions": parts,
                    "status": status,
                    "loop_gpu_ms": None,
                    "exec_ms": None,
                    "gpu_ms_median": gpu_ms,
                    "wall_ms_median": wall_ms,
                    "gcells_loop": fnum(r.get("gcells_per_s")) if status == "ok" else None,
                    "gcells_exec": None,
                    "eff_gb_s": fnum(r.get("eff_gb_per_s")) if status == "ok" else None,
                    "halo_mb_per_step": None,
                    "peer_bytes_per_iter": None,
                    "peer_bytes_total": None,
                    "host_link_bytes_total": None,
                    "peak_gb": peak_total,
                    "seams": inum(r.get("seams")) if status == "ok" else None,
                    "mismatches": inum(r.get("mismatches")) if status == "ok" else None,
                    "max_err": fnum(r.get("max_err")) if status == "ok" else None,
                    "verified": verified,
                    "provenance_note": note,
                    "raw_receipt": rel,
                }
            )
            summary.append(
                make_summary_row(
                    workload="nvlink_stencil",
                    hardware_tier=tier,
                    backend="cuda",
                    partitions=parts,
                    problem_label=r["label"],
                    dtype="f64",
                    framework="pytorch",
                    variant=variant,
                    status=status,
                    primary_metric_name="step_ms",
                    primary_metric_value=gpu_ms,
                    primary_metric_unit="ms",
                    timing_scope="loop_gpu",
                    kernel_ms=gpu_ms,
                    exec_ms=None,
                    wall_ms=wall_ms,
                    peak_gb=peak_total,
                    forcing_mode="n/a",
                    verified=verified,
                    provenance_note=note,
                    faber_release=f_rel,
                    faber_commit=f_commit or fab_commit_default,
                    raw_receipt=rel,
                )
            )

    # 6. Global Flood: M5 Max CPU
    rel = "simulations/global-flood/runs/2026-12-07-v1.33.0/apple_m5_max_cpu.json"
    doc = sources[rel]
    f_rel, f_tgt, f_commit, f_asha, f_bsha = faber_meta(doc)
    env_rows.append(
        make_env_row(
            workload="global_flood",
            hardware_tier="apple_m5_max",
            backend="cpu",
            schema=doc["schema"],
            date=doc["date"],
            faber_release=f_rel,
            faber_target=f_tgt,
            faber_commit=f_commit,
            faber_archive_sha256=f_asha,
            faber_binary_sha256=f_bsha,
            hardware_summary=apple_hw_summary(doc["hardware"]),
            nvcc_version=None,
            torch_env=None,
            metal_stream_copy_peak_gb_s=None,
            metal_stream_copy_rungs_note="",
            exllamav3_hmma_total=None,
            forcing_mode_nvcc="n/a",
            forcing_self_test_max_rel_err=None,
            provenance_note="Multicore CPU backend (native f64; dynamic crust-flip forcing)",
            raw_receipt=rel,
        )
    )
    for r in doc["global_flood_cpu"]:
        ver = r.get("verification") or {}
        mass_ppb = inum(ver.get("final_mass_error_ppb"))
        verified = bool(r.get("ok")) and mass_ppb == 0
        exec_ms = med(r.get("exec_ms"))
        rung = f"C{r['n']}"
        flood_rows.append(
            {
                "hardware_tier": "apple_m5_max",
                "backend": "cpu",
                "framework": "faber",
                "variant": "faber_cpu",
                "rung": rung,
                "n": int(r["n"]),
                "cells": int(r["cells"]),
                "partitions": int(r["partitions"]),
                "status": norm_status(None, r.get("ok")),
                "forcing_mode": "dynamic_crust_flip",
                "forcing_self_test_max_rel_err": None,
                "loop_gpu_ms": None,
                "exec_ms": exec_ms,
                "gpu_ms_median": None,
                "wall_ms_median": None,
                "mcells_loop": None,
                "mcells_exec": fnum(r.get("mcells_exec")),
                "dt_s": None,
                "peak_gb": fnum(r.get("peak_gb")),
                "mass_error_ppb": mass_ppb,
                "verified": verified,
                "provenance_note": f"CPU threads={r.get('threads')}",
                "raw_receipt": rel,
            }
        )
        summary.append(
            make_summary_row(
                workload="global_flood",
                hardware_tier="apple_m5_max",
                backend="cpu",
                partitions=int(r["partitions"]),
                problem_label=rung,
                dtype="f64",
                framework="faber",
                variant="faber_cpu",
                status=norm_status(None, r.get("ok")),
                primary_metric_name="step_ms",
                primary_metric_value=exec_ms,
                primary_metric_unit="ms",
                timing_scope="exec",
                kernel_ms=None,
                exec_ms=exec_ms,
                wall_ms=None,
                peak_gb=fnum(r.get("peak_gb")),
                forcing_mode="dynamic_crust_flip",
                verified=verified,
                provenance_note=f"CPU threads={r.get('threads')}",
                faber_release=f_rel,
                faber_commit=f_commit or fab_commit_default,
                raw_receipt=rel,
            )
        )

    # 7. Global Flood: RTX 5070, 1x A100, 1x B300
    for tier, rel in (
        ("rtx5070", "simulations/global-flood/runs/2026-12-07-v1.33.0/rtx5070_3way.json"),
        ("a100_1x", "simulations/global-flood/runs/2026-12-07-v1.33.0/a100_1x_3way.json"),
        ("b300_1x", "simulations/global-flood/runs/2026-12-07-v1.33.0/b300_1x_3way.json"),
    ):
        doc = sources[rel]
        f_rel, f_tgt, f_commit, f_asha, f_bsha = faber_meta(doc)
        gf = doc["global_flood"]
        nv = gf["nvcc"]
        nv_forcing_mode = nv.get("forcing_mode") or "unknown"
        nv_forcing_note = nv.get("forcing_note") or ""
        self_test = nv.get("forcing_self_test") or {}
        self_test_err = fnum(self_test.get("max_rel_err"))
        env_rows.append(
            make_env_row(
                workload="global_flood",
                hardware_tier=tier,
                backend="cuda",
                schema=doc["schema"],
                date=doc["date"],
                faber_release=f_rel,
                faber_target=f_tgt,
                faber_commit=f_commit,
                faber_archive_sha256=f_asha,
                faber_binary_sha256=f_bsha,
                hardware_summary=cuda_hw_summary(doc["hardware"], tier),
                nvcc_version=doc["hardware"].get("nvcc_version"),
                torch_env=doc.get("torch_env"),
                metal_stream_copy_peak_gb_s=None,
                metal_stream_copy_rungs_note="",
                exllamav3_hmma_total=None,
                forcing_mode_nvcc=nv_forcing_mode,
                forcing_self_test_max_rel_err=self_test_err,
                provenance_note=nv_forcing_note,
                raw_receipt=rel,
            )
        )
        for r in gf["faber"]:
            ver = r.get("verification") or {}
            mass_ppb = inum(ver.get("final_mass_error_ppb"))
            verified = bool(r.get("ok")) and mass_ppb == 0
            loop_ms = med(r.get("loop_gpu_ms"))
            exec_ms = med(r.get("exec_ms"))
            rung = f"C{r['n']}"
            flood_rows.append(
                {
                    "hardware_tier": tier,
                    "backend": "cuda",
                    "framework": "faber",
                    "variant": "faber",
                    "rung": rung,
                    "n": int(r["n"]),
                    "cells": int(r["cells"]),
                    "partitions": int(r["partitions"]),
                    "status": norm_status(None, r.get("ok")),
                    "forcing_mode": "dynamic_crust_flip",
                    "forcing_self_test_max_rel_err": None,
                    "loop_gpu_ms": loop_ms,
                    "exec_ms": exec_ms,
                    "gpu_ms_median": None,
                    "wall_ms_median": None,
                    "mcells_loop": fnum(r.get("mcells_loop")),
                    "mcells_exec": fnum(r.get("mcells_exec")),
                    "dt_s": None,
                    "peak_gb": fnum(r.get("peak_gb")),
                    "mass_error_ppb": mass_ppb,
                    "verified": verified,
                    "provenance_note": "",
                    "raw_receipt": rel,
                }
            )
            summary.append(
                make_summary_row(
                    workload="global_flood",
                    hardware_tier=tier,
                    backend="cuda",
                    partitions=int(r["partitions"]),
                    problem_label=rung,
                    dtype="f64",
                    framework="faber",
                    variant="faber",
                    status=norm_status(None, r.get("ok")),
                    primary_metric_name="step_ms",
                    primary_metric_value=loop_ms,
                    primary_metric_unit="ms",
                    timing_scope="loop_gpu",
                    kernel_ms=loop_ms,
                    exec_ms=exec_ms,
                    wall_ms=None,
                    peak_gb=fnum(r.get("peak_gb")),
                    forcing_mode="dynamic_crust_flip",
                    verified=verified,
                    provenance_note="",
                    faber_release=f_rel,
                    faber_commit=f_commit or fab_commit_default,
                    raw_receipt=rel,
                )
            )
        for r in nv["rows"]:
            status = norm_status(r.get("status"))
            gpu_ms = fnum(r.get("gpu_ms_median")) if status == "ok" else None
            wall_ms = fnum(r.get("wall_ms_median")) if status == "ok" else None
            mass_ppb = inum(r.get("mass_error_ppb")) if status == "ok" else None
            verified = (mass_ppb == 0) if status == "ok" else None
            flood_rows.append(
                {
                    "hardware_tier": tier,
                    "backend": "cuda",
                    "framework": "nvcc",
                    "variant": f"nvcc_{nv_forcing_mode}",
                    "rung": r["rung"],
                    "n": int(r["n"]),
                    "cells": int(r["cells"]),
                    "partitions": 1,
                    "status": status,
                    "forcing_mode": nv_forcing_mode,
                    "forcing_self_test_max_rel_err": self_test_err,
                    "loop_gpu_ms": None,
                    "exec_ms": None,
                    "gpu_ms_median": gpu_ms,
                    "wall_ms_median": wall_ms,
                    "mcells_loop": fnum(r.get("mcells_per_s")) if status == "ok" else None,
                    "mcells_exec": None,
                    "dt_s": fnum(r.get("dt_s")) if status == "ok" else None,
                    "peak_gb": fnum(r.get("peak_gb")) if status == "ok" else None,
                    "mass_error_ppb": mass_ppb,
                    "verified": verified,
                    "provenance_note": nv_forcing_note,
                    "raw_receipt": rel,
                }
            )
            summary.append(
                make_summary_row(
                    workload="global_flood",
                    hardware_tier=tier,
                    backend="cuda",
                    partitions=1,
                    problem_label=r["rung"],
                    dtype="f64",
                    framework="nvcc",
                    variant=f"nvcc_{nv_forcing_mode}",
                    status=status,
                    primary_metric_name="step_ms",
                    primary_metric_value=gpu_ms,
                    primary_metric_unit="ms",
                    timing_scope="loop_gpu",
                    kernel_ms=gpu_ms,
                    exec_ms=None,
                    wall_ms=wall_ms,
                    peak_gb=fnum(r.get("peak_gb")) if status == "ok" else None,
                    forcing_mode=nv_forcing_mode,
                    verified=verified,
                    provenance_note=nv_forcing_note,
                    faber_release=f_rel,
                    faber_commit=f_commit or fab_commit_default,
                    raw_receipt=rel,
                )
            )
        for r in gf["pytorch"]:
            status = norm_status(r.get("status"))
            variant = "pytorch_compile" if r.get("compiled") else "pytorch_eager"
            gpu_ms = fnum(r.get("gpu_ms_median")) if status == "ok" else None
            wall_ms = fnum(r.get("wall_ms_median")) if status == "ok" else None
            mass_ppb = inum(r.get("mass_error_ppb")) if status == "ok" else None
            cells = inum(r.get("cells")) if r.get("cells") is not None else 6 * (int(r["n"]) + 4) ** 2
            verified = (mass_ppb == 0) if status == "ok" else None
            note = "Out of memory on GPU" if status == "oom" else ""
            flood_rows.append(
                {
                    "hardware_tier": tier,
                    "backend": "cuda",
                    "framework": "pytorch",
                    "variant": variant,
                    "rung": r["rung"],
                    "n": int(r["n"]),
                    "cells": cells,
                    "partitions": 1,
                    "status": status,
                    "forcing_mode": "dynamic_crust_flip",
                    "forcing_self_test_max_rel_err": None,
                    "loop_gpu_ms": None,
                    "exec_ms": None,
                    "gpu_ms_median": gpu_ms,
                    "wall_ms_median": wall_ms,
                    "mcells_loop": fnum(r.get("mcells_per_s")) if status == "ok" else None,
                    "mcells_exec": None,
                    "dt_s": fnum(r.get("dt_s")) if status == "ok" else None,
                    "peak_gb": fnum(r.get("peak_gb")) if status == "ok" else None,
                    "mass_error_ppb": mass_ppb,
                    "verified": verified,
                    "provenance_note": note,
                    "raw_receipt": rel,
                }
            )
            summary.append(
                make_summary_row(
                    workload="global_flood",
                    hardware_tier=tier,
                    backend="cuda",
                    partitions=1,
                    problem_label=r["rung"],
                    dtype="f64",
                    framework="pytorch",
                    variant=variant,
                    status=status,
                    primary_metric_name="step_ms",
                    primary_metric_value=gpu_ms,
                    primary_metric_unit="ms",
                    timing_scope="loop_gpu",
                    kernel_ms=gpu_ms,
                    exec_ms=None,
                    wall_ms=wall_ms,
                    peak_gb=fnum(r.get("peak_gb")) if status == "ok" else None,
                    forcing_mode="dynamic_crust_flip",
                    verified=verified,
                    provenance_note=note,
                    faber_release=f_rel,
                    faber_commit=f_commit or fab_commit_default,
                    raw_receipt=rel,
                )
            )

    # 8. Fusion Containment: Apple Silicon Metal (M1 + M5 Max)
    rel = "simulations/fusion-containment/runs/2026-12-07-v1.33.0/apple_silicon_metal.json"
    doc = sources[rel]
    f_rel, f_tgt, f_commit, f_asha, f_bsha = faber_meta(doc)
    for tier in ("apple_m1", "apple_m5_max"):
        block = doc[tier]
        env_rows.append(
            make_env_row(
                workload="fusion_containment",
                hardware_tier=tier,
                backend="metal",
                schema=doc["schema"],
                date=doc["date"],
                faber_release=f_rel,
                faber_target=f_tgt,
                faber_commit=f_commit,
                faber_archive_sha256=f_asha,
                faber_binary_sha256=f_bsha,
                hardware_summary=apple_hw_summary(block["hardware"]),
                nvcc_version=None,
                torch_env=None,
                metal_stream_copy_peak_gb_s=None,
                metal_stream_copy_rungs_note="",
                exllamav3_hmma_total=None,
                forcing_mode_nvcc="n/a",
                forcing_self_test_max_rel_err=None,
                provenance_note="Metal f32 execution",
                raw_receipt=rel,
            )
        )
        for r in block["fusion_metal"]:
            args = r["args"]
            parts = int(r["partitions"])
            total_particles = int(args[0]) * int(args[3])
            exec_ms = med(r.get("exec_ms"))
            gpu_busy_ms = med(r.get("gpu_busy_ms"))
            gpu_per_part = med(r.get("gpu_busy_per_part_ms"))
            wall_ms = med(r.get("wall_ms"))
            verified = bool(r.get("ok")) and (r.get("verification") or {}).get("mismatches") == 0
            fusion_rows.append(
                {
                    "hardware_tier": tier,
                    "backend": "metal",
                    "framework": "faber",
                    "variant": "faber_f32",
                    "label": r["label"],
                    "precision": r["precision"],
                    "particles_per_bank": int(args[0]),
                    "steps_per_epoch": int(args[1]),
                    "epochs": int(args[2]),
                    "num_banks": int(args[3]),
                    "total_particles": total_particles,
                    "partitions": parts,
                    "status": norm_status(None, r.get("ok")),
                    "exec_ms_median": exec_ms,
                    "gpu_busy_ms_median": gpu_busy_ms,
                    "gpu_busy_per_part_ms_median": gpu_per_part,
                    "wall_ms_median": wall_ms,
                    "sat_pct_median": med(r.get("sat_pct")),
                    "gsteps_gpu": None,
                    "gsteps_exec": None,
                    "peak_gb": fnum(r.get("peak_gb")),
                    "peer_bytes_total": int(r.get("peer_bytes_total", 0)),
                    "max_e_drift": None,
                    "max_pphi_drift": None,
                    "mismatches": inum((r.get("verification") or {}).get("mismatches")),
                    "verified": verified,
                    "provenance_note": "",
                    "raw_receipt": rel,
                }
            )
            summary.append(
                make_summary_row(
                    workload="fusion_containment",
                    hardware_tier=tier,
                    backend="metal",
                    partitions=parts,
                    problem_label=r["label"],
                    dtype=r["precision"],
                    framework="faber",
                    variant="faber_f32",
                    status=norm_status(None, r.get("ok")),
                    primary_metric_name="gpu_busy_per_part_ms",
                    primary_metric_value=gpu_per_part,
                    primary_metric_unit="ms",
                    timing_scope="gpu_busy_per_part",
                    kernel_ms=gpu_per_part,
                    exec_ms=exec_ms,
                    wall_ms=wall_ms,
                    peak_gb=fnum(r.get("peak_gb")),
                    forcing_mode="n/a",
                    verified=verified,
                    provenance_note="",
                    faber_release=f_rel,
                    faber_commit=f_commit or fab_commit_default,
                    raw_receipt=rel,
                )
            )

    # 9. Fusion Containment: RTX 5070 + 8x B300
    for tier, rel in (
        ("rtx5070", "simulations/fusion-containment/runs/2026-12-07-v1.33.0/rtx5070_2way.json"),
        ("b300_8x", "simulations/fusion-containment/runs/2026-12-07-v1.33.0/b300_8x_2way.json"),
    ):
        doc = sources[rel]
        f_rel, f_tgt, f_commit, f_asha, f_bsha = faber_meta(doc)
        env_rows.append(
            make_env_row(
                workload="fusion_containment",
                hardware_tier=tier,
                backend="cuda",
                schema=doc["schema"],
                date=doc["date"],
                faber_release=f_rel,
                faber_target=f_tgt,
                faber_commit=f_commit,
                faber_archive_sha256=f_asha,
                faber_binary_sha256=f_bsha,
                hardware_summary=cuda_hw_summary(doc["hardware"], tier),
                nvcc_version=doc["hardware"].get("nvcc_version"),
                torch_env=None,
                metal_stream_copy_peak_gb_s=None,
                metal_stream_copy_rungs_note="",
                exllamav3_hmma_total=None,
                forcing_mode_nvcc="n/a",
                forcing_self_test_max_rel_err=None,
                provenance_note="",
                raw_receipt=rel,
            )
        )
        fc = doc["fusion_containment"]
        for fab_key, prec in (("faber_f32", "f32"), ("faber_f64", "f64")):
            for r in fc[fab_key]:
                args = r["args"]
                parts = int(r["partitions"])
                total_particles = int(args[0]) * int(args[3])
                exec_ms = med(r.get("exec_ms"))
                gpu_busy_ms = med(r.get("gpu_busy_ms"))
                gpu_per_part = med(r.get("gpu_busy_per_part_ms"))
                wall_ms = med(r.get("wall_ms"))
                verified = bool(r.get("ok")) and (r.get("verification") or {}).get("mismatches") == 0
                fusion_rows.append(
                    {
                        "hardware_tier": tier,
                        "backend": "cuda",
                        "framework": "faber",
                        "variant": fab_key,
                        "label": r["label"],
                        "precision": prec,
                        "particles_per_bank": int(args[0]),
                        "steps_per_epoch": int(args[1]),
                        "epochs": int(args[2]),
                        "num_banks": int(args[3]),
                        "total_particles": total_particles,
                        "partitions": parts,
                        "status": norm_status(None, r.get("ok")),
                        "exec_ms_median": exec_ms,
                        "gpu_busy_ms_median": gpu_busy_ms,
                        "gpu_busy_per_part_ms_median": gpu_per_part,
                        "wall_ms_median": wall_ms,
                        "sat_pct_median": med(r.get("sat_pct")),
                        "gsteps_gpu": None,
                        "gsteps_exec": None,
                        "peak_gb": fnum(r.get("peak_gb")),
                        "peer_bytes_total": int(r.get("peer_bytes_total", 0)),
                        "max_e_drift": None,
                        "max_pphi_drift": None,
                        "mismatches": inum((r.get("verification") or {}).get("mismatches")),
                        "verified": verified,
                        "provenance_note": "",
                        "raw_receipt": rel,
                    }
                )
                summary.append(
                    make_summary_row(
                        workload="fusion_containment",
                        hardware_tier=tier,
                        backend="cuda",
                        partitions=parts,
                        problem_label=r["label"],
                        dtype=prec,
                        framework="faber",
                        variant=fab_key,
                        status=norm_status(None, r.get("ok")),
                        primary_metric_name="gpu_busy_per_part_ms",
                        primary_metric_value=gpu_per_part,
                        primary_metric_unit="ms",
                        timing_scope="gpu_busy_per_part",
                        kernel_ms=gpu_per_part,
                        exec_ms=exec_ms,
                        wall_ms=wall_ms,
                        peak_gb=fnum(r.get("peak_gb")),
                        forcing_mode="n/a",
                        verified=verified,
                        provenance_note="",
                        faber_release=f_rel,
                        faber_commit=f_commit or fab_commit_default,
                        raw_receipt=rel,
                    )
                )

        for nv_key, prec, nv_note in (
            ("nvcc_f32_fast_math", "f32", "nvcc -O3 --use_fast_math"),
            ("nvcc_f32_ieee", "f32", "nvcc -O3 strict IEEE f32 (no --use_fast_math)"),
            ("nvcc_f64", "f64", "nvcc -O3 native f64"),
        ):
            for r in fc[nv_key]["runs"]:
                args = r["args"]
                parts = int(args[7]) if len(args) > 7 else 1
                label = r.get("label") or fusion_label_from_args(args, parts)
                total_particles = int(args[0]) * int(args[3])
                exec_ms = med(r.get("exec_ms"))
                gpu_busy_ms = med(r.get("gpu_busy_ms"))
                gpu_per_part = round(gpu_busy_ms / parts, 4) if gpu_busy_ms is not None else None
                sat_pct = med(r.get("sat_pct"))
                if sat_pct is None and gpu_busy_ms is not None and exec_ms:
                    sat_pct = round(100.0 * gpu_busy_ms / (parts * exec_ms), 2)
                fusion_rows.append(
                    {
                        "hardware_tier": tier,
                        "backend": "cuda",
                        "framework": "nvcc",
                        "variant": nv_key,
                        "label": label,
                        "precision": prec,
                        "particles_per_bank": int(args[0]),
                        "steps_per_epoch": int(args[1]),
                        "epochs": int(args[2]),
                        "num_banks": int(args[3]),
                        "total_particles": total_particles,
                        "partitions": parts,
                        "status": norm_status(None, r.get("ok")),
                        "exec_ms_median": exec_ms,
                        "gpu_busy_ms_median": gpu_busy_ms,
                        "gpu_busy_per_part_ms_median": gpu_per_part,
                        "wall_ms_median": None,
                        "sat_pct_median": sat_pct,
                        "gsteps_gpu": med(r.get("gsteps_gpu")),
                        "gsteps_exec": med(r.get("gsteps_exec")),
                        "peak_gb": None,
                        "peer_bytes_total": None,
                        "max_e_drift": fnum(r.get("max_e_drift")),
                        "max_pphi_drift": fnum(r.get("max_pphi_drift")),
                        "mismatches": None,
                        "verified": None,
                        "provenance_note": nv_note,
                        "raw_receipt": rel,
                    }
                )
                summary.append(
                    make_summary_row(
                        workload="fusion_containment",
                        hardware_tier=tier,
                        backend="cuda",
                        partitions=parts,
                        problem_label=label,
                        dtype=prec,
                        framework="nvcc",
                        variant=nv_key,
                        status=norm_status(None, r.get("ok")),
                        primary_metric_name="gpu_busy_per_part_ms",
                        primary_metric_value=gpu_per_part,
                        primary_metric_unit="ms",
                        timing_scope="gpu_busy_per_part",
                        kernel_ms=gpu_per_part,
                        exec_ms=exec_ms,
                        wall_ms=None,
                        peak_gb=None,
                        forcing_mode="n/a",
                        verified=None,
                        provenance_note=nv_note,
                        faber_release=f_rel,
                        faber_commit=f_commit or fab_commit_default,
                        raw_receipt=rel,
                    )
                )

    # Deterministic sorting for clean PR diffs
    summary.sort(
        key=lambda r: (
            WORKLOAD_ORDER[r["workload"]],
            TIER_ORDER[r["hardware_tier"]],
            r["partitions"],
            r["dtype"],
            r["problem_label"],
            r["framework"],
            r["variant"],
        )
    )
    exl3_rows.sort(
        key=lambda r: (
            TIER_ORDER[r["hardware_tier"]],
            r["partitions"],
            r["rows"],
            r["layers"],
            r["label"],
            r["framework"],
            r["variant"],
        )
    )
    stencil_rows.sort(
        key=lambda r: (
            TIER_ORDER[r["hardware_tier"]],
            r["partitions"],
            r["rows"],
            r["framework"],
            r["variant"],
        )
    )
    flood_rows.sort(
        key=lambda r: (
            TIER_ORDER[r["hardware_tier"]],
            r["n"],
            r["framework"],
            r["variant"],
        )
    )
    fusion_rows.sort(
        key=lambda r: (
            TIER_ORDER[r["hardware_tier"]],
            r["precision"],
            r["partitions"],
            r["total_particles"],
            r["label"],
            r["framework"],
            r["variant"],
        )
    )
    env_rows.sort(
        key=lambda r: (
            WORKLOAD_ORDER[r["workload"]],
            TIER_ORDER[r["hardware_tier"]],
            r["backend"],
        )
    )

    return {
        "summary": summary,
        "exl3_trellis_slab": exl3_rows,
        "nvlink_stencil": stencil_rows,
        "global_flood": flood_rows,
        "fusion_containment": fusion_rows,
        "environments": env_rows,
    }


def serialize_jsonl(rows: list[dict[str, Any]]) -> bytes:
    lines = [json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) for row in rows]
    return ("\n".join(lines) + "\n").encode("utf-8")


def write_or_check(tables: dict[str, list[dict[str, Any]]], *, check_only: bool) -> int:
    stale: list[str] = []
    for config_name, rows in tables.items():
        out_path = DATASET_DIR / "data" / config_name / "test.jsonl"
        payload = serialize_jsonl(rows)
        if check_only:
            if not out_path.is_file() or out_path.read_bytes() != payload:
                stale.append(out_path.relative_to(DATASET_DIR).as_posix())
        else:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(payload)
    if check_only:
        if stale:
            print(f"export.py --check: stale split(s): {stale}", file=sys.stderr)
            return 1
        counts = ", ".join(f"{k}={len(v)}" for k, v in tables.items())
        print(f"export.py --check: ok ({counts})")
        return 0
    counts = ", ".join(f"{k}={len(v)}" for k, v in tables.items())
    print(f"export.py: wrote {len(tables)} configs ({counts})")
    return 0


def stage_hf_bundle(manifest: dict[str, Any], tables: dict[str, list[dict[str, Any]]], stage_dir: Path) -> int:
    stage_dir = stage_dir.resolve()
    repo_root = REPO_ROOT.resolve()
    if (
        stage_dir == repo_root
        or repo_root in stage_dir.parents
        or stage_dir in repo_root.parents
    ):
        print(
            "ERROR: --stage directory must be outside (and not an ancestor of) the proof git repository",
            file=sys.stderr,
        )
        return 1

    if stage_dir.exists():
        if not stage_dir.is_dir() or any(stage_dir.iterdir()):
            print(
                f"ERROR: --stage destination {stage_dir} already exists and is not an empty directory; "
                "pass a new or empty path",
                file=sys.stderr,
            )
            return 1
    else:
        stage_dir.mkdir(parents=True, exist_ok=True)

    for rel in ("README.md", "manifest.toml"):
        shutil.copy2(DATASET_DIR / rel, stage_dir / rel)

    for config_name, rows in tables.items():
        dst = stage_dir / "data" / config_name / "test.jsonl"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(serialize_jsonl(rows))

    for entry in manifest["source_runs"]:
        src = REPO_ROOT / entry["path"]
        dst = stage_dir / entry["raw_dest"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    sums: list[str] = []
    for path in sorted(stage_dir.rglob("*")):
        if path.is_file():
            rel = path.relative_to(stage_dir).as_posix()
            sums.append(f"{sha256_file(path)}  {rel}")
    (stage_dir / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    print(f"export.py --stage: assembled {len(sums)} files into {stage_dir}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export faberlang/paper-01-gpu-scaling HF dataset splits.")
    parser.add_argument("--check", action="store_true", help="Verify committed data/*.jsonl files are up to date")
    parser.add_argument("--stage", type=Path, default=None, help="Assemble complete HF upload bundle outside proof/")
    args = parser.parse_args(argv)

    manifest = tomllib.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    sources = load_verified_sources(manifest)
    tables = build_all_tables(manifest, sources)

    if args.stage is not None:
        return stage_hf_bundle(manifest, tables, args.stage)
    return write_or_check(tables, check_only=args.check)


if __name__ == "__main__":
    sys.exit(main())
