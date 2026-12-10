#!/usr/bin/env python3
"""Deterministic HF Dataset dry-run exporter for faberlang/paper-02-cluster-scaling.

Reads one or more scrubbed JSON receipts produced by `cluster_bench.py` and
exports six flat, Arrow/Parquet-safe JSONL splits aligned with Paper 01 and
`skills/datasets/scripts/dataset-lint.py`:
  - summary (default cross-workload comparison table)
  - nvlink_stencil
  - exl3_trellis_slab
  - fusion_containment
  - topology_links
  - environments

Modes:
  python3 export_preview.py --receipts <file-or-dir>... --out-dir <dir>
  python3 export_preview.py --receipts <file-or-dir>... --out-dir <dir> --check
  python3 export_preview.py --receipts <file-or-dir>... --out-dir <dir> --lint-check
  python3 export_preview.py --receipts <file-or-dir>... --out-dir <dir> --write-card
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

SPLIT_NAMES = (
    "summary",
    "nvlink_stencil",
    "exl3_trellis_slab",
    "fusion_containment",
    "topology_links",
    "environments",
)

REQUIRED_DISCRIMINATORS = (
    "study",
    "scaling_mode",
    "network_regime",
    "topology_class",
    "transport_stack",
    "timing_scope",
    "status",
    "verified",
    "eof_noise",
    "raw_receipt",
)

WORKLOAD_ORDER = {
    "nvlink_stencil": 0,
    "exl3_trellis_slab": 1,
    "fusion_containment": 2,
}

LOCAL_PATH_RE = re.compile(r"(?:file://|(?:^|[\s\"'`(=])/(?:[Uu]sers|[Hh]ome|[Vv]olumes)/)")


def _fnum(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    f = float(val)
    if math.isnan(f) or math.isinf(f):
        return None
    return f


def _inum(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    return int(round(float(val)))


def _bval(val: Any) -> bool | None:
    if val is None:
        return None
    return bool(val)


def _norm_status(val: Any) -> str:
    low = str(val or "").strip().lower()
    if low in ("ok", "oom", "timeout", "error"):
        return low
    return "error"


def _norm_workload_name(raw: str) -> str:
    return raw.replace("-", "_")


def _safe_raw_receipt_ref(path: Path, repo_root: Path | None) -> str:
    if repo_root is not None:
        try:
            rel = path.resolve().relative_to(repo_root.resolve()).as_posix()
            if not rel.startswith(".."):
                return rel
        except ValueError:
            pass
    return path.name


def collect_receipt_paths(inputs: list[str]) -> list[Path]:
    """Expand files and directories into a deterministically sorted list of JSON receipt paths."""
    found: list[Path] = []
    seen: set[Path] = set()
    for raw in inputs:
        p = Path(raw).expanduser()
        if p.is_dir():
            for child in sorted(p.glob("*.json")):
                rp = child.resolve()
                if rp not in seen:
                    seen.add(rp)
                    found.append(child)
        elif p.is_file():
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                found.append(p)
        else:
            raise FileNotFoundError(f"receipt input not found: {raw}")
    found.sort(key=lambda x: x.as_posix())
    return found


def _span_fields(rec: dict[str, Any]) -> tuple[int | None, int | None, int | None, float | None, float | None, int | None, int | None]:
    span = rec.get("span")
    if not isinstance(span, dict) or not span:
        return None, None, None, None, None, None, None
    cap = span.get("capacity") or {}
    bw_ns = span.get("blocking_wait_ns")
    hb_ns = span.get("host_blocked_ns")
    return (
        _inum(span.get("peer_bytes")),
        _inum(span.get("network_bytes")),
        _inum(span.get("host_staged_bytes")),
        round(float(bw_ns) / 1e6, 4) if bw_ns is not None else None,
        round(float(hb_ns) / 1e6, 4) if hb_ns is not None else None,
        _inum(cap.get("slab_bytes")),
        _inum(cap.get("replicated_bytes")),
    )


def _primary_metric_for_record(wl_norm: str, rec: dict[str, Any], status: str) -> tuple[str, float | None, str, float | None, float | None, float | None]:
    """Return (metric_name, metric_val, metric_unit, kernel_ms, exec_ms, wall_ms)."""
    timing_scope = str(rec.get("timing_scope") or "loop_gpu")
    if wl_norm == "nvlink_stencil":
        loop_ms = _fnum(rec.get("loop_gpu_ms")) if status == "ok" else None
        gpu_med = _fnum(rec.get("gpu_ms_median")) if status == "ok" else None
        exec_ms = _fnum(rec.get("exec_ms")) if status == "ok" else None
        wall_ms = _fnum(rec.get("wall_ms") if rec.get("wall_ms") is not None else rec.get("wall_ms_median")) if status == "ok" else None
        kernel_ms = loop_ms if loop_ms is not None else gpu_med
        prim = exec_ms if timing_scope == "exec" else kernel_ms
        return "step_ms", prim, "ms", kernel_ms, exec_ms, wall_ms

    if wl_norm == "exl3_trellis_slab":
        loop_ms = _fnum(rec.get("loop_gpu_ms")) if status == "ok" else None
        gpu_med = _fnum(rec.get("gpu_ms_median")) if status == "ok" else None
        exec_ms = _fnum(rec.get("exec_ms")) if status == "ok" else None
        wall_ms = _fnum(rec.get("wall_ms") if rec.get("wall_ms") is not None else rec.get("wall_ms_median")) if status == "ok" else None
        kernel_ms = loop_ms if loop_ms is not None else gpu_med
        real_loop = _fnum(rec.get("real_gb_s_loop")) if status == "ok" else None
        real_exec = _fnum(rec.get("real_gb_s_exec")) if status == "ok" else None
        if timing_scope == "exec":
            return "real_gb_s_exec", real_exec, "GB/s", kernel_ms, exec_ms, wall_ms
        return "real_gb_s_loop", real_loop, "GB/s", kernel_ms, exec_ms, wall_ms

    # fusion_containment
    gpu_pp = _fnum(rec.get("gpu_busy_per_part_ms_median")) if status == "ok" else None
    exec_ms = _fnum(rec.get("exec_ms_median")) if status == "ok" else None
    wall_ms = _fnum(rec.get("wall_ms_median")) if status == "ok" else None
    if timing_scope == "exec":
        return "exec_ms", exec_ms, "ms", gpu_pp, exec_ms, wall_ms
    return "gpu_busy_per_part_ms", gpu_pp, "ms", gpu_pp, exec_ms, wall_ms


def build_tables_from_receipts(
    receipt_docs: list[tuple[str, dict[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    """Deterministically transform (raw_receipt_ref, receipt_dict) pairs into the 6 Paper 02 splits."""
    summary_rows: list[dict[str, Any]] = []
    stencil_rows: list[dict[str, Any]] = []
    exl3_rows: list[dict[str, Any]] = []
    fusion_rows: list[dict[str, Any]] = []
    link_rows: list[dict[str, Any]] = []
    env_rows: list[dict[str, Any]] = []

    for raw_ref, doc in sorted(receipt_docs, key=lambda pair: (str(pair[1].get("run_id", "")), pair[0])):
        run_id = str(doc.get("run_id") or "")
        date = str(doc.get("date") or "")
        study = str(doc.get("study") or "dry-run-smoke")
        default_scaling = str(doc.get("scaling_mode") or "smoke")
        net_regime = str(doc.get("network_regime") or "same_dc_overlay")
        topo_class = str(doc.get("topology_class") or "homogeneous_multipod")
        topology = str(doc.get("topology") or "1x1")
        hw_tier = str(doc.get("hardware_tier") or topology)
        backend_default = str(doc.get("backend") or "cuda")
        num_pods = int(doc.get("num_pods") or len(doc.get("nodes") or []) or 1)
        total_partitions = int(doc.get("total_partitions") or 1)
        fab = doc.get("faber") or {}
        fab_version = str(fab.get("version") or "")
        fab_release = str(fab.get("release") or fab_version or "faber-edge")
        fab_commit = str(fab.get("commit") or "") if fab.get("commit") is not None else None
        fab_tar_sha = str(fab.get("tarball_sha256")) if fab.get("tarball_sha256") else None
        fab_bin_sha = str(fab.get("binary_sha256")) if fab.get("binary_sha256") else None
        cost = doc.get("cost") or {}

        roofline = doc.get("roofline") or {}
        rtt_sum = roofline.get("rtt_summary_ms") or {}
        tcp_sum = roofline.get("tcp_summary_gbps") or {}
        rf_rtt_med = _fnum(rtt_sum.get("median_ms"))
        rf_rtt_max = _fnum(rtt_sum.get("max_ms"))
        rf_tcp1_med = _fnum(tcp_sum.get("median_1stream_gbps"))
        rf_tcp4_med = _fnum(tcp_sum.get("median_4stream_gbps"))

        benchmarks = doc.get("benchmarks") or []
        run_eof_total = sum(int(b.get("eof_noise") or 0) for b in benchmarks)
        run_all_ok = all(_norm_status(b.get("status")) == "ok" for b in benchmarks) if benchmarks else True
        run_status = "ok" if run_all_ok else "error"
        ver_flags = [b.get("verified") for b in benchmarks if b.get("verified") is not None]
        run_verified: bool | None = (
            False if any(v is False for v in ver_flags) else (True if ver_flags else None)
        )
        default_transport = "faber_mtls_tcp" if num_pods > 1 else "faber_local"

        # 1. Environments split (one flat row per pod)
        envs = doc.get("environments") or []
        for env in sorted(envs, key=lambda e: str(e.get("node", ""))):
            smis = env.get("nvidia_smi") or []
            g0 = smis[0] if smis and isinstance(smis[0], dict) else {}
            env_rows.append({
                "run_id": run_id,
                "date": date,
                "study": study,
                "scaling_mode": default_scaling,
                "network_regime": net_regime,
                "topology_class": topo_class,
                "transport_stack": default_transport,
                "timing_scope": "environment",
                "topology": topology,
                "num_pods": num_pods,
                "partitions": total_partitions,
                "hardware_tier": hw_tier,
                "backend": backend_default,
                "node": str(env.get("node") or "pod-0"),
                "region": str(env.get("region") or "unknown"),
                "sku": str(env.get("sku") or "unknown"),
                "gpus": int(env.get("gpus") or 1),
                "gpu_name": str(g0.get("name")) if g0.get("name") else None,
                "memory_total_mib": _fnum(g0.get("memory_total_mib")),
                "clocks_max_sm_mhz": _inum(g0.get("clocks_max_sm_mhz")),
                "clocks_max_mem_mhz": _inum(g0.get("clocks_max_mem_mhz")),
                "power_limit_w": _fnum(g0.get("power_limit_w")),
                "driver_version": str(g0.get("driver_version")) if g0.get("driver_version") else None,
                "compute_cap": str(g0.get("compute_cap")) if g0.get("compute_cap") else None,
                "topo_matrix_summary": str(env.get("topo_matrix_summary") or "n/a"),
                "os_info": str(env.get("os_info") or ""),
                "rate_usd_per_hr": _fnum(env.get("rate_usd_per_hr")),
                "run_total_rate_usd_per_hr": _fnum(cost.get("total_rate_usd_per_hr")),
                "run_elapsed_s": _fnum(cost.get("total_elapsed_s")),
                "run_estimated_cost_usd": _fnum(cost.get("estimated_cost_usd")),
                "faber_version": str(env.get("faber_version") or fab_version),
                "faber_release": str(env.get("faber_release") or fab_release),
                "faber_commit": fab_commit,
                "faber_tarball_sha256": str(env.get("faber_tarball_sha256")) if env.get("faber_tarball_sha256") else fab_tar_sha,
                "faber_binary_sha256": str(env.get("faber_binary_sha256")) if env.get("faber_binary_sha256") else fab_bin_sha,
                "nvcc_version": str(env.get("nvcc_version")) if env.get("nvcc_version") else None,
                "python_version": str(env.get("python_version")) if env.get("python_version") else None,
                "torch_version": str(env.get("torch_version")) if env.get("torch_version") else None,
                "torch_cuda_version": str(env.get("torch_cuda_version")) if env.get("torch_cuda_version") else None,
                "nccl_version": str(env.get("nccl_version")) if env.get("nccl_version") else None,
                "triton_version": str(env.get("triton_version")) if env.get("triton_version") else None,
                "exllamav3_available": bool(env.get("exllamav3_available", False)),
                "roofline_rtt_median_ms": rf_rtt_med,
                "roofline_rtt_max_ms": rf_rtt_max,
                "roofline_tcp_1stream_median_gbps": rf_tcp1_med,
                "roofline_tcp_4stream_median_gbps": rf_tcp4_med,
                "status": run_status,
                "verified": run_verified,
                "eof_noise": run_eof_total,
                "provenance_note": "",
                "raw_receipt": raw_ref,
            })

        # 2. Topology links split: roofline RTT + roofline TCP throughput
        rf_link_class = "loopback_tcp" if net_regime == "local_loopback" else "overlay_tcp"
        for row in roofline.get("rtt_matrix_ms") or []:
            link_rows.append({
                "run_id": run_id,
                "study": study,
                "scaling_mode": default_scaling,
                "network_regime": net_regime,
                "topology_class": topo_class,
                "transport_stack": "raw_tcp_probe",
                "timing_scope": "rtt_probe",
                "topology": topology,
                "num_pods": num_pods,
                "partitions": total_partitions,
                "record_kind": "roofline_rtt",
                "workload": "roofline",
                "problem_label": "rtt_matrix",
                "framework": "stdlib_socket",
                "variant": "tcp_rtt",
                "from_endpoint": str(row.get("from_node") or "pod-0"),
                "to_endpoint": str(row.get("to_node") or "pod-0"),
                "from_region": str(row.get("from_region") or "unknown"),
                "to_region": str(row.get("to_region") or "unknown"),
                "link_class": rf_link_class,
                "rtt_min_ms": _fnum(row.get("min_ms")),
                "rtt_median_ms": _fnum(row.get("median_ms")),
                "rtt_p95_ms": _fnum(row.get("p95_ms")),
                "rtt_max_ms": _fnum(row.get("max_ms")),
                "tcp_transfer_mib": None,
                "tcp_1stream_gbps": None,
                "tcp_4stream_gbps": None,
                "transfers": _inum(row.get("samples_ok")),
                "bytes_total": None,
                "status": "ok" if int(row.get("samples_ok") or 0) > 0 else "error",
                "verified": True if int(row.get("samples_ok") or 0) > 0 else False,
                "eof_noise": 0,
                "raw_receipt": raw_ref,
            })

        for row in roofline.get("tcp_throughput") or []:
            bw1 = _fnum(row.get("tcp_1stream_gbps"))
            bw4 = _fnum(row.get("tcp_4stream_gbps"))
            ok_bw = bw1 is not None or bw4 is not None
            link_rows.append({
                "run_id": run_id,
                "study": study,
                "scaling_mode": default_scaling,
                "network_regime": net_regime,
                "topology_class": topo_class,
                "transport_stack": "raw_tcp_probe",
                "timing_scope": "tcp_roofline",
                "topology": topology,
                "num_pods": num_pods,
                "partitions": total_partitions,
                "record_kind": "roofline_tcp",
                "workload": "roofline",
                "problem_label": f"tcp_{row.get('transfer_mib', 0)}mib",
                "framework": "stdlib_socket",
                "variant": "tcp_1_4_stream",
                "from_endpoint": str(row.get("from_node") or "pod-0"),
                "to_endpoint": str(row.get("to_node") or "pod-0"),
                "from_region": str(row.get("from_region") or "unknown"),
                "to_region": str(row.get("to_region") or "unknown"),
                "link_class": rf_link_class,
                "rtt_min_ms": None,
                "rtt_median_ms": None,
                "rtt_p95_ms": None,
                "rtt_max_ms": None,
                "tcp_transfer_mib": _inum(row.get("transfer_mib")),
                "tcp_1stream_gbps": bw1,
                "tcp_4stream_gbps": bw4,
                "transfers": None,
                "bytes_total": _inum(row.get("transfer_mib")) * 1024 * 1024 if row.get("transfer_mib") is not None else None,
                "status": "ok" if ok_bw else "error",
                "verified": True if ok_bw else False,
                "eof_noise": 0,
                "raw_receipt": raw_ref,
            })

        # 3. Benchmark splits (summary + workload-specific + span.links)
        for rec in benchmarks:
            wl_norm = _norm_workload_name(str(rec.get("workload") or ""))
            status = _norm_status(rec.get("status"))
            verified = _bval(rec.get("verified"))
            eof_noise = _inum(rec.get("eof_noise"))
            scaling_mode = str(rec.get("scaling_mode") or default_scaling)
            transport_stack = str(rec.get("transport_stack") or default_transport)
            timing_scope = str(rec.get("timing_scope") or "loop_gpu")
            backend = str(rec.get("backend") or backend_default)
            framework = str(rec.get("framework") or "faber")
            variant = str(rec.get("variant") or framework)
            label = str(rec.get("label") or "")
            parts = int(rec.get("partitions") or total_partitions)
            prov_note = str(rec.get("provenance_note") or "")
            ver = rec.get("verification") or {}

            peer_tot, net_tot, host_tot, bwait_ms, hblk_ms, slab_b, repl_b = _span_fields(rec)

            # Workload span links -> topology_links
            span = rec.get("span") or {}
            for lnk in span.get("links") or []:
                link_rows.append({
                    "run_id": run_id,
                    "study": study,
                    "scaling_mode": scaling_mode,
                    "network_regime": net_regime,
                    "topology_class": topo_class,
                    "transport_stack": transport_stack,
                    "timing_scope": timing_scope,
                    "topology": topology,
                    "num_pods": num_pods,
                    "partitions": parts,
                    "record_kind": "workload_span_link",
                    "workload": wl_norm,
                    "problem_label": label,
                    "framework": framework,
                    "variant": variant,
                    "from_endpoint": f"part-{int(lnk.get('from', 0))}",
                    "to_endpoint": f"part-{int(lnk.get('to', 0))}",
                    "from_region": "",
                    "to_region": "",
                    "link_class": str(lnk.get("class") or "unknown"),
                    "rtt_min_ms": None,
                    "rtt_median_ms": None,
                    "rtt_p95_ms": None,
                    "rtt_max_ms": None,
                    "tcp_transfer_mib": None,
                    "tcp_1stream_gbps": None,
                    "tcp_4stream_gbps": None,
                    "transfers": _inum(lnk.get("transfers")),
                    "bytes_total": _inum(lnk.get("bytes")),
                    "status": status,
                    "verified": verified,
                    "eof_noise": eof_noise,
                    "raw_receipt": raw_ref,
                })

            p_name, p_val, p_unit, kernel_ms, exec_ms, wall_ms = _primary_metric_for_record(wl_norm, rec, status)
            dtype = "f64" if wl_norm == "nvlink_stencil" else ("exl3_4bpw" if wl_norm == "exl3_trellis_slab" else str(rec.get("precision") or "f32"))
            max_part_gpu_ms = (
                _fnum(rec.get("max_partition_gpu_ms") if rec.get("max_partition_gpu_ms") is not None else rec.get("max_partition_gpu_ms_median"))
                if status == "ok"
                else None
            )

            summary_rows.append({
                "run_id": run_id,
                "workload": wl_norm,
                "study": study,
                "scaling_mode": scaling_mode,
                "network_regime": net_regime,
                "topology_class": topo_class,
                "transport_stack": transport_stack,
                "topology": topology,
                "num_pods": num_pods,
                "partitions": parts,
                "hardware_tier": hw_tier,
                "backend": backend,
                "framework": framework,
                "variant": variant,
                "problem_label": label,
                "dtype": dtype,
                "primary_metric_name": p_name,
                "primary_metric_value": p_val,
                "primary_metric_unit": p_unit,
                "timing_scope": timing_scope,
                "kernel_ms": kernel_ms,
                "max_partition_gpu_ms": max_part_gpu_ms,
                "exec_ms": exec_ms,
                "wall_ms": wall_ms,
                "peak_gb": _fnum(rec.get("peak_gb")) if status == "ok" else None,
                "peer_bytes_total": peer_tot,
                "network_bytes_total": net_tot,
                "host_staged_bytes_total": host_tot,
                "roofline_rtt_median_ms": rf_rtt_med,
                "roofline_tcp_4stream_gbps": rf_tcp4_med,
                "status": status,
                "verified": verified,
                "eof_noise": eof_noise,
                "faber_release": fab_release,
                "faber_commit": fab_commit,
                "provenance_note": prov_note,
                "raw_receipt": raw_ref,
            })

            if wl_norm == "nvlink_stencil":
                stencil_rows.append({
                    "run_id": run_id,
                    "study": study,
                    "scaling_mode": scaling_mode,
                    "network_regime": net_regime,
                    "topology_class": topo_class,
                    "transport_stack": transport_stack,
                    "timing_scope": timing_scope,
                    "topology": topology,
                    "num_pods": num_pods,
                    "partitions": parts,
                    "hardware_tier": hw_tier,
                    "backend": backend,
                    "framework": framework,
                    "variant": variant,
                    "label": label,
                    "rows": _inum(rec.get("rows")),
                    "cells": _inum(rec.get("cells")),
                    "n_lo": _inum(rec.get("n_lo")),
                    "n_hi": _inum(rec.get("n_hi")),
                    "reps": _inum(rec.get("reps")),
                    "loop_gpu_ms": _fnum(rec.get("loop_gpu_ms")) if status == "ok" else None,
                    "gpu_busy_slope_ms": _fnum(rec.get("gpu_busy_slope_ms")) if status == "ok" else None,
                    "max_partition_gpu_ms": _fnum(rec.get("max_partition_gpu_ms")) if status == "ok" else None,
                    "exec_ms": _fnum(rec.get("exec_ms")) if status == "ok" else None,
                    "gpu_ms_median": _fnum(rec.get("gpu_ms_median")) if status == "ok" else None,
                    "wall_ms_median": wall_ms,
                    "gcells_loop": _fnum(rec.get("gcells_loop")) if status == "ok" else None,
                    "gcells_exec": _fnum(rec.get("gcells_exec")) if status == "ok" else None,
                    "eff_gb_s_loop": _fnum(rec.get("eff_gb_s_loop")) if status == "ok" else None,
                    "eff_gb_s_exec": _fnum(rec.get("eff_gb_s_exec")) if status == "ok" else None,
                    "halo_mb_per_step": _fnum(rec.get("halo_mb_per_step")) if status == "ok" else None,
                    "peer_bytes_per_iter": _inum(rec.get("peer_bytes_per_iter")) if status == "ok" else None,
                    "network_bytes_per_iter": _inum(rec.get("network_bytes_per_iter")) if status == "ok" else None,
                    "host_staged_bytes_per_iter": _inum(rec.get("host_staged_bytes_per_iter")) if status == "ok" else None,
                    "peer_bytes_total": peer_tot,
                    "network_bytes_total": net_tot,
                    "host_staged_bytes_total": host_tot,
                    "blocking_wait_ms": bwait_ms,
                    "host_blocked_ms": hblk_ms,
                    "slab_bytes": slab_b,
                    "replicated_bytes": repl_b,
                    "peak_gb": _fnum(rec.get("peak_gb")) if status == "ok" else None,
                    "seams": _inum(ver.get("seams")),
                    "mismatches": _inum(ver.get("mismatches")),
                    "max_err": _fnum(ver.get("max_err")),
                    "status": status,
                    "verified": verified,
                    "eof_noise": eof_noise,
                    "provenance_note": prov_note,
                    "raw_receipt": raw_ref,
                })
            elif wl_norm == "exl3_trellis_slab":
                exl3_rows.append({
                    "run_id": run_id,
                    "study": study,
                    "scaling_mode": scaling_mode,
                    "network_regime": net_regime,
                    "topology_class": topo_class,
                    "transport_stack": transport_stack,
                    "timing_scope": timing_scope,
                    "topology": topology,
                    "num_pods": num_pods,
                    "partitions": parts,
                    "hardware_tier": hw_tier,
                    "backend": backend,
                    "framework": framework,
                    "variant": variant,
                    "label": label,
                    "rows": _inum(rec.get("rows")),
                    "layers": _inum(rec.get("layers")),
                    "n_lo": _inum(rec.get("n_lo")),
                    "n_hi": _inum(rec.get("n_hi")),
                    "reps": _inum(rec.get("reps")),
                    "codebook": str(rec.get("codebook") or "trellis_4bpw"),
                    "shape_id": _inum(rec.get("shape_id")),
                    "rb_gb": _fnum(rec.get("rb_gb")),
                    "loop_gpu_ms": _fnum(rec.get("loop_gpu_ms")) if status == "ok" else None,
                    "gpu_busy_slope_ms": _fnum(rec.get("gpu_busy_slope_ms")) if status == "ok" else None,
                    "max_partition_gpu_ms": _fnum(rec.get("max_partition_gpu_ms")) if status == "ok" else None,
                    "exec_ms": _fnum(rec.get("exec_ms")) if status == "ok" else None,
                    "gpu_ms_median": _fnum(rec.get("gpu_ms_median")) if status == "ok" else None,
                    "wall_ms_median": wall_ms,
                    "real_gb_s_loop": _fnum(rec.get("real_gb_s_loop")) if status == "ok" else None,
                    "real_gb_s_exec": _fnum(rec.get("real_gb_s_exec")) if status == "ok" else None,
                    "fp16_equiv_gb_s_loop": _fnum(rec.get("fp16_equiv_gb_s_loop")) if status == "ok" else None,
                    "decode_tok_s_loop": _fnum(rec.get("decode_tok_s_loop")) if status == "ok" else None,
                    "decode_tok_s_exec": _fnum(rec.get("decode_tok_s_exec")) if status == "ok" else None,
                    "peer_bytes_per_iter": _inum(rec.get("peer_bytes_per_iter")) if status == "ok" else None,
                    "network_bytes_per_iter": _inum(rec.get("network_bytes_per_iter")) if status == "ok" else None,
                    "host_staged_bytes_per_iter": _inum(rec.get("host_staged_bytes_per_iter")) if status == "ok" else None,
                    "peer_bytes_total": peer_tot,
                    "network_bytes_total": net_tot,
                    "host_staged_bytes_total": host_tot,
                    "blocking_wait_ms": bwait_ms,
                    "host_blocked_ms": hblk_ms,
                    "slab_bytes": slab_b,
                    "replicated_bytes": repl_b,
                    "peak_gb": _fnum(rec.get("peak_gb")) if status == "ok" else None,
                    "vram_per_gpu_gb": _fnum(rec.get("vram_per_gpu_gb")) if status == "ok" else None,
                    "seams": _inum(ver.get("seams")),
                    "mismatches": _inum(ver.get("mismatches")),
                    "status": status,
                    "verified": verified,
                    "eof_noise": eof_noise,
                    "provenance_note": prov_note,
                    "raw_receipt": raw_ref,
                })
            elif wl_norm == "fusion_containment":
                fusion_rows.append({
                    "run_id": run_id,
                    "study": study,
                    "scaling_mode": scaling_mode,
                    "network_regime": net_regime,
                    "topology_class": topo_class,
                    "transport_stack": transport_stack,
                    "timing_scope": timing_scope,
                    "topology": topology,
                    "num_pods": num_pods,
                    "partitions": parts,
                    "hardware_tier": hw_tier,
                    "backend": backend,
                    "framework": framework,
                    "variant": variant,
                    "label": label,
                    "precision": str(rec.get("precision") or "f32"),
                    "particles_per_bank": _inum(rec.get("particles_per_bank")),
                    "num_banks": _inum(rec.get("num_banks")),
                    "total_particles": _inum(rec.get("total_particles")),
                    "epochs": _inum(rec.get("epochs")),
                    "steps_per_epoch": _inum(rec.get("steps_per_epoch")),
                    "ripple_bps": _inum(rec.get("ripple_bps")),
                    "coll_bps": _inum(rec.get("coll_bps")),
                    "reps": _inum(rec.get("reps")),
                    "gpu_busy_ms_median": _fnum(rec.get("gpu_busy_ms_median")) if status == "ok" else None,
                    "gpu_busy_per_part_ms_median": _fnum(rec.get("gpu_busy_per_part_ms_median")) if status == "ok" else None,
                    "max_partition_gpu_ms_median": _fnum(rec.get("max_partition_gpu_ms_median")) if status == "ok" else None,
                    "exec_ms_median": _fnum(rec.get("exec_ms_median")) if status == "ok" else None,
                    "wall_ms_median": wall_ms,
                    "sat_pct_median": _fnum(rec.get("sat_pct_median")) if status == "ok" else None,
                    "peer_bytes_total": peer_tot,
                    "network_bytes_total": net_tot,
                    "host_staged_bytes_total": host_tot,
                    "blocking_wait_ms": bwait_ms,
                    "host_blocked_ms": hblk_ms,
                    "slab_bytes": slab_b,
                    "replicated_bytes": repl_b,
                    "peak_gb": _fnum(rec.get("peak_gb")) if status == "ok" else None,
                    "bank0_steps": _inum(ver.get("bank0_steps")),
                    "max_e_drift": _fnum(ver.get("max_e_drift")),
                    "max_pphi_drift": _fnum(ver.get("max_pphi_drift")),
                    "seams": _inum(ver.get("seams")),
                    "mismatches": _inum(ver.get("mismatches")),
                    "status": status,
                    "verified": verified,
                    "eof_noise": eof_noise,
                    "provenance_note": prov_note,
                    "raw_receipt": raw_ref,
                })

    # Deterministic sorting across all 6 splits
    summary_rows.sort(
        key=lambda r: (
            r["study"],
            WORKLOAD_ORDER.get(r["workload"], 99),
            r["scaling_mode"],
            r["partitions"],
            r["topology"],
            r["framework"],
            r["variant"],
            r["problem_label"],
            r["run_id"],
        )
    )
    stencil_rows.sort(
        key=lambda r: (r["study"], r["scaling_mode"], r["partitions"], r["topology"], r["framework"], r["variant"], r["rows"] or 0, r["run_id"])
    )
    exl3_rows.sort(
        key=lambda r: (r["study"], r["scaling_mode"], r["partitions"], r["topology"], r["framework"], r["variant"], r["rows"] or 0, r["layers"] or 0, r["run_id"])
    )
    fusion_rows.sort(
        key=lambda r: (r["study"], r["scaling_mode"], r["partitions"], r["topology"], r["framework"], r["variant"], r["particles_per_bank"] or 0, r["num_banks"] or 0, r["run_id"])
    )
    link_rows.sort(
        key=lambda r: (r["run_id"], r["record_kind"], r["workload"], r["problem_label"], r["from_endpoint"], r["to_endpoint"], r["link_class"])
    )
    env_rows.sort(key=lambda r: (r["run_id"], r["node"]))

    return {
        "summary": summary_rows,
        "nvlink_stencil": stencil_rows,
        "exl3_trellis_slab": exl3_rows,
        "fusion_containment": fusion_rows,
        "topology_links": link_rows,
        "environments": env_rows,
    }


def serialize_jsonl(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return ""
    return "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows)


def lint_exported_tables(
    tables: dict[str, list[dict[str, Any]]],
    *,
    allow_empty_splits: bool = False,
) -> list[str]:
    """Validate flat uniform scalar column types, zero NaN/Inf, no nested objects, and required discriminators."""
    errors: list[str] = []
    for split_name in SPLIT_NAMES:
        rows = tables.get(split_name, [])
        if not rows:
            if not allow_empty_splits:
                errors.append(f"{split_name}: split is empty")
            continue

        expected_keys: set[str] | None = None
        col_types: dict[str, str] = {}
        for idx, row in enumerate(rows, 1):
            if not isinstance(row, dict):
                errors.append(f"{split_name}:{idx}: row is not a dict")
                continue
            rkeys = set(row.keys())
            if expected_keys is None:
                expected_keys = rkeys
                missing_disc = [d for d in REQUIRED_DISCRIMINATORS if d not in expected_keys]
                if missing_disc:
                    errors.append(f"{split_name}: missing required discriminator column(s): {missing_disc}")
            elif rkeys != expected_keys:
                errors.append(
                    f"{split_name}:{idx}: inconsistent keys missing={sorted(expected_keys - rkeys)} extra={sorted(rkeys - expected_keys)}"
                )

            # Verify JSON serialization rejects NaN/Infinity and local paths
            try:
                line = json.dumps(row, sort_keys=True, allow_nan=False)
            except ValueError as exc:
                errors.append(f"{split_name}:{idx}: non-finite JSON value ({exc})")
                continue
            if LOCAL_PATH_RE.search(line):
                errors.append(f"{split_name}:{idx}: local filesystem path leaked in exported row")

            for col, val in row.items():
                if val is None:
                    continue
                if isinstance(val, dict):
                    errors.append(f"{split_name}:{idx}: column {col!r} contains nested dict")
                    continue
                if isinstance(val, list):
                    errors.append(f"{split_name}:{idx}: column {col!r} contains list (must be flat scalar)")
                    continue
                if isinstance(val, bool):
                    tname = "bool"
                elif isinstance(val, int):
                    tname = "int"
                elif isinstance(val, float):
                    if math.isnan(val) or math.isinf(val):
                        errors.append(f"{split_name}:{idx}: column {col!r} has non-finite float")
                        continue
                    tname = "float"
                elif isinstance(val, str):
                    tname = "str"
                else:
                    tname = type(val).__name__

                prev = col_types.get(col)
                if prev is None:
                    col_types[col] = tname
                elif prev != tname:
                    if {prev, tname} == {"int", "float"}:
                        col_types[col] = "float"
                    else:
                        errors.append(f"{split_name}:{idx}: column {col!r} mixes {prev} and {tname}")

    return errors


def write_preview_dataset_card(
    out_dir: Path,
    receipt_paths: list[Path],
    repo_root: Path | None,
    faber_release: str,
) -> None:
    """Write preview README.md + manifest.toml matching skills/datasets/scripts/dataset-lint.py."""
    readme = "\n".join([
        "---",
        'pretty_name: "Faber Paper 02 — Multi-Node GPU Cluster Scaling Benchmarks (Preview)"',
        "license: cc-by-4.0",
        "task_categories:",
        "  - other",
        "tags:",
        "  - benchmarks",
        "  - gpu",
        "  - multi-node",
        "  - cluster-scaling",
        "  - faber",
        "size_categories:",
        "  - n<1K",
        "configs:",
        "  - config_name: summary",
        "    default: true",
        "    data_files:",
        "      - split: test",
        "        path: data/summary/test.jsonl",
        "  - config_name: nvlink_stencil",
        "    data_files:",
        "      - split: test",
        "        path: data/nvlink_stencil/test.jsonl",
        "  - config_name: exl3_trellis_slab",
        "    data_files:",
        "      - split: test",
        "        path: data/exl3_trellis_slab/test.jsonl",
        "  - config_name: fusion_containment",
        "    data_files:",
        "      - split: test",
        "        path: data/fusion_containment/test.jsonl",
        "  - config_name: topology_links",
        "    data_files:",
        "      - split: test",
        "        path: data/topology_links/test.jsonl",
        "  - config_name: environments",
        "    data_files:",
        "      - split: test",
        "        path: data/environments/test.jsonl",
        "---",
        "",
        "# Faber Paper 02 — Multi-Node GPU Cluster Scaling Benchmarks (Preview)",
        "",
        "Preview Hugging Face dataset bundle deterministically exported by `export_preview.py`.",
        "",
    ])
    (out_dir / "README.md").write_text(readme, encoding="utf-8")

    manifest_lines = [
        'dataset_id = "faberlang/paper-02-cluster-scaling"',
        'version = "v0.1.0-preview"',
        f'faber_release = "{faber_release}"',
        'license = "cc-by-4.0"',
        "",
    ]
    for path in receipt_paths:
        rel = _safe_raw_receipt_ref(path, repo_root)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest_lines.extend([
            "[[source_runs]]",
            f'path = "{rel}"',
            f'sha256 = "{sha}"',
            f'raw_dest = "raw/{path.name}"',
            "",
        ])
    (out_dir / "manifest.toml").write_text("\n".join(manifest_lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--receipts", nargs="+", required=True, help="Receipt JSON file(s) or directory(ies) from cluster_bench.py")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory where data/<config>/test.jsonl splits are written/checked")
    ap.add_argument("--repo-root", type=Path, default=None, help="Optional repo root for computing relative raw_receipt references")
    ap.add_argument("--check", action="store_true", help="Verify existing exported JSONL files match freshly computed output byte-for-byte")
    ap.add_argument("--lint-check", action="store_true", help="Validate flat uniform scalar schema, zero NaN/Inf, and required discriminator columns")
    ap.add_argument("--allow-empty-splits", action="store_true", help="Allow empty splits during --lint-check (useful for single-workload receipts)")
    ap.add_argument("--write-card", action="store_true", help="Also emit preview README.md and manifest.toml alongside data/")
    args = ap.parse_args(argv)

    receipt_paths = collect_receipt_paths(args.receipts)
    if not receipt_paths:
        print("ERROR: no receipt JSON files found", file=sys.stderr)
        return 1

    receipt_docs: list[tuple[str, dict[str, Any]]] = []
    faber_release = "faber-edge"
    for p in receipt_paths:
        doc = json.loads(p.read_text(encoding="utf-8"))
        ref = _safe_raw_receipt_ref(p, args.repo_root)
        receipt_docs.append((ref, doc))
        rel_val = (doc.get("faber") or {}).get("release")
        if rel_val:
            faber_release = str(rel_val)

    tables = build_tables_from_receipts(receipt_docs)

    if args.lint_check:
        lint_errors = lint_exported_tables(tables, allow_empty_splits=args.allow_empty_splits)
        if lint_errors:
            print(f"export_preview --lint-check FAILED ({len(lint_errors)} error(s)):", file=sys.stderr)
            for err in lint_errors:
                print(f"  - {err}", file=sys.stderr)
            return 1

    out_dir = args.out_dir.expanduser().resolve()
    if args.check:
        drift: list[str] = []
        for split_name in SPLIT_NAMES:
            target = out_dir / "data" / split_name / "test.jsonl"
            expected = serialize_jsonl(tables[split_name]).encode("utf-8")
            if not target.is_file():
                drift.append(f"missing {target}")
                continue
            actual = target.read_bytes()
            if actual != expected:
                drift.append(f"drift in {target}")
        if drift:
            print("export_preview --check FAILED:", file=sys.stderr)
            for item in drift:
                print(f"  - {item}", file=sys.stderr)
            return 1
        print(f"export_preview --check ok ({len(receipt_paths)} receipt(s), {len(SPLIT_NAMES)} splits)")
        return 0

    for split_name in SPLIT_NAMES:
        split_path = out_dir / "data" / split_name / "test.jsonl"
        split_path.parent.mkdir(parents=True, exist_ok=True)
        split_path.write_bytes(serialize_jsonl(tables[split_name]).encode("utf-8"))

    if args.write_card:
        write_preview_dataset_card(out_dir, receipt_paths, args.repo_root, faber_release)

    counts = ", ".join(f"{name}={len(tables[name])}" for name in SPLIT_NAMES)
    print(f"export_preview: ok ({len(receipt_paths)} receipt(s); {counts})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
