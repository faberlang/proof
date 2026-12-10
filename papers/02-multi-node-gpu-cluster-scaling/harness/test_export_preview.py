#!/usr/bin/env python3
"""Unit tests for papers/02-multi-node-gpu-cluster-scaling/harness/export_preview.py."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

HARNESS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = HARNESS_DIR.parents[2]
DATASET_LINT = REPO_ROOT / "skills" / "datasets" / "scripts" / "dataset-lint.py"

if str(HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(HARNESS_DIR))

import export_preview as ep  # noqa: E402


def _sample_receipt(run_id: str = "20261208-120000-abc123", study: str = "study2-scaling") -> dict:
    return {
        "schema": "paper02-cluster-bench-v2",
        "schema_version": 2,
        "date": "2026-12-08",
        "run_id": run_id,
        "study": study,
        "scaling_mode": "both",
        "tier_requested": "auto",
        "tier_resolved": "48gb",
        "network_regime": "same_dc_overlay",
        "topology_class": "homogeneous_multipod",
        "topology": "2x1",
        "hardware_tier": "2x1_a40",
        "backend": "cuda",
        "num_pods": 2,
        "total_partitions": 2,
        "faber": {
            "version": "faber 1.34.0",
            "release": "faber-v1.34.0",
            "commit": "aec519beac000000000000000000000000000000",
            "tarball_sha256": "a" * 64,
            "binary_sha256": "b" * 64,
        },
        "cost": {
            "total_rate_usd_per_hr": 0.78,
            "total_elapsed_s": 120.5,
            "estimated_cost_usd": 0.0261,
        },
        "nodes": [
            {"node": "pod-0", "sku": "NVIDIA A40", "gpus": 1, "region": "US-KS-2", "rate_usd_per_hr": 0.39},
            {"node": "pod-1", "sku": "NVIDIA A40", "gpus": 1, "region": "US-KS-2", "rate_usd_per_hr": 0.39},
        ],
        "environments": [
            {
                "node": "pod-0",
                "sku": "NVIDIA A40",
                "gpus": 1,
                "region": "US-KS-2",
                "rate_usd_per_hr": 0.39,
                "nvidia_smi": [
                    {
                        "index": 0,
                        "name": "NVIDIA A40",
                        "memory_total_mib": 46068.0,
                        "clocks_max_sm_mhz": 1740,
                        "clocks_max_mem_mhz": 7251,
                        "power_limit_w": 300.0,
                        "driver_version": "550.90.07",
                        "compute_cap": "8.6",
                    }
                ],
                "topo_matrix_summary": "single-gpu",
                "nvcc_version": "Cuda compilation tools, release 12.8",
                "python_version": "3.11.9",
                "torch_version": "2.8.0+cu128",
                "torch_cuda_version": "12.8",
                "nccl_version": "2.26.2",
                "triton_version": "3.3.0",
                "exllamav3_available": False,
                "faber_version": "faber 1.34.0",
                "faber_release": "faber-v1.34.0",
                "faber_tarball_sha256": "a" * 64,
                "faber_binary_sha256": "b" * 64,
                "os_info": "Linux-x86_64",
            },
            {
                "node": "pod-1",
                "sku": "NVIDIA A40",
                "gpus": 1,
                "region": "US-KS-2",
                "rate_usd_per_hr": 0.39,
                "nvidia_smi": [
                    {
                        "index": 0,
                        "name": "NVIDIA A40",
                        "memory_total_mib": 46068.0,
                        "clocks_max_sm_mhz": 1740,
                        "clocks_max_mem_mhz": 7251,
                        "power_limit_w": 300.0,
                        "driver_version": "550.90.07",
                        "compute_cap": "8.6",
                    }
                ],
                "topo_matrix_summary": "single-gpu",
                "nvcc_version": "Cuda compilation tools, release 12.8",
                "python_version": "3.11.9",
                "torch_version": "2.8.0+cu128",
                "torch_cuda_version": "12.8",
                "nccl_version": "2.26.2",
                "triton_version": None,
                "exllamav3_available": False,
                "faber_version": "faber 1.34.0",
                "faber_release": "faber-v1.34.0",
                "faber_tarball_sha256": "a" * 64,
                "faber_binary_sha256": "b" * 64,
                "os_info": "Linux-x86_64",
            },
        ],
        "roofline": {
            "rtt_probes_per_pair": 10,
            "rtt_matrix_ms": [
                {
                    "from_node": "pod-0",
                    "to_node": "pod-1",
                    "from_region": "US-KS-2",
                    "to_region": "US-KS-2",
                    "samples_ok": 10,
                    "min_ms": 0.42,
                    "median_ms": 0.55,
                    "p95_ms": 0.71,
                    "max_ms": 0.85,
                },
                {
                    "from_node": "pod-1",
                    "to_node": "pod-0",
                    "from_region": "US-KS-2",
                    "to_region": "US-KS-2",
                    "samples_ok": 10,
                    "min_ms": 0.44,
                    "median_ms": 0.58,
                    "p95_ms": 0.73,
                    "max_ms": 0.88,
                },
            ],
            "rtt_summary_ms": {"min_ms": 0.42, "median_ms": 0.565, "p95_ms": 0.73, "max_ms": 0.88},
            "tcp_transfer_mib": 16,
            "tcp_throughput": [
                {
                    "from_node": "pod-0",
                    "to_node": "pod-1",
                    "from_region": "US-KS-2",
                    "to_region": "US-KS-2",
                    "transfer_mib": 16,
                    "tcp_1stream_gbps": 2.45,
                    "tcp_4stream_gbps": 6.82,
                }
            ],
            "tcp_summary_gbps": {
                "min_1stream_gbps": 2.45,
                "median_1stream_gbps": 2.45,
                "min_4stream_gbps": 6.82,
                "median_4stream_gbps": 6.82,
            },
        },
        "benchmarks": [
            {
                "workload": "nvlink-stencil",
                "scaling_mode": "strong",
                "framework": "faber",
                "variant": "faber",
                "backend": "cuda",
                "transport_stack": "faber_mtls_tcp",
                "timing_scope": "loop_gpu",
                "label": "rows=4096",
                "rows": 4096,
                "cells": 4096 * 65536,
                "partitions": 2,
                "n_lo": 4,
                "n_hi": 12,
                "reps": 3,
                "status": "ok",
                "verified": True,
                "eof_noise": 0,
                "loop_gpu_ms": 4.25,
                "gpu_busy_slope_ms": 4.26,
                "max_partition_gpu_ms": 4.31,
                "exec_ms": 7.12,
                "wall_ms": 7.9,
                "gcells_loop": 63.16,
                "gcells_exec": 37.7,
                "eff_gb_s_loop": 1010.56,
                "eff_gb_s_exec": 603.2,
                "halo_mb_per_step": 1.0486,
                "peer_bytes_per_iter": 0,
                "network_bytes_per_iter": 1048576,
                "host_staged_bytes_per_iter": 0,
                "peak_gb": 4.32,
                "span": {
                    "peer_bytes": 0,
                    "network_bytes": 12582912,
                    "host_staged_bytes": 160,
                    "blocking_wait_ns": 15000000,
                    "host_blocked_ns": 3000000,
                    "capacity": {"slab_bytes": 4294967296, "replicated_bytes": 0},
                    "links": [
                        {"from": 0, "to": 1, "class": "cluster-peer", "transfers": 12, "bytes": 6291456},
                        {"from": 1, "to": 0, "class": "cluster-peer", "transfers": 12, "bytes": 6291456},
                    ],
                },
                "verification": {"seams": 21, "mismatches": 0, "max_err": 0.0, "verified": True},
                "provenance_note": "",
            },
            {
                "workload": "nvlink-stencil",
                "scaling_mode": "strong",
                "framework": "pytorch",
                "variant": "pytorch_eager",
                "backend": "cuda",
                "transport_stack": "pytorch_nccl_tcp",
                "timing_scope": "nccl_event",
                "label": "rows=8192",
                "rows": 8192,
                "cells": 8192 * 65536,
                "partitions": 2,
                "reps": 3,
                "status": "oom",
                "verified": None,
                "eof_noise": 0,
                "gpu_ms_median": None,
                "wall_ms_median": None,
                "peak_gb": None,
                "verification": {"seams": None, "mismatches": None, "max_err": None},
                "provenance_note": "CUDA OOM preserved explicitly",
            },
            {
                "workload": "exl3-trellis-slab",
                "scaling_mode": "strong",
                "framework": "faber",
                "variant": "faber",
                "backend": "cuda",
                "transport_stack": "faber_mtls_tcp",
                "timing_scope": "loop_gpu",
                "label": "4.30GB_8.59B",
                "rows": 262144,
                "layers": 2,
                "codebook": "trellis_4bpw",
                "shape_id": None,
                "rb_gb": 4.2971,
                "partitions": 2,
                "n_lo": 1,
                "n_hi": 4,
                "reps": 3,
                "status": "ok",
                "verified": True,
                "eof_noise": 0,
                "loop_gpu_ms": 5.1,
                "gpu_busy_slope_ms": 5.11,
                "max_partition_gpu_ms": 5.15,
                "exec_ms": 6.4,
                "wall_ms": 7.1,
                "real_gb_s_loop": 842.57,
                "real_gb_s_exec": 671.42,
                "fp16_equiv_gb_s_loop": 3368.5,
                "decode_tok_s_loop": 196.08,
                "decode_tok_s_exec": 156.25,
                "peer_bytes_per_iter": 0,
                "network_bytes_per_iter": 65776,
                "host_staged_bytes_per_iter": 0,
                "peak_gb": 4.41,
                "span": {
                    "peer_bytes": 0,
                    "network_bytes": 263104,
                    "host_staged_bytes": 192,
                    "blocking_wait_ns": 8000000,
                    "host_blocked_ns": 1500000,
                    "capacity": {"slab_bytes": 4294967296, "replicated_bytes": 65536},
                    "links": [
                        {"from": 0, "to": 1, "class": "cluster-peer", "transfers": 4, "bytes": 131552},
                    ],
                },
                "verification": {"seams": 46, "mismatches": 0, "verified": True},
                "provenance_note": "",
            },
            {
                "workload": "fusion-containment",
                "scaling_mode": "strong",
                "framework": "faber",
                "variant": "faber_f32",
                "precision": "f32",
                "backend": "cuda",
                "transport_stack": "faber_mtls_tcp",
                "timing_scope": "gpu_busy_per_part",
                "label": "33.6Mx4_P2",
                "particles_per_bank": 33554432,
                "num_banks": 4,
                "total_particles": 134217728,
                "epochs": 2,
                "steps_per_epoch": 128,
                "ripple_bps": 150,
                "coll_bps": 0,
                "partitions": 2,
                "reps": 3,
                "status": "ok",
                "verified": True,
                "eof_noise": 0,
                "gpu_busy_ms_median": 2400.0,
                "gpu_busy_per_part_ms_median": 1200.0,
                "max_partition_gpu_ms_median": 1210.0,
                "exec_ms_median": 1320.0,
                "wall_ms_median": 1850.0,
                "sat_pct_median": 90.909,
                "peak_gb": 5.81,
                "span": {
                    "peer_bytes": 0,
                    "network_bytes": 67600,
                    "host_staged_bytes": 160,
                    "blocking_wait_ns": 5000000,
                    "host_blocked_ns": 2000000,
                    "capacity": {"slab_bytes": 5800000000, "replicated_bytes": 67600},
                    "links": [
                        {"from": 0, "to": 1, "class": "cluster-peer", "transfers": 2, "bytes": 33800},
                    ],
                },
                "verification": {
                    "bank0_steps": 412345678,
                    "max_e_drift": 0.00021,
                    "max_pphi_drift": 0.0011,
                    "seams": 32,
                    "mismatches": 0,
                    "verified": True,
                },
                "provenance_note": "",
            },
        ],
    }


class TestExportPreview(unittest.TestCase):
    def test_roundtrip_determinism_check_and_dataset_lint(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            runs_dir = root / "runs"
            runs_dir.mkdir()
            receipt_path = runs_dir / "study2-2x1-sample.json"
            receipt_path.write_text(json.dumps(_sample_receipt(), indent=2) + "\n", encoding="utf-8")

            ds_dir = root / "datasets" / "paper-02-cluster-scaling"
            ds_dir.mkdir(parents=True)

            # First export + lint-check + preview card
            rc1 = ep.main([
                "--receipts", str(receipt_path),
                "--out-dir", str(ds_dir),
                "--repo-root", str(root),
                "--lint-check",
                "--write-card",
            ])
            self.assertEqual(rc1, 0)

            # Capture exact bytes from first export
            first_bytes = {
                name: (ds_dir / "data" / name / "test.jsonl").read_bytes()
                for name in ep.SPLIT_NAMES
            }

            # --check must pass cleanly
            rc_check = ep.main([
                "--receipts", str(receipt_path),
                "--out-dir", str(ds_dir),
                "--repo-root", str(root),
                "--check",
                "--lint-check",
            ])
            self.assertEqual(rc_check, 0)

            # Re-export must be byte-identical
            rc2 = ep.main([
                "--receipts", str(receipt_path),
                "--out-dir", str(ds_dir),
                "--repo-root", str(root),
                "--lint-check",
            ])
            self.assertEqual(rc2, 0)
            for name in ep.SPLIT_NAMES:
                self.assertEqual(first_bytes[name], (ds_dir / "data" / name / "test.jsonl").read_bytes())

            # Validate directly against skills/datasets/scripts/dataset-lint.py!
            cp = subprocess.run(
                [
                    sys.executable,
                    str(DATASET_LINT),
                    "--dataset-dir", str(ds_dir),
                    "--repo-root", str(root),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(cp.returncode, 0, msg=f"dataset-lint failed:\n{cp.stdout}\n{cp.stderr}")

            # Verify --check catches CRLF-only line-ending drift byte-for-byte
            summary_path = ds_dir / "data" / "summary" / "test.jsonl"
            original_summary = summary_path.read_bytes()
            self.assertIn(b"\n", original_summary)
            summary_path.write_bytes(original_summary.replace(b"\n", b"\r\n"))
            rc_crlf = ep.main([
                "--receipts", str(receipt_path),
                "--out-dir", str(ds_dir),
                "--repo-root", str(root),
                "--check",
            ])
            self.assertEqual(rc_crlf, 1)

            # Verify --check catches content drift
            summary_path.write_bytes(original_summary + b"\n")
            rc_drift = ep.main([
                "--receipts", str(receipt_path),
                "--out-dir", str(ds_dir),
                "--repo-root", str(root),
                "--check",
            ])
            self.assertEqual(rc_drift, 1)

    def test_lint_catches_nested_mixed_and_nan_and_missing_discriminators(self) -> None:
        bad_tables = {name: [] for name in ep.SPLIT_NAMES}
        bad_tables["summary"] = [
            {
                "study": "dry-run-smoke",
                "val": 1.0,
                "nested": {"a": 1},
            },
            {
                "study": "dry-run-smoke",
                "val": "not-a-float",
                "nested": {"a": 2},
            },
        ]
        errs = ep.lint_exported_tables(bad_tables, allow_empty_splits=True)
        joined = "\n".join(errs)
        self.assertIn("missing required discriminator", joined)
        self.assertIn("nested dict", joined)
        self.assertIn("mixes float and str", joined)

        nan_tables = {name: [] for name in ep.SPLIT_NAMES}
        base_row = {k: "ok" for k in ep.REQUIRED_DISCRIMINATORS}
        base_row["verified"] = True
        base_row["eof_noise"] = 0
        base_row["metric"] = float("nan")
        nan_tables["summary"] = [base_row]
        nan_errs = ep.lint_exported_tables(nan_tables, allow_empty_splits=True)
        self.assertTrue(any("non-finite" in e for e in nan_errs))


if __name__ == "__main__":
    unittest.main()
