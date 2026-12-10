#!/usr/bin/env python3
"""Unit tests for papers/02-multi-node-gpu-cluster-scaling/harness/cluster_bench.py."""

from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import tempfile
import unittest

HARNESS_DIR = pathlib.Path(__file__).resolve().parent
if str(HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(HARNESS_DIR))

import cluster_bench as cb  # noqa: E402


def _make_stats(
    *,
    partitions: int,
    execution_ns: int,
    gpu_busy_ns: int,
    entries: list[dict],
    part_gpu_ns: list[int] | None = None,
    peer_bytes: int = 0,
    network_bytes: int = 0,
    host_staged_bytes: int = 0,
    peak_bytes: int = 1_000_000_000,
    wall_ms: int = 100,
) -> dict:
    workers = []
    if part_gpu_ns is not None:
        for idx, ns in enumerate(part_gpu_ns):
            workers.append({
                "worker_id": idx + 1,
                "partitions": [{"id": idx, "gpu_busy_ns": ns, "peak_allocated_bytes": peak_bytes // max(1, partitions)}],
            })
    return {
        "kind": "faber-run-stats",
        "faber": {"version": "1.34.0", "commit": "deadbeef1234"},
        "partitions": partitions,
        "workers": max(1, len(workers)),
        "run": {"wall_ms": wall_ms, "exit": 0},
        "device": {
            "execution_ns": execution_ns,
            "gpu_busy_ns": gpu_busy_ns,
            "host_blocked_ns": 1_500_000,
            "entries": entries,
            "runtime": {
                "blocking_wait_ns": 2_500_000,
                "peak_allocated_bytes": peak_bytes,
                "span": {
                    "partitions": partitions,
                    "moved_bytes": peer_bytes + network_bytes + host_staged_bytes,
                    "transfers": 8,
                    "peer_bytes": peer_bytes,
                    "network_bytes": network_bytes,
                    "host_staged_bytes": host_staged_bytes,
                    "capacity": {
                        "sum_budget": 100_000_000_000,
                        "min_budget": 24_000_000_000,
                        "slab_bytes": 500_000_000,
                        "replicated_bytes": 65536,
                        "peak_per_partition": [peak_bytes // max(1, partitions)] * partitions,
                    },
                    "syncs": [
                        {
                            "kind": "halo-exchange",
                            "count": 8,
                            "bytes": peer_bytes + network_bytes,
                            "peer_bytes": peer_bytes,
                            "network_bytes": network_bytes,
                            "blocked_ns": 1_200_000,
                        }
                    ],
                    "links": [
                        {"from": 0, "to": 1, "class": "cluster-peer", "transfers": 4, "bytes": network_bytes // 2}
                    ]
                    if network_bytes > 0
                    else [],
                },
            },
            "cluster": {"workers": workers},
        },
    }


class TestCostEffectiveRanking(unittest.TestCase):
    def test_excludes_flagships_and_sub_24gb_and_picks_cheapest_same_dc(self) -> None:
        raw = [
            ("NVIDIA H100 80GB HBM3", 1, ["US-GA-2"], 2.49),
            ("NVIDIA B200", 1, ["US-TX-1"], 4.99),
            ("NVIDIA RTX 4000 Ada Generation", 1, ["US-KS-2"], 0.28),  # 20 GB < 24 GB
            ("NVIDIA GeForce RTX 5070", 1, ["US-KS-2"], 0.25),  # 12 GB < 24 GB
            ("NVIDIA A100-SXM4-80GB", 1, ["US-KS-2"], 1.89),
            ("NVIDIA GeForce RTX 4090", 1, ["US-IL-1", "US-KS-2"], 0.44),
            ("NVIDIA A40", 1, ["US-KS-2"], 0.39),
            ("NVIDIA L40S", 1, ["EU-CZ-1"], 0.79),
        ]
        ranked = cb.rank_cost_effective_candidates(raw, same_dc=True, exclude_dcs={"EU-CZ-1"})
        skus = [r[0] for r in ranked]
        self.assertNotIn("NVIDIA H100 80GB HBM3", skus)
        self.assertNotIn("NVIDIA B200", skus)
        self.assertNotIn("NVIDIA RTX 4000 Ada Generation", skus)
        self.assertNotIn("NVIDIA GeForce RTX 5070", skus)
        self.assertNotIn("NVIDIA L40S", skus)  # excluded DC
        self.assertEqual(ranked[0][0], "NVIDIA A40")
        self.assertEqual(ranked[0][2], ["US-KS-2"])
        self.assertEqual(ranked[1][0], "NVIDIA GeForce RTX 4090")

    def test_explicit_prefer_sku_allows_flagship_when_requested(self) -> None:
        raw = [
            ("NVIDIA A40", 1, ["US-KS-2"], 0.39),
            ("NVIDIA H100 80GB HBM3", 1, ["US-GA-2"], 2.49),
            ("NVIDIA B300", 1, ["US-TX-1"], 6.50),
        ]
        ranked = cb.rank_cost_effective_candidates(raw, prefer_skus=["NVIDIA H100 80GB HBM3"])
        self.assertEqual(len(ranked), 1)
        self.assertEqual(ranked[0][0], "NVIDIA H100 80GB HBM3")


class TestTierAndRungs(unittest.TestCase):
    def test_auto_tier_selection(self) -> None:
        self.assertEqual(cb.resolve_tier("auto", 24564.0), "24gb")
        self.assertEqual(cb.resolve_tier("auto", 46068.0), "48gb")
        self.assertEqual(cb.resolve_tier("auto", 49152.0), "48gb")
        self.assertEqual(cb.resolve_tier("auto", 81920.0), "80gb")
        self.assertEqual(cb.resolve_tier("auto", None), "24gb")
        self.assertEqual(cb.resolve_tier("smoke", 81920.0), "smoke")

    def test_smoke_rungs_exact(self) -> None:
        rungs = cb.build_workload_rungs("smoke", partitions=4, study="dry-run-smoke")
        by_wl = {r["workload"]: r for r in rungs}
        self.assertEqual(set(by_wl.keys()), {"nvlink-stencil", "exl3-trellis-slab", "fusion-containment"})
        self.assertEqual((by_wl["nvlink-stencil"]["rows"], by_wl["nvlink-stencil"]["n_lo"], by_wl["nvlink-stencil"]["n_hi"], by_wl["nvlink-stencil"]["reps"]), (256, 4, 16, 2))
        self.assertEqual((by_wl["exl3-trellis-slab"]["rows"], by_wl["exl3-trellis-slab"]["layers"], by_wl["exl3-trellis-slab"]["n_lo"], by_wl["exl3-trellis-slab"]["n_hi"]), (16384, 2, 2, 10))
        self.assertEqual((by_wl["fusion-containment"]["particles"], by_wl["fusion-containment"]["banks"], by_wl["fusion-containment"]["steps"], by_wl["fusion-containment"]["epochs"]), (65536, 4, 16, 2))

    def test_24gb_48gb_80gb_weak_scaling_proportional_to_p(self) -> None:
        r24 = cb.build_workload_rungs("24gb", partitions=8, study="study2-scaling")
        r48 = cb.build_workload_rungs("48gb", partitions=8, study="study2-scaling")
        r80 = cb.build_workload_rungs("80gb", partitions=8, study="study2-scaling")

        w24 = {r["workload"]: r for r in r24 if r["scaling_mode"] == "weak"}
        w48 = {r["workload"]: r for r in r48 if r["scaling_mode"] == "weak"}
        w80 = {r["workload"]: r for r in r80 if r["scaling_mode"] == "weak"}

        self.assertEqual(w24["nvlink-stencil"]["rows"], 8192)
        self.assertEqual(w48["nvlink-stencil"]["rows"], 16384)
        self.assertEqual(w80["nvlink-stencil"]["rows"], 32768)

        self.assertEqual(w24["exl3-trellis-slab"]["layers"], 16)
        self.assertEqual(w48["exl3-trellis-slab"]["layers"], 32)
        self.assertEqual(w80["exl3-trellis-slab"]["layers"], 64)

        self.assertEqual(w24["fusion-containment"]["banks"], 16)
        self.assertEqual(w48["fusion-containment"]["banks"], 32)
        self.assertEqual(w80["fusion-containment"]["banks"], 64)

    def test_study1_topology_tags_fixed_p_topology(self) -> None:
        rungs = cb.build_workload_rungs("24gb", partitions=8, study="study1-topology")
        self.assertTrue(rungs)
        self.assertTrue(all(r["scaling_mode"] == "fixed_p_topology" for r in rungs))


class TestTwoPointSlopeAndVerification(unittest.TestCase):
    def test_two_point_slope_math_and_max_partition_straggler(self) -> None:
        # P=4, n_lo=4, n_hi=12 => delta=8
        # Kernel init_checker stays constant (1000 us); step_diffuse grows by 64000 us total => 64 ms / (8 * 4) = 2.0 ms/iter/part
        # Partitions: [10ms, 10ms, 10ms, 18ms] delta over 8 iters => max_partition_gpu_ms = 18 / 8 = 2.25 ms
        # execution_ns delta = 24 ms over 8 iters => exec_ms = 3.0 ms
        stats_lo = _make_stats(
            partitions=4,
            execution_ns=20_000_000,
            gpu_busy_ns=32_000_000,
            entries=[{"entry": "kir_init", "gpu_us": 1000}, {"entry": "kir_step", "gpu_us": 31000}],
            part_gpu_ns=[8_000_000, 8_000_000, 8_000_000, 8_000_000],
            peer_bytes=2_000_000,
            network_bytes=4_000_000,
            host_staged_bytes=160,
            wall_ms=100,
        )
        stats_hi = _make_stats(
            partitions=4,
            execution_ns=44_000_000,
            gpu_busy_ns=96_000_000,
            entries=[{"entry": "kir_init", "gpu_us": 1000}, {"entry": "kir_step", "gpu_us": 95000}],
            part_gpu_ns=[18_000_000, 18_000_000, 18_000_000, 26_000_000],
            peer_bytes=6_000_000,
            network_bytes=12_000_000,
            host_staged_bytes=160,
            wall_ms=132,
        )
        slope = cb.compute_two_point_slope(stats_lo, stats_hi, 4, 12)
        self.assertAlmostEqual(slope["loop_gpu_ms"], 2.0, places=5)
        self.assertAlmostEqual(slope["gpu_busy_slope_ms"], 2.0, places=5)
        self.assertAlmostEqual(slope["max_partition_gpu_ms"], 2.25, places=5)
        self.assertAlmostEqual(slope["exec_ms"], 3.0, places=5)
        self.assertAlmostEqual(slope["wall_ms"], 4.0, places=5)
        self.assertAlmostEqual(slope["peer_bytes_per_iter"], 500_000.0, places=2)
        self.assertAlmostEqual(slope["network_bytes_per_iter"], 1_000_000.0, places=2)
        self.assertAlmostEqual(slope["host_staged_bytes_per_iter"], 0.0, places=2)

    def test_verification_parsers(self) -> None:
        v_st = cb.parse_workload_verification(
            "nvlink-stencil",
            "nvlink-stencil,rows,256,cols,65536,cells,16777216,steps,12\nnvlink-stencil,seam-checks,21,mismatches,0,max-err,0.0\n",
            "ok",
        )
        self.assertTrue(v_st["verified"])
        self.assertEqual(v_st["seams"], 21)
        self.assertEqual(v_st["mismatches"], 0)

        v_ex = cb.parse_workload_verification(
            "exl3-trellis-slab",
            "unit exl3_slab_linear\nseam_checks 46\nmismatches 0\n",
            "ok",
        )
        self.assertTrue(v_ex["verified"])
        self.assertEqual(v_ex["seams"], 46)

        v_fu = cb.parse_workload_verification(
            "fusion-containment",
            "fusion_scale,bank0_census,100,10,10,10,10,bank0_steps,987654,est_vram_bytes,12345\n"
            "fusion_scale,conservation,max_e_drift,0.00012,max_pphi_drift,0.00034,seam_checks,32,mismatches,0\n",
            "ok",
        )
        self.assertTrue(v_fu["verified"])
        self.assertEqual(v_fu["bank0_steps"], 987654)
        self.assertEqual(v_fu["seams"], 32)
        self.assertEqual(v_fu["mismatches"], 0)

        self.assertEqual(cb.classify_run_status(1, [0], "", "CUDA_ERROR_OUT_OF_MEMORY"), "oom")
        self.assertEqual(cb.classify_run_status(124, [], "", "", timed_out=True), "timeout")


class TestScrubbingTopologyAndLoopbackRoofline(unittest.TestCase):
    def test_scrub_receipt_removes_ips_pod_ids_tokens_and_local_paths(self) -> None:
        fake_local = chr(47) + "Us" + "ers/tester/keys/api.key"
        secret_tok = "tok_abcdef0123456789abcdef0123456789"
        raw = {
            "note": f"pod abcdef9876 at 10.42.7.19:29510 with Bearer {secret_tok} path {fake_local}",
            "stderr": '{"endpoint":"172.16.0.4:41234","host":"buildbox-internal"}',
            "faber_version": "faber 1.34.0",
            "driver": "595.112.07",
            "bad_float": float("nan"),
        }
        cleaned = cb.scrub_receipt(
            raw,
            pod_ids=["abcdef9876"],
            ip_addresses=["10.42.7.19"],
            tokens=[secret_tok],
            hostnames=["buildbox-internal"],
        )
        blob = json.dumps(cleaned)
        self.assertNotIn("abcdef9876", blob)
        self.assertNotIn("10.42.7.19", blob)
        self.assertNotIn("172.16.0.4", blob)
        self.assertNotIn(secret_tok, blob)
        self.assertNotIn("tester/keys", blob)
        self.assertNotIn("buildbox-internal", blob)
        # Preserve 3-part software versions intact
        self.assertEqual(cleaned["faber_version"], "faber 1.34.0")
        self.assertEqual(cleaned["driver"], "595.112.07")
        self.assertIsNone(cleaned["bad_float"])

    def test_classify_topology_and_network(self) -> None:
        same_dc_hom = [
            {"sku": "NVIDIA A40", "gpus": 1, "region": "US-KS-2"},
            {"sku": "NVIDIA A40", "gpus": 1, "region": "US-KS-2"},
        ]
        self.assertEqual(cb.classify_topology_and_network(same_dc_hom), ("same_dc_overlay", "homogeneous_multipod"))

        cross_dc_het = [
            {"sku": "NVIDIA A40", "gpus": 1, "region": "US-KS-2"},
            {"sku": "NVIDIA L40S", "gpus": 1, "region": "US-GA-2"},
        ]
        self.assertEqual(cb.classify_topology_and_network(cross_dc_het), ("cross_dc_wan", "heterogeneous_multipod"))

        worldwide_asym = [
            {"sku": "NVIDIA A40", "gpus": 2, "region": "US-KS-2"},
            {"sku": "NVIDIA GeForce RTX 4090", "gpus": 1, "region": "EU-CZ-1"},
        ]
        self.assertEqual(cb.classify_topology_and_network(worldwide_asym), ("worldwide_wan", "asymmetric_multipod"))

    def test_local_loopback_roofline_and_sha256sums(self) -> None:
        rf = cb.run_local_loopback_roofline(transfer_mib=1, probes=3)
        self.assertEqual(rf["rtt_probes_per_pair"], 3)
        self.assertEqual(len(rf["rtt_matrix_ms"]), 1)
        self.assertEqual(rf["rtt_matrix_ms"][0]["samples_ok"], 3)
        self.assertGreater(rf["tcp_throughput"][0]["tcp_1stream_gbps"], 0.0)
        self.assertGreater(rf["tcp_throughput"][0]["tcp_4stream_gbps"], 0.0)

        with tempfile.TemporaryDirectory() as td:
            out = pathlib.Path(td)
            p = out / "sample.json"
            p.write_text('{"ok": true}\n', encoding="utf-8")
            sums = cb.write_sha256sums(out)
            line = sums.read_text(encoding="utf-8").strip()
            expected = hashlib.sha256(p.read_bytes()).hexdigest()
            self.assertEqual(line, f"{expected}  sample.json")


class TestReviewHardeningFixes(unittest.TestCase):
    def test_cloud_coordinator_ranking_picks_lowest_median_rtt_not_index_0(self) -> None:
        # Pod 2 has lowest median peer RTT (2.5 ms); pod 0 has highest (50.0 ms).
        mesh_map = {
            0: {
                "1": {"samples_ok": 2, "median_ms": 45.0},
                "2": {"samples_ok": 2, "median_ms": 50.0},
                "3": {"samples_ok": 2, "median_ms": 55.0},
            },
            1: {
                "0": {"samples_ok": 2, "median_ms": 45.0},
                "2": {"samples_ok": 2, "median_ms": 10.0},
                "3": {"samples_ok": 2, "median_ms": 14.0},
            },
            2: {
                "0": {"samples_ok": 2, "median_ms": 3.0},
                "1": {"samples_ok": 2, "median_ms": 2.0},
                "3": {"samples_ok": 2, "median_ms": 2.5},
            },
            3: {
                "0": {"samples_ok": 2, "median_ms": 55.0},
                "1": {"samples_ok": 2, "median_ms": 14.0},
                "2": {"samples_ok": 2, "median_ms": 20.0},
            },
        }
        ranked = cb.rank_cloud_pods_by_median_rtt([0, 1, 2, 3], mesh_map)
        self.assertEqual(ranked, [2, 1, 3, 0])

    def test_cloud_overlay_ip_validation_rejects_missing_or_loopback_in_multipod(self) -> None:
        ids = ["pod_a", "pod_b"]
        meta = [{"id": "pod_a", "gpus": 1, "cost": 0.4}, {"id": "pod_b", "gpus": 1, "cost": 0.4}]
        # Missing overlay IP on pod_b must raise in multi-pod mode (never fall back to 127.0.0.1)
        info_missing = [{"globalNetworking": {"ip": "10.1.0.10"}}, {"globalNetworking": {}}]
        with self.assertRaises(RuntimeError):
            cb.resolve_cloud_overlay_ips(ids, info_missing, meta, target_pods=2)

        # Loopback IP on pod_b must also be rejected in multi-pod mode
        info_loopback = [{"globalNetworking": {"ip": "10.1.0.10"}}, {"globalNetworking": {"ip": "127.0.0.1"}}]
        with self.assertRaises(RuntimeError):
            cb.resolve_cloud_overlay_ips(ids, info_loopback, meta, target_pods=2)

        # With spare pod, pod lacking overlay IP is cleanly pruned
        ids3 = ["pod_a", "pod_b", "pod_c"]
        meta3 = [
            {"id": "pod_a", "gpus": 1, "cost": 0.4},
            {"id": "pod_b", "gpus": 1, "cost": 0.4},
            {"id": "pod_c", "gpus": 1, "cost": 0.4},
        ]
        info3 = [
            {"globalNetworking": {"ip": "10.1.0.10"}},
            {"globalNetworking": {}},
            {"globalNetworking": {"ip": "10.1.0.12"}},
        ]
        kept_ids, _kept_info, _kept_meta, kept_ips, dropped = cb.resolve_cloud_overlay_ips(
            ids3, info3, meta3, target_pods=2
        )
        self.assertEqual(kept_ids, ["pod_a", "pod_c"])
        self.assertEqual(kept_ips, ["10.1.0.10", "10.1.0.12"])
        self.assertEqual(dropped, ["pod_b"])

        # Single-pod run may still fall back to 127.0.0.1 when overlay IP is absent
        k1, _i1, _m1, ips1, d1 = cb.resolve_cloud_overlay_ips(
            ["pod_a"], [{"globalNetworking": {}}], [meta[0]], target_pods=1
        )
        self.assertEqual(k1, ["pod_a"])
        self.assertEqual(ips1, ["127.0.0.1"])
        self.assertEqual(d1, [])

    def test_validate_bench_args_rejects_same_dc_incompatible_flags(self) -> None:
        ap = cb.build_arg_parser()
        for argv in (
            ["--same-dc", "--pod-gpu-counts", "2,1"],
            ["--same-dc", "--heterogeneous-only"],
            ["--same-dc", "--allow-heterogeneous"],
            ["--pod-gpu-counts", "2,1", "--spare", "1"],
            ["--pod-gpu-counts", "2,1", "--heterogeneous-only"],
        ):
            args = ap.parse_args(argv)
            with self.assertRaises(ValueError, msg=f"expected ValueError for {argv}"):
                cb.validate_bench_args(args)

        ok_args = ap.parse_args(["--same-dc", "--pods", "4", "--gpus-per-pod", "1"])
        pod_counts, gpu_counts = cb.validate_bench_args(ok_args)
        self.assertEqual(pod_counts, [])
        self.assertEqual(gpu_counts, [1])

    def test_unknown_gpu_sku_excluded_and_post_boot_vram_floor_enforced(self) -> None:
        raw = [
            ("NVIDIA Mystery Unlisted Card", 1, ["US-KS-2"], 0.12),
            ("NVIDIA A40", 1, ["US-KS-2"], 0.39),
        ]
        ranked = cb.rank_cost_effective_candidates(raw, min_vram_gb=24)
        self.assertEqual([r[0] for r in ranked], ["NVIDIA A40"])

        # Explicitly requested unknown SKU is still allowed via --prefer-sku
        explicit = cb.rank_cost_effective_candidates(
            raw, prefer_skus=["NVIDIA Mystery Unlisted Card"], min_vram_gb=24
        )
        self.assertEqual([r[0] for r in explicit], ["NVIDIA Mystery Unlisted Card"])

        # Post-boot nvidia-smi floor check requires finite VRAM for EVERY allocated GPU
        env_16g = [{"gpus": 1, "nvidia_smi": [{"memory_total_mib": 16376.0}]}]
        env_24g = [{"gpus": 1, "nvidia_smi": [{"memory_total_mib": 24564.0}]}]
        env_48g = [{"gpus": 1, "nvidia_smi": [{"memory_total_mib": 46068.0}]}]
        env_2pod_missing = [
            {"gpus": 1, "nvidia_smi": [{"memory_total_mib": 81920.0}]},
            {"gpus": 1, "nvidia_smi": []},
        ]
        env_2gpu_partial = [
            {"gpus": 2, "nvidia_smi": [{"memory_total_mib": 46068.0}, {"memory_total_mib": float("nan")}]},
        ]
        # Missing VRAM on 1 of 2 pods fails even when pod-0 has 80 GiB (for auto and non-smoke tiers)
        with self.assertRaises(RuntimeError):
            cb.verify_discovered_vram_floor(
                env_2pod_missing, expected_gpus_per_pod=[1, 1], min_vram_gb=24, tier_requested="auto"
            )
        with self.assertRaises(RuntimeError):
            cb.verify_discovered_vram_floor(
                env_2pod_missing, expected_gpus_per_pod=[1, 1], min_vram_gb=24, resolved_tier="24gb"
            )
        # Missing/NaN VRAM on 1 of 2 GPUs on a single pod fails
        with self.assertRaises(RuntimeError):
            cb.verify_discovered_vram_floor(
                env_2gpu_partial, expected_gpus_per_pod=[2], min_vram_gb=24, tier_requested="auto"
            )
        # Low-VRAM GPU fails on non-smoke tiers even if --prefer-sku was set, unless --allow-low-vram is passed
        with self.assertRaises(RuntimeError):
            cb.verify_discovered_vram_floor(
                env_16g, expected_gpus_per_pod=[1], min_vram_gb=24, resolved_tier="24gb", allow_low_vram=False
            )
        self.assertEqual(
            cb.verify_discovered_vram_floor(
                env_16g, expected_gpus_per_pod=[1], min_vram_gb=24, resolved_tier="24gb", allow_low_vram=True
            ),
            16376.0,
        )
        self.assertEqual(
            cb.verify_discovered_vram_floor(env_24g, expected_gpus_per_pod=[1], min_vram_gb=24, resolved_tier="24gb"),
            24564.0,
        )
        self.assertEqual(
            cb.verify_discovered_vram_floor(env_48g, expected_gpus_per_pod=[1], min_vram_gb=48, resolved_tier="48gb"),
            46068.0,
        )
        # Smoke tier skips floor enforcement
        cb.verify_discovered_vram_floor(env_16g, expected_gpus_per_pod=[1], min_vram_gb=24, resolved_tier="smoke")
        # CLI parser exposes explicit --allow-low-vram flag (default False)
        ap = cb.build_arg_parser()
        self.assertFalse(ap.parse_args(["--prefer-sku", "NVIDIA RTX A4000"]).allow_low_vram)
        self.assertTrue(ap.parse_args(["--prefer-sku", "NVIDIA RTX A4000", "--allow-low-vram"]).allow_low_vram)

    def test_two_point_pair_rejects_missing_lo_stats_failed_lo_and_partial_repeats(self) -> None:
        good_stdout = "nvlink-stencil,seam-checks,21,mismatches,0,max-err,0.0\n"
        lo_stats = _make_stats(
            partitions=2,
            execution_ns=20_000_000,
            gpu_busy_ns=16_000_000,
            entries=[{"entry": "kir_step", "gpu_us": 16000}],
            part_gpu_ns=[8_000_000, 8_000_000],
            wall_ms=100,
        )
        hi_stats = _make_stats(
            partitions=2,
            execution_ns=50_000_000,
            gpu_busy_ns=48_000_000,
            entries=[{"entry": "kir_step", "gpu_us": 48000}],
            part_gpu_ns=[24_000_000, 24_000_000],
            wall_ms=130,
        )
        case = {
            "workload": "nvlink-stencil",
            "scaling_mode": "strong",
            "label": "rows=256",
            "rows": 256,
            "n_lo": 4,
            "n_hi": 16,
            "reps": 1,
        }

        # 1. Missing lo_res stats (even with coord_rc=0 and status="ok") must fail pair & rung
        calls: list[str] = []

        def exec_missing_lo_stats(tag: str, _args: list[str]) -> dict:
            calls.append(tag)
            return {
                "coord_rc": 0,
                "worker_rcs": [0],
                "status": "ok",
                "eof_noise": 0,
                "elapsed_s": 0.5,
                "stdout": good_stdout,
                "coord_stderr": "",
                "stats": None if tag.endswith("_lo") else hi_stats,
            }

        recs, _ = cb.run_benchmark_cases(
            [case],
            exec_missing_lo_stats,
            proof_root="/tmp/work/proof",
            library_home="/tmp/work",
            partitions_fallback=2,
            backend="cuda",
            transport_stack="faber_mtls_tcp",
            expected_partitions=2,
        )
        self.assertEqual(len(recs), 1)
        self.assertNotEqual(recs[0]["status"], "ok")
        self.assertNotEqual(recs[0]["verified"], True)
        self.assertIn("low_point_missing_stats", recs[0]["provenance_note"])
        # hi point should not even be trusted/executed after lo point failed
        self.assertEqual(calls, ["c0_r0_lo"])

        # 2. Failed lo_res (nonzero worker_rc) marks pair and rung failed
        def exec_failed_lo_worker(tag: str, _args: list[str]) -> dict:
            return {
                "coord_rc": 0,
                "worker_rcs": [1] if tag.endswith("_lo") else [0],
                "status": "ok",
                "eof_noise": 0,
                "elapsed_s": 0.5,
                "stdout": good_stdout,
                "coord_stderr": "",
                "stats": lo_stats if tag.endswith("_lo") else hi_stats,
            }

        recs2, _ = cb.run_benchmark_cases(
            [case],
            exec_failed_lo_worker,
            proof_root="/tmp/work/proof",
            library_home="/tmp/work",
            partitions_fallback=2,
            backend="cuda",
            transport_stack="faber_mtls_tcp",
            expected_partitions=2,
        )
        self.assertNotEqual(recs2[0]["status"], "ok")
        self.assertNotEqual(recs2[0]["verified"], True)
        self.assertIn("low_point_worker_nonzero_exit", recs2[0]["provenance_note"])

        # 3. Partial repeat failure (rep 0 ok, rep 1 failed) marks rung error + partial_repeat_failure
        case_2reps = {**case, "reps": 2}

        def exec_partial_reps(tag: str, _args: list[str]) -> dict:
            if tag == "c0_r1_hi":
                return {
                    "coord_rc": 0,
                    "worker_rcs": [0],
                    "status": "ok",
                    "eof_noise": 1,
                    "elapsed_s": 0.5,
                    "stdout": good_stdout,
                    "coord_stderr": "UnexpectedEof",
                    "stats": hi_stats,
                }
            return {
                "coord_rc": 0,
                "worker_rcs": [0],
                "status": "ok",
                "eof_noise": 0,
                "elapsed_s": 0.5,
                "stdout": good_stdout,
                "coord_stderr": "",
                "stats": lo_stats if tag.endswith("_lo") else hi_stats,
            }

        recs3, _ = cb.run_benchmark_cases(
            [case_2reps],
            exec_partial_reps,
            proof_root="/tmp/work/proof",
            library_home="/tmp/work",
            partitions_fallback=2,
            backend="cuda",
            transport_stack="faber_mtls_tcp",
            expected_partitions=2,
        )
        self.assertEqual(recs3[0]["status"], "error")
        self.assertNotEqual(recs3[0]["verified"], True)
        self.assertIn("partial_repeat_failure", recs3[0]["provenance_note"])

    def test_two_point_pair_rejects_empty_device_timings_and_slope_requires_fields(self) -> None:
        good_stdout = "nvlink-stencil,seam-checks,21,mismatches,0,max-err,0.0\n"
        good_hi_stats = _make_stats(
            partitions=2,
            execution_ns=50_000_000,
            gpu_busy_ns=48_000_000,
            entries=[{"entry": "kir_step", "gpu_us": 48000}],
            part_gpu_ns=[24_000_000, 24_000_000],
            wall_ms=130,
        )
        # Empty device: {} with matching partitions and verified=True must fail two-point gate
        empty_dev_stats = {
            "kind": "faber-run-stats",
            "partitions": 2,
            "run": {"wall_ms": 100, "exit": 0},
            "device": {},
        }
        case = {
            "workload": "nvlink-stencil",
            "scaling_mode": "strong",
            "label": "rows=256",
            "rows": 256,
            "n_lo": 4,
            "n_hi": 16,
            "reps": 1,
        }

        def exec_empty_lo_dev(tag: str, _args: list[str]) -> dict:
            return {
                "coord_rc": 0,
                "worker_rcs": [0],
                "status": "ok",
                "eof_noise": 0,
                "elapsed_s": 0.5,
                "stdout": good_stdout,
                "coord_stderr": "",
                "stats": empty_dev_stats if tag.endswith("_lo") else good_hi_stats,
            }

        recs, _ = cb.run_benchmark_cases(
            [case],
            exec_empty_lo_dev,
            proof_root="/tmp/work/proof",
            library_home="/tmp/work",
            partitions_fallback=2,
            backend="cuda",
            transport_stack="faber_mtls_tcp",
            expected_partitions=2,
        )
        self.assertNotEqual(recs[0]["status"], "ok")
        self.assertNotEqual(recs[0]["verified"], True)
        self.assertIn("low_point_missing_device_timings", recs[0]["provenance_note"])

        # GPU run missing gpu_busy_ns / entries also fails
        no_gpu_stats = {
            "kind": "faber-run-stats",
            "partitions": 2,
            "run": {"wall_ms": 100, "exit": 0},
            "device": {"execution_ns": 20_000_000},
        }
        with self.assertRaises(ValueError):
            cb.compute_two_point_slope(empty_dev_stats, good_hi_stats, 4, 16)
        with self.assertRaises(ValueError):
            cb.compute_two_point_slope(no_gpu_stats, good_hi_stats, 4, 16, backend="cuda")

        # Partially timed low-point entries (one timed entry + one entry missing gpu_us)
        # MUST fail both _validate_stats_device_timings and compute_two_point_slope
        partial_lo_stats = _make_stats(
            partitions=2,
            execution_ns=20_000_000,
            gpu_busy_ns=16_000_000,
            entries=[{"entry": "kir_init", "gpu_us": 1000}, {"entry": "kir_step"}],
        )
        full_hi_stats = _make_stats(
            partitions=2,
            execution_ns=60_000_000,
            gpu_busy_ns=48_000_000,
            entries=[{"entry": "kir_init", "gpu_us": 1000}, {"entry": "kir_step", "gpu_us": 47000}],
        )
        self.assertEqual(
            cb._validate_stats_device_timings(partial_lo_stats, backend="cuda"),
            "incomplete_entry_timings",
        )
        with self.assertRaises(ValueError):
            cb.compute_two_point_slope(partial_lo_stats, full_hi_stats, 4, 16, backend="cuda")

        def exec_partial_lo(tag: str, _args: list[str]) -> dict:
            is_lo = tag.endswith("_lo")
            return {
                "status": "ok",
                "coord_rc": 0,
                "worker_rcs": [0],
                "eof_noise": 0,
                "stdout": good_stdout,
                "coord_stderr": "",
                "worker_stderrs": [""],
                "elapsed_s": 0.2,
                "stats": partial_lo_stats if is_lo else full_hi_stats,
            }

        partial_recs, _ = cb.run_benchmark_cases(
            [case],
            exec_partial_lo,
            proof_root="/tmp/work/proof",
            library_home="/tmp/work",
            partitions_fallback=2,
            backend="cuda",
            transport_stack="faber_mtls_tcp",
            expected_partitions=2,
        )
        self.assertNotEqual(partial_recs[0]["status"], "ok")
        self.assertNotEqual(partial_recs[0]["verified"], True)
        self.assertIn("low_point_incomplete_entry_timings", partial_recs[0]["provenance_note"])

        # Mismatched entry keys (hi has kir_step missing from lo) MUST NOT substitute 0.0
        subset_lo_stats = _make_stats(
            partitions=2,
            execution_ns=20_000_000,
            gpu_busy_ns=16_000_000,
            entries=[{"entry": "kir_init", "gpu_us": 1000}],
        )
        with self.assertRaises(ValueError):
            cb.compute_two_point_slope(subset_lo_stats, full_hi_stats, 4, 16, backend="cuda")

        def exec_subset_lo(tag: str, _args: list[str]) -> dict:
            is_lo = tag.endswith("_lo")
            return {
                "status": "ok",
                "coord_rc": 0,
                "worker_rcs": [0],
                "eof_noise": 0,
                "stdout": good_stdout,
                "coord_stderr": "",
                "worker_stderrs": [""],
                "elapsed_s": 0.2,
                "stats": subset_lo_stats if is_lo else full_hi_stats,
            }

        subset_recs, _ = cb.run_benchmark_cases(
            [case],
            exec_subset_lo,
            proof_root="/tmp/work/proof",
            library_home="/tmp/work",
            partitions_fallback=2,
            backend="cuda",
            transport_stack="faber_mtls_tcp",
            expected_partitions=2,
        )
        self.assertNotEqual(subset_recs[0]["status"], "ok")
        self.assertNotEqual(subset_recs[0]["verified"], True)
        self.assertIn("invalid_two_point_slope", subset_recs[0]["provenance_note"])

    def test_baselines_require_zero_exits_emit_error_on_missing_json_and_all_ok_nonempty(self) -> None:
        st_case = {
            "workload": "nvlink-stencil",
            "scaling_mode": "strong",
            "label": "rows=256",
            "rows": 256,
            "n_lo": 4,
            "n_hi": 16,
        }
        ok_pt_row = {
            "status": "ok",
            "rows": 256,
            "partitions": 2,
            "compiled": False,
            "steps": 12,
            "reps": 2,
            "seams": 21,
            "mismatches": 0,
            "max_err": 0.0,
            "gpu_ms_median": 1.2,
            "wall_ms_median": 1.5,
            "gcells_per_s": 14.0,
            "eff_gb_per_s": 224.0,
            "peak_gb_per_gpu": 2.1,
        }
        ok_pt_json = json.dumps([ok_pt_row])
        # Non-zero worker rc must override JSON status="ok"
        pt_bad = cb.build_pytorch_stencil_baseline_record(
            st_case,
            variant="pytorch_eager",
            transport_stack="pytorch_nccl_tcp",
            total_gpus=2,
            reps=2,
            c_rc=0,
            w_rcs=[1],
            c_out="",
            c_err="Traceback at /tmp/work/proof/foo.py on pod-host-99",
            raw_json=ok_pt_json,
        )
        self.assertEqual(pt_bad["status"], "error")
        self.assertIs(pt_bad["verified"], False)
        self.assertNotIn("/tmp/work/proof", pt_bad["provenance_note"])
        self.assertNotIn("pod-host-99", pt_bad["provenance_note"])

        # Missing JSON with rc=0 still produces explicit error record
        pt_missing = cb.build_pytorch_stencil_baseline_record(
            st_case,
            variant="pytorch_eager",
            transport_stack="pytorch_nccl_tcp",
            total_gpus=2,
            reps=2,
            c_rc=0,
            w_rcs=[0],
            c_out="",
            c_err="",
            raw_json="",
        )
        self.assertEqual(pt_missing["status"], "error")
        self.assertIs(pt_missing["verified"], False)
        self.assertEqual(pt_missing["provenance_note"], "missing_baseline_json")

        # ExLlamaV3 non-zero worker rc overrides JSON status="ok"
        exl_case = {
            "workload": "exl3-trellis-slab",
            "scaling_mode": "strong",
            "label": "4.30GB_8.59B",
            "rows": 262144,
            "layers": 2,
            "n_lo": 2,
            "n_hi": 10,
        }
        ok_exl_row = {
            "status": "ok",
            "shape": 0,
            "codebook": "MUL1",
            "rows": 262144,
            "layers": 2,
            "partitions": 2,
            "iters": 8,
            "reps": 2,
            "gpu_ms_median": 5.1,
            "wall_ms_median": 5.8,
            "real_gb_per_s": 500.0,
            "vram_gb_per_gpu": 2.4,
        }
        ok_exl_json = json.dumps([ok_exl_row])
        exl_bad = cb.build_exllamav3_baseline_records(
            exl_case,
            transport_stack="exllamav3_nccl_tcp",
            total_gpus=2,
            reps=2,
            c_rc=0,
            w_rcs=[137],
            c_out="",
            c_err="",
            raw_json=ok_exl_json,
        )
        self.assertEqual(len(exl_bad), 1)
        self.assertEqual(exl_bad[0]["status"], "error")
        self.assertIs(exl_bad[0]["verified"], False)

        # ExLlamaV3 missing/unparseable JSON emits explicit error record (never 0 records)
        exl_missing = cb.build_exllamav3_baseline_records(
            exl_case,
            transport_stack="exllamav3_nccl_tcp",
            total_gpus=2,
            reps=2,
            c_rc=0,
            w_rcs=[0],
            c_out="",
            c_err="",
            raw_json="{not valid json",
        )
        self.assertEqual(len(exl_missing), 1)
        self.assertEqual(exl_missing[0]["status"], "error")
        self.assertIs(exl_missing[0]["verified"], False)
        self.assertEqual(exl_missing[0]["provenance_note"], "missing_baseline_json")

        # Bare {"status": "ok"} baseline JSON rows with rc=0 MUST be rejected as error
        pt_bare_ok = cb.build_pytorch_stencil_baseline_record(
            st_case,
            variant="pytorch_eager",
            transport_stack="pytorch_nccl_tcp",
            total_gpus=2,
            reps=2,
            c_rc=0,
            w_rcs=[0],
            c_out="",
            c_err="",
            raw_json=json.dumps([{"status": "ok"}]),
        )
        self.assertEqual(pt_bare_ok["status"], "error")
        self.assertIs(pt_bare_ok["verified"], False)
        self.assertEqual(pt_bare_ok["provenance_note"], "incomplete_baseline_row")
        self.assertFalse(cb.is_run_all_ok([pt_bare_ok]))

        # PyTorch stencil row with complete metrics & matching identity but missing oracle verification is rejected
        pt_unverified = cb.build_pytorch_stencil_baseline_record(
            st_case,
            variant="pytorch_eager",
            transport_stack="pytorch_nccl_tcp",
            total_gpus=2,
            reps=2,
            c_rc=0,
            w_rcs=[0],
            c_out="",
            c_err="",
            raw_json=json.dumps([
                {
                    "status": "ok",
                    "rows": 256,
                    "partitions": 2,
                    "compiled": False,
                    "steps": 12,
                    "reps": 2,
                    "gpu_ms_median": 1.2,
                    "wall_ms_median": 1.5,
                    "gcells_per_s": 14.0,
                    "eff_gb_per_s": 224.0,
                    "peak_gb_per_gpu": 2.1,
                }
            ]),
        )
        self.assertEqual(pt_unverified["status"], "error")
        self.assertIs(pt_unverified["verified"], False)
        self.assertEqual(pt_unverified["provenance_note"], "baseline_verification_failed")
        self.assertFalse(cb.is_run_all_ok([pt_unverified]))

        # PyTorch stencil row with missing or mismatched producer-reported workload/launch fields is rejected
        for bad_patch in (
            {"rows": 512},
            {"partitions": 4},
            {"compiled": True},
            {"steps": 4},
            {"reps": 5},
            {"rows": None},
            {"partitions": None},
            {"compiled": None},
            {"steps": None},
            {"reps": None},
        ):
            bad_row = {k: v for k, v in {**ok_pt_row, **bad_patch}.items() if v is not None}
            pt_mismatch = cb.build_pytorch_stencil_baseline_record(
                st_case,
                variant="pytorch_eager",
                transport_stack="pytorch_nccl_tcp",
                total_gpus=2,
                reps=2,
                steps=12,
                c_rc=0,
                w_rcs=[0],
                c_out="",
                c_err="",
                raw_json=json.dumps([bad_row]),
            )
            self.assertEqual(pt_mismatch["status"], "error", f"patch={bad_patch}")
            self.assertIs(pt_mismatch["verified"], False, f"patch={bad_patch}")
            self.assertEqual(pt_mismatch["provenance_note"], "baseline_workload_mismatch", f"patch={bad_patch}")
            self.assertFalse(cb.is_run_all_ok([pt_mismatch]))

        # Complete verified PyTorch stencil row passes cleanly (both eager and compile)
        pt_ok = cb.build_pytorch_stencil_baseline_record(
            st_case,
            variant="pytorch_eager",
            transport_stack="pytorch_nccl_tcp",
            total_gpus=2,
            reps=2,
            c_rc=0,
            w_rcs=[0],
            c_out="",
            c_err="",
            raw_json=ok_pt_json,
        )
        self.assertEqual(pt_ok["status"], "ok")
        self.assertIs(pt_ok["verified"], True)
        self.assertTrue(cb.is_run_all_ok([pt_ok]))

        pt_comp_ok = cb.build_pytorch_stencil_baseline_record(
            st_case,
            variant="pytorch_compile",
            transport_stack="pytorch_nccl_tcp",
            total_gpus=2,
            reps=2,
            c_rc=0,
            w_rcs=[0],
            c_out="",
            c_err="",
            raw_json=json.dumps([{**ok_pt_row, "compiled": True}]),
        )
        self.assertEqual(pt_comp_ok["status"], "ok")
        self.assertIs(pt_comp_ok["verified"], True)

        # Bare {"status": "ok"} ExLlamaV3 baseline JSON row with rc=0 MUST be rejected as error
        exl_bare_ok = cb.build_exllamav3_baseline_records(
            exl_case,
            transport_stack="exllamav3_nccl_tcp",
            total_gpus=2,
            reps=2,
            c_rc=0,
            w_rcs=[0],
            c_out="",
            c_err="",
            raw_json=json.dumps([{"status": "ok"}]),
        )
        self.assertEqual(len(exl_bare_ok), 1)
        self.assertEqual(exl_bare_ok[0]["status"], "error")
        self.assertIs(exl_bare_ok[0]["verified"], False)
        self.assertEqual(exl_bare_ok[0]["provenance_note"], "incomplete_baseline_row")
        self.assertFalse(cb.is_run_all_ok(exl_bare_ok))

        # ExLlamaV3 row with missing or mismatched producer-reported workload/launch fields is rejected
        for bad_patch in (
            {"rows": 131072},
            {"layers": 4},
            {"partitions": 4},
            {"shape": 3},
            {"shape": -1},
            {"shape": True},
            {"codebook": "3INST"},
            {"codebook": ""},
            {"iters": 16},
            {"reps": 5},
            {"rows": None},
            {"layers": None},
            {"partitions": None},
            {"shape": None},
            {"codebook": None},
            {"iters": None},
            {"reps": None},
        ):
            bad_row = {k: v for k, v in {**ok_exl_row, **bad_patch}.items() if v is not None}
            exl_mismatch = cb.build_exllamav3_baseline_records(
                exl_case,
                transport_stack="exllamav3_nccl_tcp",
                total_gpus=2,
                reps=2,
                iters=8,
                expected_shapes=(0,),
                expected_codebook="MUL1",
                c_rc=0,
                w_rcs=[0],
                c_out="",
                c_err="",
                raw_json=json.dumps([bad_row]),
            )
            self.assertEqual(len(exl_mismatch), 1, f"patch={bad_patch}")
            self.assertEqual(exl_mismatch[0]["status"], "error", f"patch={bad_patch}")
            self.assertIs(exl_mismatch[0]["verified"], False, f"patch={bad_patch}")
            self.assertEqual(exl_mismatch[0]["provenance_note"], "baseline_workload_mismatch", f"patch={bad_patch}")
            self.assertFalse(cb.is_run_all_ok(exl_mismatch))

        # Complete matched ExLlamaV3 baseline row passes cleanly
        exl_ok = cb.build_exllamav3_baseline_records(
            exl_case,
            transport_stack="exllamav3_nccl_tcp",
            total_gpus=2,
            reps=2,
            c_rc=0,
            w_rcs=[0],
            c_out="",
            c_err="",
            raw_json=ok_exl_json,
        )
        self.assertEqual(len(exl_ok), 1)
        self.assertEqual(exl_ok[0]["status"], "ok")
        self.assertIsNone(exl_ok[0]["verified"])
        self.assertEqual(exl_ok[0]["shape_id"], 0)
        self.assertTrue(cb.is_run_all_ok(exl_ok))

        # Empty Study 4 bench_records must NEVER report all_ok=True
        self.assertFalse(cb.is_run_all_ok([]))
        self.assertTrue(cb.is_run_all_ok([{"status": "ok", "verified": True}]))
        self.assertFalse(cb.is_run_all_ok([{"status": "ok", "verified": False}]))
        self.assertFalse(cb.is_run_all_ok([{"status": "error", "verified": False}]))

    def test_exllamav3_row_padding_changes_label_and_sets_provenance_note(self) -> None:
        # 1,048,320 is not divisible by 256 * 8 = 2048 -> pads to 1,048,576
        rows_pad, label_pad, note_pad = cb.compute_exllamav3_padded_rows(1_048_320, "17.18GB_34.36B", total_gpus=8)
        self.assertEqual(rows_pad, 1_048_576)
        self.assertEqual(label_pad, "17.18GB_34.36B_padded_1048576")
        self.assertEqual(note_pad, "unmatched_row_padding:padded_from_1048320_to_1048576")

        # Exact tile-aligned row count keeps matched label and empty padding note
        rows_eq, label_eq, note_eq = cb.compute_exllamav3_padded_rows(262_144, "4.30GB_8.59B", total_gpus=8)
        self.assertEqual(rows_eq, 262_144)
        self.assertEqual(label_eq, "4.30GB_8.59B")
        self.assertEqual(note_eq, "")

        # Verify emitted ExLlamaV3 record uses padded label & provenance note
        case_pad = {
            "workload": "exl3-trellis-slab",
            "scaling_mode": "strong",
            "label": "17.18GB_34.36B",
            "rows": 1_048_320,
            "layers": 2,
            "n_lo": 2,
            "n_hi": 10,
        }
        recs = cb.build_exllamav3_baseline_records(
            case_pad,
            transport_stack="exllamav3_nccl_tcp",
            total_gpus=8,
            reps=2,
            iters=8,
            c_rc=0,
            w_rcs=[0] * 7,
            c_out="",
            c_err="",
            raw_json=json.dumps([
                {
                    "status": "ok",
                    "shape": 0,
                    "codebook": "MUL1",
                    "rows": 1_048_576,
                    "layers": 2,
                    "partitions": 8,
                    "iters": 8,
                    "reps": 2,
                    "gpu_ms_median": 19.0,
                    "wall_ms_median": 20.5,
                    "real_gb_per_s": 900.0,
                    "vram_gb_total": 18.2,
                }
            ]),
        )
        self.assertEqual(recs[0]["status"], "ok")
        self.assertEqual(recs[0]["label"], "17.18GB_34.36B_padded_1048576")
        self.assertEqual(recs[0]["provenance_note"], "unmatched_row_padding:padded_from_1048320_to_1048576")

    def test_scrub_receipt_removes_remote_hostnames_and_absolute_paths(self) -> None:
        pod_envs = [
            {"node": "pod-0", "_hostnames": ["worker-node-a1b2.cluster.internal"], "os_info": "Linux-x86_64"},
            {"node": "pod-1", "_hostnames": ["worker-node-c3d4.cluster.internal"], "os_info": "Linux-x86_64"},
        ]
        extracted = cb.extract_and_strip_env_hostnames(pod_envs)
        self.assertEqual(extracted, ["worker-node-a1b2.cluster.internal", "worker-node-c3d4.cluster.internal"])
        self.assertNotIn("_hostnames", pod_envs[0])
        self.assertNotIn("_hostnames", pod_envs[1])

        fake_mac_path = chr(47) + "Us" + "ers/alice/secret/run.json"
        receipt = {
            "environments": pod_envs,
            "benchmarks": [
                {
                    "provenance_note": (
                        "error on worker-node-a1b2.cluster.internal at "
                        "/tmp/work/proof/simulations/nvlink-stencil/src/main.fab "
                        "and /root/.cache/triton and /home/ubuntu/work and /workspace/app "
                        f"and /var/log/nccl.log and {fake_mac_path}"
                    )
                }
            ],
        }
        cleaned = cb.scrub_receipt(receipt, hostnames=extracted)
        blob = json.dumps(cleaned)
        for forbidden in (
            "worker-node-a1b2.cluster.internal",
            "worker-node-c3d4.cluster.internal",
            "/tmp/work/proof",
            "/root/.cache",
            "/home/ubuntu",
            "/workspace/app",
            "/var/log/nccl.log",
            "alice/secret",
        ):
            self.assertNotIn(forbidden, blob)

    def test_local_loopback_rejects_multipod_gpus_gt_1_and_checks_partition_count(self) -> None:
        ap = cb.build_arg_parser()
        # Reject --local-loopback with --pods > 1 and --gpus-per-pod > 1
        with self.assertRaises(ValueError):
            cb.validate_bench_args(ap.parse_args(["--local-loopback", "--pods", "2", "--gpus-per-pod", "2"]))
        # Reject --local-loopback with --pod-gpu-counts having any count > 1
        with self.assertRaises(ValueError):
            cb.validate_bench_args(ap.parse_args(["--local-loopback", "--pod-gpu-counts", "2,1"]))
        # Allow --local-loopback with --pods 2 --gpus-per-pod 1 and --pods 1 --gpus-per-pod 2
        cb.validate_bench_args(ap.parse_args(["--local-loopback", "--pods", "2", "--gpus-per-pod", "1"]))
        cb.validate_bench_args(ap.parse_args(["--local-loopback", "--pods", "1", "--gpus-per-pod", "2"]))

        # Defense-in-depth in _exec_local_faber_once
        with self.assertRaises(ValueError):
            cb._exec_local_faber_once("/bin/true", "cpu", pods=2, gpus_per_pod=2, workload_args=[])

        # Partition count mismatch in stats JSON fails the run instead of marking ok
        case = {
            "workload": "nvlink-stencil",
            "scaling_mode": "smoke",
            "label": "rows=256",
            "rows": 256,
            "n_lo": 4,
            "n_hi": 16,
            "reps": 1,
        }
        wrong_p_stats = _make_stats(
            partitions=2,
            execution_ns=20_000_000,
            gpu_busy_ns=16_000_000,
            entries=[{"entry": "kir_step", "gpu_us": 16000}],
            part_gpu_ns=[8_000_000, 8_000_000],
            wall_ms=100,
        )

        def exec_wrong_partitions(_tag: str, _args: list[str]) -> dict:
            return {
                "coord_rc": 0,
                "worker_rcs": [0],
                "status": "ok",
                "eof_noise": 0,
                "elapsed_s": 0.4,
                "stdout": "nvlink-stencil,seam-checks,21,mismatches,0,max-err,0.0\n",
                "coord_stderr": "",
                "stats": wrong_p_stats,
            }

        recs, _ = cb.run_benchmark_cases(
            [case],
            exec_wrong_partitions,
            proof_root="/tmp/work/proof",
            library_home="/tmp/work",
            partitions_fallback=4,
            backend="cpu",
            transport_stack="faber_mtls_tcp",
            expected_partitions=4,
        )
        self.assertEqual(recs[0]["status"], "error")
        self.assertIs(recs[0]["verified"], False)
        self.assertIn("partition_count_mismatch", recs[0]["provenance_note"])



class TestFaberReleaseDefault(unittest.TestCase):
    def test_default_faber_url_pins_v1_35_0(self) -> None:
        args = cb.build_arg_parser().parse_args([])
        self.assertIn("faber-v1.35.0-", args.faber_url)
        self.assertNotIn("faber-v1.34.0-", args.faber_url)


if __name__ == "__main__":
    unittest.main()
