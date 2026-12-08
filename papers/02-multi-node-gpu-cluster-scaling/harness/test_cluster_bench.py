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


if __name__ == "__main__":
    unittest.main()
