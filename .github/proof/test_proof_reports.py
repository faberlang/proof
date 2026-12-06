#!/usr/bin/env python3
"""Unit tests for .github/proof/{bench_report,sim_report}.py."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench_report
import sim_report


class ProofReportsTest(unittest.TestCase):
    def test_bench_report_computes_deltas_and_regressions(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            prev = d / "perf-aaaaaaaaaa-20261203T070000Z.json"
            prev.write_text(json.dumps({
                "results": {
                    "float-nbody/main.fab": {"clif-jit": {"status": "pass", "median_ms": 100.0, "samples_ms": [99.0, 100.0, 101.0]}},
                    "list-sort/main.fab": {"clif-jit": {"status": "pass", "median_ms": 50.0, "samples_ms": [49.5, 50.0, 50.5]}},
                    "tensor-matmul/main.fab": {"clif-jit": {"status": "pass", "median_ms": 80.0, "samples_ms": [79.0, 80.0, 81.0]}},
                }
            }), encoding="utf-8")
            cur = d / "perf-bbbbbbbbbb-20261204T070000Z.json"
            cur.write_text(json.dumps({
                "results": {
                    "float-nbody/main.fab": {"clif-jit": {"status": "pass", "median_ms": 120.0, "samples_ms": [119.0, 120.0, 121.0]}},
                    "list-sort/main.fab": {"clif-jit": {"status": "pass", "median_ms": 40.0, "samples_ms": [39.5, 40.0, 40.5]}},
                    "tensor-matmul/main.fab": {"clif-jit": {"status": "fail", "reason": "compile error"}},
                }
            }), encoding="utf-8")
            md, meta = bench_report.build_report(
                cur, d, radix_sha="b" * 40, proof_sha="c" * 40,
                faber_version="faber 1.31.0", wall_s=42, run_url="https://example/run/1", cmd_rc=0,
            )
            self.assertTrue(meta["has_regression"])
            self.assertEqual(meta["slower"], 1)
            self.assertEqual(meta["faster"], 1)
            self.assertEqual(meta["stopped_passing"], 1)
            self.assertIn("+20.0%", md)
            self.assertIn("-20.0%", md)
            self.assertIn("Stopped passing", md)
            self.assertIn("<!-- proof-bench-report sha:bbbbbbbbbb", md)

    def test_sim_report_saves_receipt_and_computes_delta(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            results = d / "sim-results"
            results.mkdir()
            (results / "sim-clif-jit-cpu-aaaaaaaaaa-20261203T080000Z.json").write_text(json.dumps({
                "target": "clif-jit",
                "device": "cpu",
                "cases": {
                    "drone-mission/smoke": {"status": "pass", "total_ms": 50.0, "reason": ""},
                }
            }), encoding="utf-8")
            # A different target/device or corrupt receipt must be ignored for baseline delta.
            (results / "sim-rust-cpu-cccccccccc-20261203T090000Z.json").write_text(json.dumps({
                "target": "rust",
                "device": "cpu",
                "cases": {
                    "drone-mission/smoke": {"status": "pass", "total_ms": 5.0, "reason": ""},
                }
            }), encoding="utf-8")
            (results / "sim-clif-jit-cpu-dddddddddd-20261203T100000Z.json").write_text("{broken json", encoding="utf-8")
            jsonl = d / "out.jsonl"
            jsonl.write_text(
                json.dumps({"type": "case", "case": "drone-mission/smoke", "status": "pass", "timing_ms": {"total": 45.0}}) + "\n"
                + json.dumps({"type": "case", "case": "a2-flood/smoke", "status": "fail", "timing_ms": {"total": 120.0}, "reason": "E0679"}) + "\n",
                encoding="utf-8",
            )
            md, meta = sim_report.build_report(
                jsonl, results, stamp="20261204T080000Z", radix_sha="b" * 40, proof_sha="c" * 40,
                faber_version="faber 1.31.0", target="clif-jit", device="cpu", wall_s=12, run_url="https://example/run/2", cmd_rc=1,
            )
            self.assertTrue(meta["has_failure"])
            self.assertEqual(meta["passed"], 1)
            self.assertEqual(meta["failed"], 1)
            self.assertIn("-10.0%", md)
            self.assertIn("E0679", md)
            self.assertTrue((results / "sim-clif-jit-cpu-bbbbbbbbbb-20261204T080000Z.json").is_file())

    def test_bench_report_skips_corrupt_prev_and_handles_host_busy(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "perf-aaaaaaaaaa-20261202T070000Z.json").write_text(json.dumps({
                "results": {"float-nbody/main.fab": {"clif-jit": {"status": "pass", "median_ms": 100.0, "samples_ms": [100.0]}}}
            }), encoding="utf-8")
            (d / "perf-cccccccccc-20261203T070000Z.json").write_text("{truncated", encoding="utf-8")
            cur = d / "perf-bbbbbbbbbb-20261204T070000Z.json"
            cur.write_text(json.dumps({
                "results": {"float-nbody/main.fab": {"clif-jit": {"status": "pass", "median_ms": 100.0, "samples_ms": [100.0]}}}
            }), encoding="utf-8")
            md, meta = bench_report.build_report(
                cur, d, radix_sha="b" * 40, proof_sha="c" * 40,
                faber_version="faber 1.31.0", wall_s=10, run_url="", cmd_rc=0,
            )
            self.assertFalse(meta["has_regression"])
            self.assertIn("perf-aaaaaaaaaa-20261202T070000Z.json", md)

            # Host busy (--max-load) must not trigger a P1 regression and deletes empty receipt.
            busy_receipt = d / "perf-dddddddddd-20261205T070000Z.json"
            busy_receipt.write_text("{truncated", encoding="utf-8")
            stderr = d / "bench.err"
            stderr.write_text("refusing to run: 1m load 5.4 exceeds --max-load 4\n", encoding="utf-8")
            md2, meta2 = bench_report.build_report(
                busy_receipt, d, radix_sha="d" * 40, proof_sha="c" * 40,
                faber_version="faber 1.31.0", wall_s=1, run_url="", cmd_rc=1, stderr_file=stderr,
            )
            self.assertFalse(meta2["has_regression"])
            self.assertTrue(meta2["host_busy"])
            self.assertIn("HOST BUSY", md2)
            self.assertFalse(busy_receipt.exists())

            # Hard timeout (rc=124) reports TIMEOUT (>14m) and flags regression.
            to_receipt = d / "perf-eeeeeeeeee-20261206T070000Z.json"
            to_err = d / "to.err"
            to_err.write_text("proof-bench: exceeded 14m hard timeout (killed process group)\n", encoding="utf-8")
            md3, meta3 = bench_report.build_report(
                to_receipt, d, radix_sha="e" * 40, proof_sha="c" * 40,
                faber_version="faber 1.31.0", wall_s=840, run_url="", cmd_rc=124, stderr_file=to_err,
            )
            self.assertTrue(meta3["has_regression"])
            self.assertTrue(meta3["timed_out"])
            self.assertIn("TIMEOUT (>14m)", md3)

    def test_bench_report_isolates_per_group_receipts(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "perf-numerics-aaaaaaaaaa-20261203T070000Z.json").write_text(json.dumps({
                "results": {"float-nbody/main.fab": {"clif-jit": {"status": "pass", "median_ms": 100.0, "samples_ms": [99.0, 100.0, 101.0]}}}
            }), encoding="utf-8")
            (d / "perf-workloads-bbbbbbbbbb-20261203T080000Z.json").write_text(json.dumps({
                "results": {"float-nbody/main.fab": {"clif-jit": {"status": "pass", "median_ms": 10.0, "samples_ms": [10.0]}}}
            }), encoding="utf-8")
            cur = d / "perf-numerics-cccccccccc-20261204T070000Z.json"
            cur.write_text(json.dumps({
                "results": {"float-nbody/main.fab": {"clif-jit": {"status": "pass", "median_ms": 115.0, "samples_ms": [114.0, 115.0, 116.0]}}}
            }), encoding="utf-8")
            md, meta = bench_report.build_report(
                cur, d, radix_sha="c" * 40, proof_sha="d" * 40,
                faber_version="faber 1.31.0", wall_s=15, run_url="", cmd_rc=0,
                group="numerics", timeout_min=10,
            )
            self.assertTrue(meta["has_regression"])
            self.assertIn("+15.0%", md)
            self.assertIn("`numerics`", md)
            self.assertIn("perf-numerics-aaaaaaaaaa-20261203T070000Z.json", md)

    def test_bench_report_skips_alternate_target_receipt_for_baseline(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "perf-numerics-clif-jit-aaaaaaaaaa-20261203T070000Z.json").write_text(json.dumps({
                "results": {"float-nbody/main.fab": {"clif-jit": {"status": "pass", "median_ms": 100.0, "samples_ms": [99.0, 100.0, 101.0]}}}
            }), encoding="utf-8")
            # Intervening manual rust run must not shadow the clif-jit baseline.
            (d / "perf-numerics-rust-bbbbbbbbbb-20261203T120000Z.json").write_text(json.dumps({
                "results": {"float-nbody/main.fab": {"rust": {"status": "pass", "median_ms": 20.0, "samples_ms": [20.0]}}}
            }), encoding="utf-8")
            cur = d / "perf-numerics-clif-jit-cccccccccc-20261204T070000Z.json"
            cur.write_text(json.dumps({
                "results": {"float-nbody/main.fab": {"clif-jit": {"status": "pass", "median_ms": 120.0, "samples_ms": [119.0, 120.0, 121.0]}}}
            }), encoding="utf-8")
            md, meta = bench_report.build_report(
                cur, d, radix_sha="c" * 40, proof_sha="d" * 40,
                faber_version="faber 1.31.0", wall_s=15, run_url="", cmd_rc=0,
                group="numerics", timeout_min=10,
            )
            self.assertTrue(meta["has_regression"])
            self.assertEqual(meta["slower"], 1)
            self.assertIn("+20.0%", md)
            self.assertIn("perf-numerics-clif-jit-aaaaaaaaaa-20261203T070000Z.json", md)

    def test_bench_report_mixed_target_baseline_ignores_partial_target_receipt(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "perf-numerics-clif-jit-rust-aaaaaaaaaa-20261203T070000Z.json").write_text(json.dumps({
                "results": {
                    "float-nbody/main.fab": {
                        "clif-jit": {"status": "pass", "median_ms": 100.0, "samples_ms": [99.0, 100.0, 101.0]},
                        "rust": {"status": "pass", "median_ms": 20.0, "samples_ms": [19.8, 20.0, 20.2]},
                    }
                }
            }), encoding="utf-8")
            # Intervening rust-only receipt must not mask a clif-jit slowdown in a subsequent clif-jit,rust run.
            (d / "perf-numerics-rust-bbbbbbbbbb-20261203T120000Z.json").write_text(json.dumps({
                "results": {
                    "float-nbody/main.fab": {
                        "rust": {"status": "pass", "median_ms": 20.0, "samples_ms": [19.8, 20.0, 20.2]},
                    }
                }
            }), encoding="utf-8")
            cur = d / "perf-numerics-clif-jit-rust-cccccccccc-20261204T070000Z.json"
            cur.write_text(json.dumps({
                "results": {
                    "float-nbody/main.fab": {
                        "clif-jit": {"status": "pass", "median_ms": 125.0, "samples_ms": [124.0, 125.0, 126.0]},
                        "rust": {"status": "pass", "median_ms": 20.0, "samples_ms": [19.8, 20.0, 20.2]},
                    }
                }
            }), encoding="utf-8")
            md, meta = bench_report.build_report(
                cur, d, radix_sha="c" * 40, proof_sha="d" * 40,
                faber_version="faber 1.31.0", wall_s=15, run_url="", cmd_rc=0,
                group="numerics", timeout_min=10,
            )
            self.assertTrue(meta["has_regression"])
            self.assertEqual(meta["slower"], 1)
            self.assertIn("+25.0%", md)
            self.assertIn("perf-numerics-clif-jit-rust-aaaaaaaaaa-20261203T070000Z.json", md)

    def test_bench_report_recovers_timing_after_a_failed_baseline_row(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # Oldest receipt: a passing clif-jit timing that must stay comparable.
            (d / "perf-runtime-clif-jit-aaaaaaaaaa-20261202T070000Z.json").write_text(json.dumps({
                "results": {
                    "float-nbody/main.fab": {
                        "clif-jit": {"status": "pass", "median_ms": 100.0, "samples_ms": [99.0, 100.0, 101.0]},
                    }
                }
            }), encoding="utf-8")
            # Newest earlier receipt: failed clif-jit row plus passing rust rows still
            # qualifies as the baseline, but has no clif-jit timing to compare against.
            (d / "perf-runtime-clif-jit-rust-bbbbbbbbbb-20261203T070000Z.json").write_text(json.dumps({
                "results": {
                    "float-nbody/main.fab": {
                        "clif-jit": {"status": "fail", "reason": "compile error"},
                        "rust": {"status": "pass", "median_ms": 20.0, "samples_ms": [20.0]},
                    }
                }
            }), encoding="utf-8")
            cur = d / "perf-runtime-clif-jit-rust-cccccccccc-20261204T070000Z.json"
            cur.write_text(json.dumps({
                "results": {
                    "float-nbody/main.fab": {
                        "clif-jit": {"status": "pass", "median_ms": 125.0, "samples_ms": [124.0, 125.0, 126.0]},
                        "rust": {"status": "pass", "median_ms": 20.0, "samples_ms": [20.0]},
                    }
                }
            }), encoding="utf-8")
            md, meta = bench_report.build_report(
                cur, d, radix_sha="c" * 40, proof_sha="d" * 40,
                faber_version="faber 1.31.0", wall_s=15, run_url="", cmd_rc=0,
                group="runtime", timeout_min=10,
            )
            self.assertEqual(meta["slower"], 1)
            self.assertTrue(meta["has_regression"])
            self.assertIn("+25.0%", md)
            self.assertIn("perf-runtime-clif-jit-rust-bbbbbbbbbb-20261203T070000Z.json", md)

    def test_bench_report_failed_row_does_not_repeat_stopped_passing(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "perf-runtime-clif-jit-aaaaaaaaaa-20261202T070000Z.json").write_text(json.dumps({
                "results": {
                    "float-nbody/main.fab": {
                        "clif-jit": {"status": "pass", "median_ms": 100.0, "samples_ms": [100.0]},
                    }
                }
            }), encoding="utf-8")
            (d / "perf-runtime-clif-jit-rust-bbbbbbbbbb-20261203T070000Z.json").write_text(json.dumps({
                "results": {
                    "float-nbody/main.fab": {
                        "clif-jit": {"status": "fail", "reason": "compile error"},
                        "rust": {"status": "pass", "median_ms": 20.0, "samples_ms": [20.0]},
                    }
                }
            }), encoding="utf-8")
            cur = d / "perf-runtime-clif-jit-rust-cccccccccc-20261204T070000Z.json"
            cur.write_text(json.dumps({
                "results": {
                    "float-nbody/main.fab": {
                        "clif-jit": {"status": "fail", "reason": "compile error"},
                        "rust": {"status": "pass", "median_ms": 20.0, "samples_ms": [20.0]},
                    }
                }
            }), encoding="utf-8")
            md, meta = bench_report.build_report(
                cur, d, radix_sha="c" * 40, proof_sha="d" * 40,
                faber_version="faber 1.31.0", wall_s=15, run_url="", cmd_rc=0,
                group="runtime", timeout_min=10,
            )
            self.assertEqual(meta["stopped_passing"], 0)
            self.assertTrue(meta["has_regression"])
            self.assertNotIn("Stopped passing", md)

    def test_sim_report_isolates_per_scenario_receipts(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            results = d / "sim-results"
            results.mkdir()
            (results / "sim-fusion-containment-clif-jit-cpu-aaaaaaaaaa-20261203T080000Z.json").write_text(json.dumps({
                "scenario": "fusion-containment",
                "target": "clif-jit",
                "device": "cpu",
                "cases": {"fusion-containment/smoke": {"status": "pass", "total_ms": 1000.0, "reason": ""}},
            }), encoding="utf-8")
            (results / "sim-drone-mission-clif-jit-cpu-bbbbbbbbbb-20261203T090000Z.json").write_text(json.dumps({
                "scenario": "drone-mission",
                "target": "clif-jit",
                "device": "cpu",
                "cases": {"fusion-containment/smoke": {"status": "pass", "total_ms": 10.0, "reason": ""}},
            }), encoding="utf-8")
            jsonl = d / "out.jsonl"
            jsonl.write_text(
                json.dumps({"type": "case", "case": "fusion-containment/smoke", "status": "pass", "timing_ms": {"total": 1100.0}}) + "\n",
                encoding="utf-8",
            )
            md, meta = sim_report.build_report(
                jsonl, results, stamp="20261204T080000Z", radix_sha="c" * 40, proof_sha="d" * 40,
                faber_version="faber 1.31.0", target="clif-jit", device="cpu", wall_s=2, run_url="", cmd_rc=0,
                scenario="fusion-containment",
            )
            self.assertFalse(meta["has_failure"])
            self.assertIn("+10.0%", md)
            self.assertIn("`fusion-containment`", md)
            self.assertTrue((results / "sim-fusion-containment-clif-jit-cpu-cccccccccc-20261204T080000Z.json").is_file())

    def test_sanitize_reason_strips_checkout_prefix(self):
        cleaned = sim_report._sanitize_reason(
            "clif-jit refuses: error[E0002] /home/runner/work/proof/proof/simulations/a2-flood/src/main.fab"
        )
        self.assertIn("simulations/a2-flood/src/main.fab", cleaned)
        self.assertNotIn("/home/runner/", cleaned)


if __name__ == "__main__":
    unittest.main()
