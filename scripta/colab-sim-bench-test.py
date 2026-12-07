#!/usr/bin/env python3
"""Unit tests for scripta/colab-sim-bench (offline, stdlib only)."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

SCRIPT_PATH = Path(__file__).resolve().parent / "colab-sim-bench"


def load_module():
    loader = importlib.machinery.SourceFileLoader("colab_sim_bench", str(SCRIPT_PATH))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[loader.name] = mod
    loader.exec_module(mod)
    return mod


MOD = load_module()


def sample_receipt(sha: str, nozzle_slope: float, schelling_slope: float, *, smoke_golden: str = "EXACT") -> dict:
    return {
        "schema_version": 1,
        "timestamp_utc": "20261128T030000Z",
        "git_head": "f0583c7246",
        "faber_sha": sha,
        "faber_built_at": "2026-11-28T03:00:00Z",
        "faber_version": "faber 1.24.0",
        "gpu_requested": "L4",
        "gpu_info": "NVIDIA L4, 580.82.07, 8.9, 23034 MiB",
        "suite": "all",
        "smoke": {
            "rocket-nozzle-flow": {
                "rc": 0,
                "median_s": 4.0,
                "golden": smoke_golden,
                "stats": {"gpu_busy_ms": 1.6, "launches": 191, "blocking_waits": 16},
            }
        },
        "sweet_spot": {
            "rocket-nozzle-flow": {
                "target": "simulations/rocket-nozzle-flow",
                "unit": "step",
                "lo_label": "p89-10",
                "hi_label": "p89-50",
                "default": {
                    "lo": {"rc": 0, "units": 10.0, "median_s": 4.0, "stats": {"gpu_busy_ms": 3.0, "launches": 413, "blocking_waits": 17}},
                    "hi": {"rc": 0, "units": 50.0, "median_s": 4.1, "stats": {"gpu_busy_ms": 3.0 + 40.0 * nozzle_slope, "launches": 1897, "blocking_waits": 17}},
                    "slope": {"delta_units": 40.0, "gpu_ms_per_unit": nozzle_slope, "wall_ms_per_unit": 2.5},
                },
            },
            "schelling-nd": {
                "target": "simulations/schelling-nd",
                "unit": "round",
                "lo_label": "3d-12-cap5",
                "hi_label": "3d-12-cap15",
                "default": {
                    "lo": {"rc": 0, "units": 5.0, "median_s": 4.2, "stats": {"gpu_busy_ms": 412.0, "launches": 62200, "blocking_waits": 21}},
                    "hi": {"rc": 0, "units": 15.0, "median_s": 6.7, "stats": {"gpu_busy_ms": 412.0 + 10.0 * schelling_slope, "launches": 111960, "blocking_waits": 37}},
                    "slope": {"delta_units": 10.0, "gpu_ms_per_unit": schelling_slope, "wall_ms_per_unit": 250.0},
                },
            },
        },
    }


class ColabSimBenchTests(unittest.TestCase):
    def test_t4_rejected(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "--gpu", "T4", "--dry-run"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("sm_75", proc.stderr)

    def test_dry_run_filters(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_PATH),
                "--gpu",
                "L4",
                "--suite",
                "sweet-spot",
                "--exclude",
                "a2-flood,global-flood",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("rocket-nozzle-flow", proc.stdout)
        self.assertNotIn("a2-flood", proc.stdout)
        self.assertNotIn("global-flood", proc.stdout)

    def test_compute_slope(self) -> None:
        lo = {"units": 10.0, "median_s": 2.0, "stats": {"gpu_busy_ms": 5.0}}
        hi = {"units": 50.0, "median_s": 2.4, "stats": {"gpu_busy_ms": 17.0}}
        slope = MOD.compute_slope(lo, hi, 40.0)
        self.assertAlmostEqual(slope["wall_ms_per_unit"], 10.0, places=4)
        self.assertAlmostEqual(slope["gpu_ms_per_unit"], 0.3, places=5)
        self.assertAlmostEqual(slope["fixed_overhead_s"], 1.9, places=4)

    def test_jsonl_append_and_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "history.jsonl"
            rec = sample_receipt("aaaa1111bbbb2222", 0.26, 31.6)
            sel = MOD.build_selection_fingerprint(
                ["rocket-nozzle-flow"],
                ["rocket-nozzle-flow", "schelling-nd"],
                safe_compare=False,
                warmup=1,
                samples=3,
                timeout=180,
            )
            rec["selection"] = sel
            rows = MOD.receipt_to_jsonl_rows(rec)
            # 2 per-sim rows + 1 run-level summary row.
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[-1]["kind"], "run")
            self.assertEqual(rows[-1]["status"], "ok")
            MOD.append_jsonl(ledger, rows)

            # Exact match suppresses re-run.
            self.assertTrue(
                MOD.already_seen_in_jsonl(
                    ledger,
                    faber_sha="aaaa1111bbbb2222",
                    gpu="L4",
                    suite="all",
                    radix_git_head="f0583c7246",
                    selection=sel,
                )
            )
            # Different compiler SHA does NOT suppress.
            self.assertFalse(
                MOD.already_seen_in_jsonl(
                    ledger,
                    faber_sha="cccc3333dddd4444",
                    gpu="L4",
                    suite="all",
                    radix_git_head="f0583c7246",
                    selection=sel,
                )
            )
            # Different workload selection (e.g. full run after partial run or safe_compare toggled) does NOT suppress.
            wider_sel = MOD.build_selection_fingerprint(
                ["rocket-nozzle-flow"],
                ["rocket-nozzle-flow", "schelling-nd", "drone-mission"],
                safe_compare=False,
                warmup=1,
                samples=3,
                timeout=180,
            )
            self.assertFalse(
                MOD.already_seen_in_jsonl(
                    ledger,
                    faber_sha="aaaa1111bbbb2222",
                    gpu="L4",
                    suite="all",
                    radix_git_head="f0583c7246",
                    selection=wider_sel,
                )
            )
            safe_sel = MOD.build_selection_fingerprint(
                ["rocket-nozzle-flow"],
                ["rocket-nozzle-flow", "schelling-nd"],
                safe_compare=True,
                warmup=1,
                samples=3,
                timeout=180,
            )
            self.assertFalse(
                MOD.already_seen_in_jsonl(
                    ledger,
                    faber_sha="aaaa1111bbbb2222",
                    gpu="L4",
                    suite="all",
                    radix_git_head="f0583c7246",
                    selection=safe_sel,
                )
            )
            # Same workloads but a different sampling plan (warmup, samples or timeout) does NOT suppress.
            for field, value in (("warmup", 2), ("samples", 5), ("timeout", 300)):
                plan_sel = MOD.build_selection_fingerprint(
                    ["rocket-nozzle-flow"],
                    ["rocket-nozzle-flow", "schelling-nd"],
                    safe_compare=False,
                    **{"warmup": 1, "samples": 3, "timeout": 180, field: value},
                )
                self.assertFalse(
                    MOD.already_seen_in_jsonl(
                        ledger,
                        faber_sha="aaaa1111bbbb2222",
                        gpu="L4",
                        suite="all",
                        radix_git_head="f0583c7246",
                        selection=plan_sel,
                    ),
                    f"changed {field} must not match the recorded fingerprint",
                )

    def test_jsonl_fallback_fingerprint_records_sampling_plan(self) -> None:
        # A receipt with no stored selection rebuilds one, including the sampling plan.
        rec = sample_receipt("aaaa1111bbbb2222", 0.26, 31.6)
        rec["warmup"] = 2
        rec["samples"] = 4
        rec["timeout"] = 240
        sel = MOD.receipt_to_jsonl_rows(rec)[-1]["selection"]
        self.assertEqual((sel["warmup"], sel["samples"], sel["timeout"]), (2, 4, 240))
        # A receipt that predates these fields falls back to the CLI defaults.
        bare = sample_receipt("aaaa1111bbbb2222", 0.26, 31.6)
        sel = MOD.receipt_to_jsonl_rows(bare)[-1]["selection"]
        self.assertEqual((sel["warmup"], sel["samples"], sel["timeout"]), (1, 3, 180))

    def test_failed_run_never_suppresses_skip_if_seen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "history.jsonl"
            # One sim succeeded, but smoke golden failed -> run row must be status=fail.
            rec = sample_receipt("deadbeef12345678", 0.26, 31.6, smoke_golden="FLOAT_MISMATCH")
            sel = MOD.build_selection_fingerprint(
                ["rocket-nozzle-flow"],
                ["rocket-nozzle-flow", "schelling-nd"],
                safe_compare=False,
                warmup=1,
                samples=3,
                timeout=180,
            )
            rec["selection"] = sel
            rows = MOD.receipt_to_jsonl_rows(rec)
            self.assertEqual(rows[-1]["kind"], "run")
            self.assertEqual(rows[-1]["status"], "fail")
            MOD.append_jsonl(ledger, rows)
            self.assertFalse(
                MOD.already_seen_in_jsonl(
                    ledger,
                    faber_sha="deadbeef12345678",
                    gpu="L4",
                    suite="all",
                    radix_git_head="f0583c7246",
                    selection=sel,
                )
            )

    def test_compare_and_regression_exit_code(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            prev_p = Path(tmp) / "prev.json"
            curr_p = Path(tmp) / "curr.json"
            md_p = Path(tmp) / "report.md"
            prev_p.write_text(json.dumps(sample_receipt("1111", 0.26, 31.6)), encoding="utf-8")
            curr_p.write_text(json.dumps(sample_receipt("2222", 0.35, 31.0)), encoding="utf-8")
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--compare-only",
                    str(prev_p),
                    str(curr_p),
                    "--fail-on-regression",
                    "15",
                    "--markdown-out",
                    str(md_p),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 3)
            md = md_p.read_text(encoding="utf-8")
            self.assertIn("Regressions detected", md)
            self.assertIn("rocket-nozzle-flow", md)

    def test_compare_marks_target_change_incomparable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            prev_rec = sample_receipt("1111", 0.26, 31.6)
            curr_rec = sample_receipt("2222", 0.26, 31.6)
            prev_rec["sweet_spot"]["fusion-containment"] = {
                "target": "simulations/fusion-containment/src/magna.fab",
                "unit": "kparticle",
                "lo_label": "64k",
                "hi_label": "1M",
                "default": {
                    "hi": {"stats": {"launches": 8}},
                    "slope": {"gpu_ms_per_unit": 0.05, "wall_ms_per_unit": 0.06},
                },
            }
            curr_rec["sweet_spot"]["fusion-containment"] = {
                "target": "simulations/fusion-containment",
                "unit": "kparticle",
                "lo_label": "64k",
                "hi_label": "1M",
                "default": {
                    "hi": {"stats": {"launches": 5}},
                    "slope": {"gpu_ms_per_unit": 0.50, "wall_ms_per_unit": 0.52},
                },
            }
            cmp_res = MOD.compare_receipts(prev_rec, curr_rec, regression_pct=15.0)
            self.assertEqual(cmp_res["regressions"], [])
            fc_rows = [d for d in cmp_res["diffs"] if d["sim"] == "fusion-containment"]
            self.assertEqual(len(fc_rows), 1)
            self.assertFalse(fc_rows[0]["comparable"])
            self.assertIsNone(fc_rows[0]["gpu_delta_pct"])
            self.assertIsNone(fc_rows[0]["gpu_speedup"])
            self.assertIn("target changed", fc_rows[0]["incomparable_reason"])

            prev_p = Path(tmp) / "prev.json"
            curr_p = Path(tmp) / "curr.json"
            md_p = Path(tmp) / "report.md"
            prev_p.write_text(json.dumps(prev_rec), encoding="utf-8")
            curr_p.write_text(json.dumps(curr_rec), encoding="utf-8")
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--compare-only",
                    str(prev_p),
                    str(curr_p),
                    "--fail-on-regression",
                    "15",
                    "--markdown-out",
                    str(md_p),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            md = md_p.read_text(encoding="utf-8")
            self.assertIn("incomparable", md)
            self.assertNotIn("Regressions detected", md)

    def test_health_catches_golden_mismatch(self) -> None:
        rec = sample_receipt("1111", 0.26, 31.6, smoke_golden="FLOAT_MISMATCH")
        issues = MOD.check_receipt_health(rec)
        self.assertEqual(len(issues), 1)
        self.assertIn("FLOAT_MISMATCH", issues[0])

    def test_resolve_release_requires_identity_and_detects_rotation(self) -> None:
        class FakeResp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        # Missing identity.json must fail hard.
        rel_missing_id = {
            "assets": [
                {
                    "name": "faber-v1.24.0-x86_64-unknown-linux-gnu.tar.gz",
                    "browser_download_url": "https://example.invalid/faber.tar.gz",
                }
            ]
        }
        with mock.patch.object(
            MOD.urllib.request,
            "urlopen",
            return_value=FakeResp(json.dumps(rel_missing_id).encode("utf-8")),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                MOD.resolve_faber_release("faber-edge")
            self.assertIn("identity.json", str(ctx.exception))

        # Edge JSON SHA mismatching identity.json must fail hard (rotation detected).
        rel_full = {
            "assets": [
                {
                    "name": "faber-v1.24.0-x86_64-unknown-linux-gnu.tar.gz",
                    "browser_download_url": "https://example.invalid/faber.tar.gz",
                },
                {
                    "name": "faber-v1.24.0-x86_64-unknown-linux-gnu.identity.json",
                    "browser_download_url": "https://example.invalid/faber.identity.json",
                },
                {
                    "name": "edge-x86_64-unknown-linux-gnu.json",
                    "browser_download_url": "https://example.invalid/edge.json",
                },
            ]
        }
        identity = {
            "archive": "faber-v1.24.0-x86_64-unknown-linux-gnu.tar.gz",
            "sourceCommit": "aaaa1111",
            "archiveSha256": "1111",
            "binarySha256": "2222",
        }
        edge_rotated = {"sha": "bbbb2222", "built_at": "2026-11-28T04:00:00Z"}

        def fake_urlopen(req, timeout=20):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            if "identity.json" in url:
                return FakeResp(json.dumps(identity).encode("utf-8"))
            if "edge.json" in url:
                return FakeResp(json.dumps(edge_rotated).encode("utf-8"))
            return FakeResp(json.dumps(rel_full).encode("utf-8"))

        with mock.patch.object(MOD.urllib.request, "urlopen", side_effect=fake_urlopen):
            with self.assertRaises(RuntimeError) as ctx:
                MOD.resolve_faber_release("faber-edge")
            self.assertIn("rotated", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
