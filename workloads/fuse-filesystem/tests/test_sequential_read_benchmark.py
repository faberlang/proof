"""Synthetic fio and local-evidence tests for the one-row runner."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from argparse import Namespace
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import sequential_read_benchmark as bench
from reference.checker import load_manifest


def fio_fixture(arm="faber", repetition=1, *, bw_bytes=64 * 1024 * 1024,
               io_bytes=1024, error=0, jobname=None):
    name = jobname or f"{bench.WORKLOAD}__{arm}__rep_{repetition:02d}"
    return {"jobs": [{
        "jobname": name,
        "error": error,
        "read": {"io_bytes": io_bytes, "bw_bytes": bw_bytes},
        "write": {"io_bytes": 0, "bw_bytes": 0},
    }]}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FioParserTests(unittest.TestCase):
    def test_rate_conversion_and_five_run_aggregation(self):
        rates = []
        for repetition, mib_s in enumerate((60, 70, 80, 90, 100), start=1):
            rate = bench.parse_fio_result(
                fio_fixture("passthrough_ll", repetition,
                            bw_bytes=mib_s * 1024 * 1024),
                arm="passthrough_ll", fixture_id=bench.FIXTURE_ID,
                jobname=f"{bench.WORKLOAD}__passthrough_ll__rep_{repetition:02d}",
                expected_bytes=1024,
            )
            rates.append(rate)
        summary = bench.summarize_rates(rates)
        self.assertEqual(rates, [60, 70, 80, 90, 100])
        self.assertEqual(summary["median_mib_s"], 80)
        self.assertEqual(summary["dispersion_mad_mib_s"], 10)
        self.assertEqual(summary["min_mib_s"], 60)
        self.assertEqual(summary["max_mib_s"], 100)

    def test_rejects_failed_or_malformed_fio_job(self):
        with self.assertRaisesRegex(bench.BenchmarkError, "failed"):
            bench.parse_fio_result(
                fio_fixture(error=5), arm="faber", fixture_id=bench.FIXTURE_ID,
                jobname=f"{bench.WORKLOAD}__faber__rep_01", expected_bytes=1024)
        with self.assertRaisesRegex(bench.BenchmarkError, "exact fixture"):
            bench.parse_fio_result(
                fio_fixture(io_bytes=512), arm="faber", fixture_id=bench.FIXTURE_ID,
                jobname=f"{bench.WORKLOAD}__faber__rep_01", expected_bytes=1024)

    def test_rejects_wrong_fixture_and_arm_job_identity(self):
        raw = fio_fixture()
        with self.assertRaisesRegex(bench.BenchmarkError, "wrong arm or fixture"):
            bench.parse_fio_result(raw, arm="faber", fixture_id="other-fixture",
                                   jobname=f"{bench.WORKLOAD}__faber__rep_01",
                                   expected_bytes=1024)
        with self.assertRaisesRegex(bench.BenchmarkError, "job identity"):
            bench.parse_fio_result(raw, arm="passthrough_ll",
                                   fixture_id=bench.FIXTURE_ID,
                                   jobname=f"{bench.WORKLOAD}__passthrough_ll__rep_01",
                                   expected_bytes=1024)

    def test_missing_repetitions_are_not_aggregated(self):
        with self.assertRaisesRegex(bench.BenchmarkError, "exactly five"):
            bench.summarize_rates([10, 11, 12, 13])


class ArmIdentityTests(unittest.TestCase):
    def make_config(self):
        self.temp = tempfile.TemporaryDirectory()
        base = Path(self.temp.name)
        content = b"synthetic fixture contents"
        entries = []
        for arm in bench.ARMS:
            root = base / arm
            root.mkdir()
            fixture = root / "fixture.bin"
            fixture.write_bytes(content)
            entries.append({
                "arm": arm, "root": str(root), "fixture_path": str(fixture),
                "fixture_id": bench.FIXTURE_ID,
                "fixture_size_bytes": len(content), "fixture_sha256": digest(fixture),
            })
        config = {
            "schema_version": 1, "workload": bench.WORKLOAD, "clients": 1,
            "cache_profile": "daemon_exercising", "fixture_id": bench.FIXTURE_ID,
            "arms": entries,
        }
        return config

    def tearDown(self):
        if hasattr(self, "temp"):
            self.temp.cleanup()

    def test_validates_all_four_distinct_fixture_and_arm_identities(self):
        config = self.make_config()
        with patch.object(bench, "FIXTURE_BYTES", len(b"synthetic fixture contents")):
            result = bench.validate_arm_config(config)
        self.assertEqual(set(result), set(bench.ARMS))

    def test_rejects_wrong_fixture_or_arm_identities(self):
        config = self.make_config()
        config["arms"][0]["fixture_id"] = "not-the-frozen-fixture"
        with self.assertRaisesRegex(bench.BenchmarkError, "fixture identity"):
            bench.validate_arm_config(config)

        self.temp.cleanup()
        config = self.make_config()
        config["arms"][0]["arm"] = "faber"
        with patch.object(bench, "FIXTURE_BYTES", len(b"synthetic fixture contents")):
            with self.assertRaisesRegex(bench.BenchmarkError, "wrong or duplicate arm"):
                bench.validate_arm_config(config)


class CandidateEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "faber-mount"
        self.root.mkdir()
        self.request_log = Path(self.temp.name) / "requests.json"
        request_raw = {"scope": "candidate_smoke", "arm": "faber",
                       "fixture_id": bench.FIXTURE_ID, "request_count": 100}
        self.request_log.write_text(json.dumps(request_raw) + "\n")
        self.drain_log = Path(self.temp.name) / "drain.json"
        drain_raw = {"arm": "faber", "fixture_id": bench.FIXTURE_ID,
                     "complete": True, "live_requests": 0, "live_handles": 0,
                     "live_conversations": 0}
        self.drain_log.write_text(json.dumps(drain_raw) + "\n")
        profile = next(row for row in load_manifest()["cache_profiles"]
                       if row["id"] == "daemon_exercising")
        self.evidence = {
            "schema_version": 1, "arm": "faber", "fixture_id": bench.FIXTURE_ID,
            "cache_profile": "daemon_exercising",
            "cache_settings": {key: value for key, value in profile.items() if key != "id"},
            "offload_settings": {"enabled": False, "kernel_passthrough": False},
            "mounted": True, "mounted_root": str(self.root),
            "mount_table_entry": "fuse.faber on /prepared/faber type fuse.faber",
            "candidate_identity": {key: "a" * 64 for key in
                                   ("source_sha256", "build_sha256", "options_sha256")},
            "request_evidence": {
                "scope": "candidate_smoke", "arm": "faber",
                "fixture_id": bench.FIXTURE_ID, "request_count": 100,
                "evidence_file": str(self.request_log),
                "sha256": digest(self.request_log),
            },
            "drain_evidence": {
                "arm": "faber", "fixture_id": bench.FIXTURE_ID,
                "complete": True, "live_requests": 0, "live_handles": 0,
                "live_conversations": 0, "evidence_file": str(self.drain_log),
                "sha256": digest(self.drain_log),
            },
        }

    def tearDown(self):
        self.temp.cleanup()

    def test_accepts_complete_hub_attached_evidence(self):
        checked = bench.validate_candidate_evidence(self.evidence, self.root)
        self.assertEqual(checked["request_evidence"]["request_count"], 100)

    def test_rejects_missing_required_evidence(self):
        evidence = deepcopy(self.evidence)
        del evidence["drain_evidence"]
        with self.assertRaisesRegex(bench.BenchmarkError, "drain evidence"):
            bench.validate_candidate_evidence(evidence, self.root)

        evidence = deepcopy(self.evidence)
        del evidence["request_evidence"]
        with self.assertRaisesRegex(bench.BenchmarkError, "request evidence"):
            bench.validate_candidate_evidence(evidence, self.root)

        evidence = deepcopy(self.evidence)
        evidence["request_evidence"]["scope"] = ""
        with self.assertRaisesRegex(bench.BenchmarkError, "request evidence"):
            bench.validate_candidate_evidence(evidence, self.root)

    def test_rejects_cache_offload_and_tampered_evidence(self):
        evidence = deepcopy(self.evidence)
        evidence["cache_settings"]["kernel_file_data_cache"] = "enabled"
        with self.assertRaisesRegex(bench.BenchmarkError, "cache settings"):
            bench.validate_candidate_evidence(evidence, self.root)

        evidence = deepcopy(self.evidence)
        evidence["offload_settings"]["kernel_passthrough"] = True
        with self.assertRaisesRegex(bench.BenchmarkError, "offload settings"):
            bench.validate_candidate_evidence(evidence, self.root)

        evidence = deepcopy(self.evidence)
        evidence["request_evidence"]["request_count"] = 101
        with self.assertRaisesRegex(bench.BenchmarkError, "contents do not match"):
            bench.validate_candidate_evidence(evidence, self.root)

        evidence = deepcopy(self.evidence)
        evidence["request_evidence"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(bench.BenchmarkError, "hash mismatch"):
            bench.validate_candidate_evidence(evidence, self.root)


class BenchmarkOrchestrationTests(unittest.TestCase):
    def test_uses_pinned_fio_and_retains_the_full_schedule(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            fixture_content = b"synthetic fixture contents"
            arm_entries = []
            for arm in bench.ARMS:
                root = base / arm
                root.mkdir()
                fixture = root / "fixture.bin"
                fixture.write_bytes(fixture_content)
                arm_entries.append({
                    "arm": arm, "root": str(root), "fixture_path": str(fixture),
                    "fixture_id": bench.FIXTURE_ID,
                    "fixture_size_bytes": len(fixture_content),
                    "fixture_sha256": digest(fixture),
                })
            arms_path = base / "arms.json"
            arms_path.write_text(json.dumps({
                "schema_version": 1, "workload": bench.WORKLOAD, "clients": 1,
                "cache_profile": "daemon_exercising", "fixture_id": bench.FIXTURE_ID,
                "arms": arm_entries,
            }))
            pins_path = base / "pins.json"
            pins_path.write_text(json.dumps({
                "linux_dependencies": {"fio": {"version": "3.38"}},
            }))
            candidate_path = base / "candidate-evidence.json"
            mount_entry = "fuse.faber on /prepared/faber type fuse.faber"
            evidence = {
                "candidate_identity": {key: "a" * 64 for key in
                                       ("source_sha256", "build_sha256", "options_sha256")},
                "mount_table_entry": mount_entry,
            }
            candidate_path.write_text(json.dumps(evidence))
            out = base / "out"
            fio_path = base / "pinned-prefix/bin/fio"
            args = Namespace(
                out=out, arms=arms_path, pins=pins_path,
                baseline_prefix=base / "pinned-prefix",
                candidate_evidence=candidate_path,
            )
            run_calls = []

            def record_run(fio, arm_info, arm, label, repetition, output,
                           expected_mount_entries):
                run_calls.append((Path(fio), arm, label, repetition))
                record = {
                    "arm": arm,
                    "kind": "warmup" if repetition is None else "measured",
                    "repetition": repetition,
                }
                if repetition is not None:
                    record["rate_mib_s"] = 100.0
                return record

            with (
                patch.object(bench, "FIXTURE_BYTES", len(fixture_content)),
                patch.object(bench, "validate_pins", return_value={"fio_path": str(fio_path)}),
                patch.object(bench, "validate_candidate_evidence", return_value=evidence),
                patch.object(bench, "current_mount_details", return_value={
                    "filesystem_type": "ext4", "line": "ext4 on /direct type ext4",
                }),
                patch.object(bench, "current_fuse_mount_entry", return_value=mount_entry),
                patch.object(bench, "_version", return_value=("fio-3.38", "")) as version,
                patch.object(bench, "_run_record", side_effect=record_run) as run_record,
            ):
                receipt = bench.run_benchmark(args)

            self.assertEqual(receipt["status"], "valid_throughput_row")
            self.assertEqual(len(receipt["runs"]), 24)
            self.assertEqual(len(run_calls), 24)
            expected_schedule = [(arm, "warmup", None) for arm in bench.ARMS]
            expected_schedule.extend(
                (arm, f"rep_{repetition:02d}", repetition)
                for repetition in range(1, bench.REPETITIONS + 1)
                for arm in bench._ordered_arms(repetition)
            )
            self.assertEqual([(arm, label, repetition)
                              for _fio, arm, label, repetition in run_calls], expected_schedule)
            self.assertTrue(all(call[0] == fio_path for call in run_calls))
            self.assertEqual(version.call_args.args[0], fio_path)
            self.assertEqual(run_record.call_count, 24)
            self.assertEqual(receipt["fio_version_command"], [str(fio_path), "--version"])
            self.assertEqual(json.loads((out / "receipt.json").read_text())["status"],
                             "valid_throughput_row")


if __name__ == "__main__":
    unittest.main()
