"""Small protocol and orchestration checks for the secondary CPU-device probe."""

import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import parallel_benchmark as bench
from measure_support import check_output, exact_output, make_inputs


class CommandAssemblyTests(unittest.TestCase):
    def test_cpu_measurement_uses_explicit_grid_without_stats(self):
        command = bench.faber_command(
            bench.FABER, "cpu", bench.PARALLEL_SHAPE, 5, 3,
            threads=4, partitions=3,
        )
        self.assertIn("--device", command)
        self.assertIn("--threads", command)
        self.assertIn("--partitions", command)
        self.assertNotIn("--stats", command)
        self.assertEqual(command[-5:], ["64", "16", "64", "5", "3"])
        self.assertEqual(command[command.index("--threads") + 1], "4")
        self.assertEqual(command[command.index("--partitions") + 1], "3")

    def test_stats_are_a_separate_explicit_diagnostic(self):
        command = bench.faber_command(
            bench.FABER, "cpu", bench.PARALLEL_SHAPE, 1, 1,
            threads=2, partitions=3, stats=True,
        )
        self.assertEqual(command.count("--stats"), 1)
        self.assertEqual(command[-5:], ["64", "16", "64", "1", "1"])

    def test_reference_route_does_not_claim_cpu_grid_controls(self):
        command = bench.faber_command(bench.FABER, "reference", bench.TINY_SHAPE, 1, 1)
        self.assertIn("reference", command)
        self.assertNotIn("--threads", command)
        self.assertNotIn("--partitions", command)


class OutputProtocolTests(unittest.TestCase):
    def setUp(self):
        self.dimensions = {"m": 2, "k": 3, "n": 4}
        self.a, self.b = make_inputs(2, 3, 4)
        self.expected = exact_output(self.a, self.b)
        self.token = float(self.expected[0, 0]) * 3

    def protocol(self, values=None):
        values = self.expected.reshape(-1).tolist() if values is None else values
        return "\n".join([
            "matmul-parallel-v1", "24680", "12345", json.dumps(self.token), json.dumps(values),
        ]) + "\n"

    def test_complete_protocol_and_exact_oracle(self):
        actual, timing, stats = bench.parse_output(
            self.protocol(), self.dimensions, 1, 1, self.token,
        )
        np.testing.assert_array_equal(actual, self.expected)
        result = check_output(self.a, self.b, actual, expected=self.expected)
        self.assertEqual(result["elements_checked"], 8)
        self.assertEqual(timing["boundary"], bench.BOUNDARY)
        self.assertEqual(timing["elapsed_ns"], [12345])
        self.assertIsNone(stats)

    def test_checker_rejects_corruption_and_protocol_rejects_truncation(self):
        bad = self.expected.copy()
        bad[-1, -1] += np.float32(1)
        with self.assertRaisesRegex(ValueError, "elements differ"):
            check_output(self.a, self.b, bad, expected=self.expected)
        with self.assertRaisesRegex(ValueError, "protocol"):
            bench.parse_output("matmul-parallel-v1\n1\n", self.dimensions, 1, 1, self.token)

    def test_stats_frame_is_parsed_only_for_diagnostic_runs(self):
        artifact = {"kind": "faber-run-stats", "format_version": 1,
                    "device": {"runtime": {"cpu_partitions": {"workers": 2}}}}
        text = (self.protocol() + bench.DEVICE_STATS_MARKER + "\n" + bench.STATS_MARKER
                + "\n" + json.dumps(artifact) + "\n")
        actual, _, parsed = bench.parse_output(
            text, self.dimensions, 1, 1, self.token, stats_expected=True,
        )
        np.testing.assert_array_equal(actual, self.expected)
        self.assertEqual(parsed, artifact)
        with self.assertRaisesRegex(ValueError, "unexpectedly contains"):
            bench.parse_output(text, self.dimensions, 1, 1, self.token, stats_expected=False)


class DistributionAndMetadataTests(unittest.TestCase):
    @staticmethod
    def artifact(*, workers=2, partitions=3, incomplete=False):
        launch = {"entry": "matmul", "workgroups": 8, "complete": not incomplete,
                  "faulted": incomplete, "partitions": [
                      {"partition": 0, "scheduled": [0, 3], "completed": [0, 3]},
                      {"partition": 1, "scheduled": [3, 6], "completed": [3, 6]},
                      {"partition": 2, "scheduled": [6, 8], "completed": [6, 8]},
                  ]}
        return {"kind": "faber-run-stats", "format_version": 1, "run": {"exit": 0},
                "device": {"runtime": {"cpu_partitions": {
                    "workers": workers, "partitions": partitions, "memory_model": "shared-store",
                    "unlogged_launches": 0, "launch_log_bound": 64, "logged_launches": 1,
                    "entries": [{"entry": "matmul", "launches": 1,
                                 "scheduled_workgroups": 8, "completed_workgroups": 8,
                                 "complete_launches": 1, "faulted_launches": 0}],
                    "launches": [launch],
                }}}}

    def test_distribution_requires_observed_counts_and_completed_ranges(self):
        summary = bench.validate_cpu_distribution(
            self.artifact(), 2, 3, require_split=True, expected_launches=1,
        )
        self.assertEqual(summary["workers"], 2)
        self.assertEqual(summary["launches"][0]["workgroups"], 8)
        with self.assertRaisesRegex(ValueError, "count differs"):
            bench.validate_cpu_distribution(
                self.artifact(workers=1), 2, 3, require_split=True, expected_launches=1,
            )
        with self.assertRaisesRegex(ValueError, "did not complete"):
            bench.validate_cpu_distribution(
                self.artifact(incomplete=True), 2, 3, require_split=True, expected_launches=1,
            )
        with self.assertRaisesRegex(ValueError, "launch count"):
            bench.validate_cpu_distribution(
                self.artifact(), 2, 3, require_split=True, expected_launches=2,
            )

    def test_primary_time_checks_keep_secondary_boundary_label(self):
        record = {
            "elapsed_ns": [1000], "repeats": 1, "windows": 1,
            "boundary": bench.BOUNDARY,
            "power_before": {"source": "AC", "raw": "Now drawing from 'AC Power'",
                             "timestamp": "2026-11-01T10:00:00Z"},
            "power_after": {"source": "AC", "raw": "Now drawing from 'AC Power'",
                            "timestamp": "2026-11-01T10:00:01Z"},
            "execution_path": "Faber MIR CPU-device route",
        }
        checked = bench.validate_timing(record)
        self.assertEqual(checked["boundary"], bench.BOUNDARY)
        self.assertEqual(checked["execution_path"], record["execution_path"])

    def test_failed_process_keeps_both_power_snapshots(self):
        before = {"power": {"source": "AC", "raw": "Now drawing from 'AC Power'",
                            "timestamp": "2026-11-01T10:00:00Z"}}
        after = {"power": {"source": "AC", "raw": "Now drawing from 'AC Power'",
                           "timestamp": "2026-11-01T10:00:01Z"}}
        receipt = {"runs": [], "execution_path": "test CPU route", "boundary": bench.BOUNDARY}
        a, b = make_inputs(2, 3, 4)
        expected = exact_output(a, b)
        with patch.object(bench, "FABER", Path(bench.sys.executable)), \
                patch.object(bench, "host_snapshot", side_effect=[before, after]), \
                patch.object(bench.measurement, "run_process", side_effect=RuntimeError("timeout")), \
                patch.object(bench, "write_json"):
            with self.assertRaisesRegex(RuntimeError, "timeout"):
                bench.execute_case(
                    receipt, bench.OUT / "receipt.json", bench.OUT / "raw",
                    "failed-run", device="cpu", dimensions=bench.TINY_SHAPE,
                    repeats=1, windows=1, a=a, b=b, expected=expected,
                    threads=2, partitions=3,
                )
        failed = receipt["runs"][0]
        self.assertEqual(failed["status"], "fail")
        self.assertEqual(failed["power_before"], before["power"])
        self.assertEqual(failed["power_after"], after["power"])

    def test_receipt_paths_reject_an_existing_immutable_path(self):
        path = bench.OUT / "existing-receipt.json"
        original_exists = Path.exists

        def exists(candidate):
            return candidate == path or original_exists(candidate)

        with patch.object(Path, "exists", exists):
            with self.assertRaisesRegex(FileExistsError, "immutable"):
                bench.receipt_paths(path)


if __name__ == "__main__":
    unittest.main()
