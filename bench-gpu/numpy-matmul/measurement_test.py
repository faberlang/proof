"""Focused protocol, failure-receipt, and receipt-immutability checks."""

import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import measurement
from measure_support import exact_output, make_inputs, validate_measurement


ROOT = measurement.ROOT
TARGET = ROOT / "target" / "performance" / "numpy-matmul"


def write_protocol(path, *, header="matmul-native-v3", shape=(2, 2), first_ns="24680",
                   values="[0.1,-1.2070313,0.33333334,-2.125]", token=0.6,
                   extra=None):
    lines = [header, str(first_ns), "12345", "67890", json.dumps(token),
             json.dumps(list(shape)), values]
    if extra is not None:
        lines.append(extra)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def power_snapshot(timestamp):
    return {
        "source": "AC",
        "raw": "Now drawing from 'AC Power'",
        "timestamp": timestamp,
    }


class ReadOutputTests(unittest.TestCase):
    def test_accepts_f32_round_trip_and_validates_timing(self):
        TARGET.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=TARGET) as temp_dir:
            path = Path(temp_dir) / "stdout.txt"
            a = np.eye(2, dtype=np.float32)
            b = np.array(
                [[np.float32(0.1), np.float32(-1.2070313)],
                 [np.float32(0.33333334), np.float32(-2.125)]],
                dtype=np.float32,
            )
            expected = np.array(
                [[math.fsum(float(a[i, k]) * float(b[k, j]) for k in range(2))
                  for j in range(2)] for i in range(2)],
                dtype=np.float32,
            )
            values_line = "[" + ",".join(str(value) for value in expected.ravel()) + "]"
            repeats, windows = 3, 2
            token = float(expected[0, 0]) * repeats * windows
            write_protocol(path, values=values_line, token=token)

            actual, timing = measurement.read_output(
                path, {"m": 2, "n": 2}, windows, repeats, token
            )
            np.testing.assert_array_equal(actual, expected)
            timing.update(
                power_before=power_snapshot("2026-11-01T10:00:00Z"),
                power_after=power_snapshot("2026-11-01T10:00:01Z"),
            )
            validated = validate_measurement(timing)
            self.assertEqual(validated["elapsed_ns"], [12345, 67890])

    def test_rejects_invalid_worker_output(self):
        TARGET.mkdir(parents=True, exist_ok=True)
        cases = (
            ("truncated", {"shape": (2, 2), "values": "[0.1,-1.2070313,0.33333334]"}),
            ("wrong shape", {"shape": (1, 4)}),
            ("corrupt token", {"token": 1.6}),
            ("extra output", {"extra": "unexpected"}),
            ("invalid header", {"header": "wrong-protocol"}),
            ("invalid first-call duration", {"first_ns": "0"}),
        )
        with tempfile.TemporaryDirectory(dir=TARGET) as temp_dir:
            path = Path(temp_dir) / "stdout.txt"
            for name, changes in cases:
                with self.subTest(case=name):
                    write_protocol(path, **changes)
                    with self.assertRaises(ValueError):
                        measurement.read_output(
                            path, {"m": 2, "n": 2}, 2, 3, 0.6
                        )


class MeasureReceiptTests(unittest.TestCase):
    def test_failed_worker_keeps_power_and_failure_report_without_ratio(self):
        TARGET.mkdir(parents=True, exist_ok=True)
        dimensions = {"m": 7, "k": 11, "n": 5}
        a, b = make_inputs(**dimensions)
        expected = exact_output(a, b)
        before = {"power": power_snapshot("2026-11-01T10:00:00Z")}
        after = {"power": power_snapshot("2026-11-01T10:00:01Z")}

        with tempfile.TemporaryDirectory(dir=TARGET) as temp_dir:
            temp = Path(temp_dir)
            receipt_path = temp / "failed.json"
            args = measurement.argparse.Namespace(
                size="smoke", receipt=receipt_path, repeats=2, windows=2,
                mode="benchmark", processes=1, threads="default",
            )

            def failed_worker(command, directory, environment, timeout=180):
                directory.mkdir(parents=True, exist_ok=True)
                (directory / "stdout.txt").write_text("", encoding="utf-8")
                (directory / "stderr.txt").write_text("worker failed\n", encoding="utf-8")
                measurement.write_json(
                    directory / "process.json",
                    {
                        "command": command,
                        "exit": 1,
                        "process_elapsed_ns": 50,
                        "stdout": str((directory / "stdout.txt").relative_to(ROOT)),
                        "stderr": str((directory / "stderr.txt").relative_to(ROOT)),
                        "peak_rss": None,
                    },
                )
                raise RuntimeError("process exit 1: test worker")

            with (
                patch.object(measurement, "OUT", temp / "output"),
                patch.object(measurement, "git", return_value="a" * 40),
                patch.object(measurement, "check_build", return_value={}),
                patch.object(measurement, "make_inputs", return_value=(a, b)),
                patch.object(measurement, "exact_output", return_value=expected),
                patch.object(measurement, "host_snapshot", side_effect=[before, after]),
                patch.object(measurement, "run_process", side_effect=failed_worker),
            ):
                with self.assertRaisesRegex(RuntimeError, "process exit 1"):
                    measurement.measure(args)

            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            self.assertEqual(receipt["status"], "fail")
            self.assertIn("process exit 1", receipt["error"])
            self.assertEqual(len(receipt["runs"]), 1)
            run = receipt["runs"][0]
            self.assertEqual(run["status"], "fail")
            self.assertEqual(run["exit"], 1)
            self.assertEqual(run["power_before"], before["power"])
            self.assertEqual(run["power_after"], after["power"])

            rendered = measurement.report(receipt)
            saved_report = receipt_path.with_suffix(".md").read_text(encoding="utf-8")
            self.assertIn("Status: fail.", rendered)
            self.assertIn("Failure: process exit 1", rendered)
            self.assertNotIn("median Faber/NumPy workload ratio", rendered)
            self.assertEqual(saved_report, rendered)

    def test_report_rejects_invalid_samples_and_withholds_partial_failure_ratio(self):
        run = {
            'status': 'pass', 'implementation': 'faber', 'elapsed_ns': [100],
            'repeats': 1, 'windows': 1, 'boundary': measurement.BOUNDARY,
            'first_matmul_ns': 200,
            'cold_boundary': 'first-allocated-matmul-ready-inputs-v1',
            'power_before': power_snapshot('2026-11-01T10:00:00Z'),
            'power_after': power_snapshot('2026-11-01T10:00:01Z'),
        }
        receipt = {'status': 'fail', 'size': 'smoke', 'source_commit': 'test',
                   'error': 'later worker failed', 'runs': [run, dict(run, implementation='numpy')]}
        self.assertNotIn('median Faber/NumPy workload ratio', measurement.report(receipt))
        for key, invalid in [('elapsed_ns', [0]), ('first_matmul_ns', -1),
                             ('cold_boundary', 'input-generation-included')]:
            with self.subTest(key=key):
                bad = dict(receipt, runs=[dict(run, **{key: invalid})])
                with self.assertRaises(ValueError):
                    measurement.report(bad)

    def test_existing_receipt_is_immutable(self):
        TARGET.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=TARGET) as temp_dir:
            receipt_path = Path(temp_dir) / "existing.json"
            original = '{"status":"pass"}\n'
            receipt_path.write_text(original, encoding="utf-8")
            args = measurement.argparse.Namespace(
                size="smoke", receipt=receipt_path, repeats=1, windows=1,
                mode="verify", processes=1, threads="default",
            )
            with self.assertRaisesRegex(FileExistsError, "immutable"):
                measurement.measure(args)
            self.assertEqual(receipt_path.read_text(encoding="utf-8"), original)


if __name__ == "__main__":
    unittest.main()
