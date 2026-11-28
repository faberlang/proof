"""Focused checks for the native worker's stdout and metadata contracts."""

import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

import worker


SCENARIO_DIR = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = SCENARIO_DIR.parents[2]
WORKER_PATH = Path(worker.__file__).resolve()


class WorkerTest(unittest.TestCase):
    def test_protocol_full_output_and_metadata(self):
        metadata_path = (
            WORKSPACE_ROOT
            / "target"
            / "performance"
            / "numpy-matmul"
            / "worker-test"
            / "metadata.json"
        )
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        completed = subprocess.run(
            [
                sys.executable,
                str(WORKER_PATH),
                "2",
                "3",
                "4",
                "2",
                "2",
                "--metadata",
                str(metadata_path),
            ],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        lines = completed.stdout.splitlines()
        self.assertEqual(len(lines), 7)
        self.assertEqual(lines[0], "matmul-native-v3")
        first_matmul_ns = int(lines[1])
        self.assertGreater(first_matmul_ns, 0)
        elapsed_ns = [int(line) for line in lines[2:4]]
        self.assertTrue(all(value > 0 for value in elapsed_ns))
        token = json.loads(lines[4])
        shape = json.loads(lines[5])
        values = json.loads(lines[6])
        self.assertEqual(shape, [2, 4])
        self.assertEqual(len(values), 8)

        a, b = worker.make_inputs(2, 3, 4)
        expected = np.matmul(a, b)
        actual = np.asarray(values, dtype=np.float32).reshape(shape)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(token, float(expected[0, 0]) * 5)

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata_path.unlink()
        self.assertEqual(metadata["protocol"], "matmul-native-v3")
        self.assertEqual(metadata["numpy_version"], np.__version__)
        self.assertEqual(metadata["python"]["sys_version"], sys.version)
        self.assertGreater(metadata["process"]["pid"], 0)
        self.assertIn("value", metadata["process"]["scheduling_nice"])
        thread_count = metadata["process"]["thread_count"]
        self.assertEqual(thread_count["method"], "ps -M -p PID; count rows after the header")
        self.assertTrue(
            thread_count["count"] is None or thread_count["count"] > 0
        )
        if thread_count["count"] is None:
            self.assertTrue(thread_count["error"])
        extension = metadata["numpy_extension"]
        self.assertIn("path", extension)
        self.assertIn("sha256", extension)
        if extension["sha256"] is None:
            self.assertTrue(extension["error"])
        else:
            self.assertEqual(len(extension["sha256"]), 64)
        self.assertTrue(metadata["numpy_show_config"])
        self.assertEqual(metadata["measurement"]["elapsed_ns"], elapsed_ns)
        self.assertEqual(
            metadata["measurement"]["boundary"],
            "allocated-matmul-plus-scalar-consumption-v1",
        )
        self.assertEqual(metadata["measurement"]["first_matmul_ns"], first_matmul_ns)
        self.assertEqual(
            metadata["measurement"]["cold_boundary"],
            "first-allocated-matmul-ready-inputs-v1",
        )
        self.assertIn("unit", metadata["max_rss"])
        expected_thread_environment = {
            name: value
            for name, value in sorted(env.items())
            if any(marker in name.upper() for marker in worker.THREAD_ENV_MARKERS)
        }
        self.assertEqual(metadata["thread_environment"], expected_thread_environment)

    def test_worker_does_not_modify_environment(self):
        args = worker.parse_args(["1", "1", "1", "1", "1"])
        before = dict(os.environ)
        with contextlib.redirect_stdout(io.StringIO()):
            worker.run(args)
        self.assertEqual(dict(os.environ), before)

    def test_cli_rejects_out_of_range_parameters(self):
        for arguments in (
            ["0", "1", "1", "1", "1"],
            ["2049", "1", "1", "1", "1"],
            ["1", "0", "1", "1", "1"],
            ["1", "2049", "1", "1", "1"],
            ["1", "1", "0", "1", "1"],
            ["1", "1", "2049", "1", "1"],
            ["1", "1", "1", "0", "1"],
            ["1", "1", "1", "10001", "1"],
            ["1", "1", "1", "1", "0"],
            ["1", "1", "1", "1", "21"],
        ):
            with self.subTest(arguments=arguments):
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    with self.assertRaises(SystemExit) as error:
                        worker.parse_args(arguments)
                self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
