"""Functional checks for text/binary input and matched Numba worker QoS."""
import os
from pathlib import Path
import platform
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True

# Give the test enough Numba capacity for the requested 1/2/4 worker sweep.
_test_thread_limit = min(4, os.cpu_count() or 1)
os.environ["NUMBA_NUM_THREADS"] = str(_test_thread_limit)

import numba
import numpy as np

from baseline import dot_rows, load_inputs
from priority import configure_main_thread_utility, observe_numba_workers


class ParallelBaselineTests(unittest.TestCase):
    def test_text_and_little_endian_directory_match_exactly(self):
        b = np.array([0, 7, -11, 13, -17], dtype=np.int32)
        a = np.array(
            [
                [0, 0, 0, 0, 0],
                [1, -2, 3, -4, 5],
                [-5, 4, -3, 2, -1],
                [7, 0, -8, 0, 9],
            ],
            dtype=np.int32,
        )
        batch, length = a.shape
        self.assertEqual(length % 2, 1)

        target = Path(__file__).resolve().parents[4] / "target" / "performance" / "numba-integer-dot"
        target.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target) as temporary:
            root = Path(temporary)
            text_fixture = root / "input.txt"
            text_values = [*map(int, b), *map(int, a.ravel())]
            text_fixture.write_text(
                f"{batch}\n{length}\n"
                + "".join(f"{value}\n" for value in text_values),
                encoding="utf-8",
            )

            binary_fixture = root / "binary"
            binary_fixture.mkdir()
            (binary_fixture / "shape.txt").write_text(
                f"{batch}\n{length}\n", encoding="utf-8"
            )
            a.astype("<i4", copy=False).tofile(binary_fixture / "a.i32")
            b.astype("<i4", copy=False).tofile(binary_fixture / "b.i32")

            text_a, text_b = load_inputs(text_fixture)
            binary_a, binary_b = load_inputs(binary_fixture)
            np.testing.assert_array_equal(binary_a, text_a)
            np.testing.assert_array_equal(binary_b, text_b)
            self.assertEqual(binary_a.dtype, np.dtype(np.int32))
            self.assertEqual(binary_b.dtype, np.dtype(np.int32))
            self.assertTrue(binary_a.flags.c_contiguous and binary_b.flags.c_contiguous)

            expected = [
                sum(int(text_a[row, col]) * int(text_b[col]) for col in range(length))
                for row in range(batch)
            ]
            supported = [
                workers for workers in (1, 2, 4)
                if workers <= numba.config.NUMBA_NUM_THREADS
            ]
            self.assertIn(1, supported)
            main_qos = configure_main_thread_utility()
            if platform.system() == "Darwin":
                self.assertTrue(main_qos["supported"])
                self.assertEqual(main_qos["main_thread_qos_after_request"]["class"], "utility")
                self.assertEqual(main_qos["main_thread_qos_after_request"]["relative_priority"], 0)
            else:
                self.assertEqual(main_qos["status"], "unsupported")
                self.assertFalse(main_qos["matched"])

            for workers in supported:
                with self.subTest(workers=workers):
                    numba.set_num_threads(workers)
                    worker_qos = observe_numba_workers(workers, batch)
                    text_result = dot_rows(text_a, text_b)
                    binary_result = dot_rows(binary_a, binary_b)
                    self.assertEqual(text_result.dtype, np.dtype(np.int64))
                    self.assertEqual(binary_result.dtype, np.dtype(np.int64))
                    self.assertEqual([int(value) for value in text_result], expected)
                    self.assertEqual([int(value) for value in binary_result], expected)
                    self.assertEqual(numba.get_num_threads(), workers)
                    if platform.system() == "Darwin":
                        self.assertEqual(worker_qos["status"], "matched")
                        self.assertTrue(worker_qos["matched"])
                        self.assertGreaterEqual(
                            worker_qos["observed_compute_threads"], min(workers, batch)
                        )
                        for worker in worker_qos["workers"]:
                            self.assertEqual(worker["qos"]["class"], "utility")
                            self.assertEqual(worker["qos"]["relative_priority"], 0)
                            self.assertTrue(worker["setting_applied"])
                    else:
                        self.assertEqual(worker_qos["status"], "unsupported")
                        self.assertFalse(worker_qos["matched"])


if __name__ == "__main__":
    unittest.main()
