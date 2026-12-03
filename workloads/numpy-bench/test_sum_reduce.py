import unittest

import numpy as np

import bench
import check


class SumReduceVariantsTest(unittest.TestCase):
    def test_grid_and_historical_device_routes(self):
        variants = {v[0]: v[1:] for v in bench.FABER["sum-reduce"]}
        self.assertEqual(variants["device-metal-grid"], ("faber", "device:metal", "grid"))
        self.assertEqual(variants["device-metal"], ("faber", "device:metal", "kernel"))
        for name, mode in (("device-metal-grid", "grid"), ("device-metal", "kernel")):
            _, how, actual_mode = variants[name]
            self.assertEqual(bench.faber_cmd("faber", how, "pkg", ["data", "2", actual_mode]),
                             ["faber", "run", "--device", "metal", "pkg", "--", "data", "2", mode])

    def test_sum_tolerance_against_f64_reference(self):
        ref = check.load_case("sum-reduce")
        expected = {"s": np.array([49996728.6627537], dtype=np.float64)}
        self.assertTrue(check.check_samples({"s": {0: 49996730.0}}, expected, ref.TOL)[0])
        self.assertFalse(check.check_samples({"s": {0: 49996830.0}}, expected, ref.TOL)[0])


if __name__ == "__main__":
    unittest.main()
