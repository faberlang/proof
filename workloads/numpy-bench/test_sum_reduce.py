import unittest

import numpy as np

import bench
import check


class SumReduceTest(unittest.TestCase):
    def test_variants_and_tolerance(self):
        variants = {name: (pkg, how, mode) for name, pkg, how, mode in bench.FABER["sum-reduce"]}
        self.assertEqual(variants["device-metal-grid"], ("faber", "device:metal", "grid"))
        self.assertEqual(variants["device-metal"], ("faber", "device:metal", "kernel"))
        self.assertEqual(variants["rust"], ("faber", "rust", "host"))
        ref = check.load_case("sum-reduce")
        exact = {"s": np.array([49996728.6627537])}
        self.assertTrue(check.check_samples({"s": {0: 49996730.0}}, exact, ref.TOL)[0])
        self.assertFalse(check.check_samples({"s": {0: 49996830.0}}, exact, ref.TOL)[0])


if __name__ == "__main__":
    unittest.main()
