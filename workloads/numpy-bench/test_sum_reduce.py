import os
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

    def test_grid_route_output_contract(self):
        """The grid route's printed output: TIME lines only (the f64-accumulator section is host
        mode), the readback as S,0 — and the harness that judges the Metal run accepts the
        identical F32 sum against the f64 reference within the repo tolerance."""
        ref = check.load_case("sum-reduce")
        text = "\n".join(["IO,0.41"] + ["TIME,%d,0.00248" % r for r in range(bench.FABER_REPS["sum-reduce"])]
                          + ["S,0,49996730.0"])
        io, times, samples = bench.parse_faber(text, ref.FABER_TAGS)
        self.assertEqual(io, 0.41)
        self.assertEqual(len(times["TIME"]), bench.FABER_REPS["sum-reduce"])
        self.assertEqual(times["TIMEN"], {})
        self.assertEqual(samples, {"s": {0: 49996730.0}})
        ok, ma, mr, n = check.check_samples(samples, {"s": np.array([49996728.6627537])}, ref.TOL)
        self.assertTrue(ok)
        self.assertLessEqual(ma, 4.0)   # one f32 ulp at ~5e7
        self.assertLess(mr, 1e-6)
        self.assertEqual(n, 1)

    def test_case_source_matches_variant_modes(self):
        """Each non-host mode bench.py dispatches for sum-reduce has a branch in the case source, and
        the grid branch still calls the rank-2 kernel while the historical row-partial route stays."""
        path = os.path.join(bench.HERE, "cases", "sum-reduce", "faber", "src", "main.fab")
        with open(path, encoding="utf-8") as f:
            src = f.read()
        modes = {mode for _, _, _, mode in bench.FABER["sum-reduce"]}
        self.assertEqual(modes, {None, "host", "kernel", "grid"})
        for mode in modes - {None, "host"}:      # host is the else branch, not a mode constant
            self.assertIn('mode ≡ "%s"' % mode, src)
        self.assertIn("kernel allsum(tensor<f32, [100000, 1000]> x, mut tensor<f32, [1]> out)", src)
        self.assertIn("out[[0]] ← reduce via sum from x at [r, c] thread lane let v ∴ v", src)
        self.assertIn("rowsum(x, dom, mut part)", src)
        self.assertIn("s ← part.sum()", src)


if __name__ == "__main__":
    unittest.main()
