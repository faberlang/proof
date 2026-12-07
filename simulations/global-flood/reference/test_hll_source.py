#!/usr/bin/env python3
"""Guard the shared per-face HLL celerity calculations."""
from pathlib import Path
import unittest


class HllSourceTest(unittest.TestCase):
    def test_celerities_are_shared_inside_each_active_face(self):
        source = (Path(__file__).resolve().parents[1] / "src/kernels.fab").read_text()
        helpers = source.split("kernel hll_sl(", 1)[1].split("kernel hll_w(", 1)[0]
        self.assertNotIn(".sqrt()", helpers)
        for axis in ("x", "y"):
            with self.subTest(axis=axis):
                body = source.split(f"kernel flux_{axis}<", 1)[1].split("\nkernel ", 1)[0]
                self.assertEqual(body.count(".sqrt()"), 2)
                self.assertIn(
                    "if hls ≻ 0.0 or hrs ≻ 0.0 {\n"
                    "                let f64 c_l ← (g * hls).sqrt()\n"
                    "                let f64 c_r ← (g * hrs).sqrt()\n"
                    "                let f64 s_l ← hll_sl(hls, unl, hrs, unr, c_l, c_r)\n"
                    "                let f64 s_r ← hll_sr(hls, unl, hrs, unr, c_l, c_r)",
                    body,
                )


    def test_flux_reuses_views_and_divisors(self):
        source = (Path(__file__).resolve().parents[1] / "src/kernels.fab").read_text()
        for axis in ("x", "y"):
            with self.subTest(axis=axis):
                body = source.split(f"kernel flux_{axis}<", 1)[1].split("\nkernel ", 1)[0]
                views, lanes = body.split("for from h at [i, j] thread lane let hc", 1)
                self.assertEqual(views.count(".shift("), 15)
                self.assertNotIn(".shift(", lanes)
                self.assertIn("let i32 lr ← i % p - gg", lanes)
                for cell in "abcd":
                    self.assertEqual(lanes.count(f"1.0 / h{cell}"), 1)
                    self.assertEqual(lanes.count(f"* inv_h{cell}"), 3)
                self.assertEqual(lanes.count("1.0 / (s_r - s_l)"), 1)
                self.assertIn("s_l ≺ 0.0 and s_r ≻ 0.0 ✓ 1.0 / (s_r - s_l)", lanes)
                self.assertEqual(lanes.count("s_l, s_r, inv_ds)"), 4)


if __name__ == "__main__":
    unittest.main()
