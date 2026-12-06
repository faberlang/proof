"""Compare every seam table entry against the independent grid reference."""
import csv
import os
from pathlib import Path
import subprocess
import unittest

from flood_reference import Grid

ROOT = Path(__file__).resolve().parents[1]


class SeamMirrorsTest(unittest.TestCase):
    def test_all_tables_at_c8_and_c16(self):
        run = subprocess.run([os.environ.get("FABER_BIN", "faber"), "run", str(ROOT / "seamprobe")],
                             check=True, text=True, capture_output=True)
        self.assertIn("device: selected backend `cpu`", run.stderr)
        self.assertIn("kernels: cpu", run.stderr)
        grids = {n: Grid(n) for n in (8, 16)}
        seen = set()
        for line in csv.reader(run.stdout.splitlines()):
            self.assertEqual(line[0], "s")
            n, r, c, *actual = map(int, line[1:])
            grid = grids[n]
            self.assertNotIn((n, r, c), seen)
            seen.add((n, r, c))
            self.assertEqual(tuple(actual), grid.mx[r][c] + grid.my[r][c], (n, r, c))
        self.assertEqual(len(seen), sum(g.rows * g.cols for g in grids.values()))

    def test_projection_is_shared_in_each_branch(self):
        source = (ROOT / "src" / "sphere.fab").read_text().split("kernel seam_mirrors", 1)[1]
        for branch in (source.split("if lr ≽", 1)[1].split("mx_row[[", 1)[0],
                       source.split("if lc ≽", 1)[1].split("my_row[[", 1)[0]):
            self.assertIn("xa.abs() ≽ yb.abs()", branch)
            for call in ("owner(", "gnomonic_a(", "gnomonic_b(", "cell_index("):
                self.assertEqual(branch.count(call), 1, call)
        self.assertNotIn("mirror_part(", source)


if __name__ == "__main__":
    unittest.main()
