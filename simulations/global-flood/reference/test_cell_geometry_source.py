"""Guard the scalar corner sharing required by the native CPU geometry lane."""

import re
import unittest
from pathlib import Path


class CellGeometryCornerSharingTest(unittest.TestCase):
    def test_each_edge_reuses_its_projected_endpoints(self):
        source = (Path(__file__).resolve().parents[1] / "src" / "sphere.fab").read_text()
        cell = source.split("kernel cell_geometry", 1)[1].split("kernel face_geometry", 1)[0]
        interior = cell.split("if lr ≽ 0.0", 1)[1].split("area[[i, j]] ← a", 1)[0]
        bindings = dict(re.findall(
            r"let f64 (p\d\d[xyz]) ← (point\(f, x[12], y[12], [012]\.0\))",
            interior,
        ))
        expected = {
            f"p{x}{y}{axis}": f"point(f, x{x}, y{y}, {component}.0)"
            for x in (1, 2) for y in (1, 2)
            for component, axis in enumerate("xyz")
        }
        self.assertEqual(bindings, expected)
        self.assertEqual(interior.count("point("), 12)
        edges = dict(re.findall(r"let f64 (west|east|south|north) ← arc\(([^\n]*)\)", interior))
        for edge, corners in {"west": ("11", "12"), "east": ("21", "22"),
                              "south": ("11", "21"), "north": ("12", "22")}.items():
            self.assertEqual(edges[edge].split(", "),
                             [f"p{corner}{axis}" for corner in corners for axis in "xyz"])
        self.assertEqual(len(edges), 4)


if __name__ == "__main__":
    unittest.main()
