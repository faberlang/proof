"""Unit tests for papers/scripta/assemble-pages.py series sorting."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest


def load_module():
    script_path = Path(__file__).resolve().parent / "assemble-pages.py"
    spec = importlib.util.spec_from_file_location("assemble_pages", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class AssemblePagesSortTest(unittest.TestCase):
    def test_umbrella_precedes_subnumbered_companions(self) -> None:
        mod = load_module()
        dirs = [
            Path("11-binary-self-discovery"),
            Path("06-10-target-wgsl"),
            Path("06-02-target-c"),
            Path("06-01-target-clif"),
            Path("06-cross-target-compilation"),
            Path("01-single-source-gpu-scaling"),
            Path("00-introducing-faber"),
            Path("07-destination-owned-numerics"),
            Path("06-00-edge-case"),
        ]
        ordered = [p.name for p in sorted(dirs, key=mod.series_sort_key)]
        self.assertEqual(
            ordered,
            [
                "00-introducing-faber",
                "01-single-source-gpu-scaling",
                "06-cross-target-compilation",
                "06-00-edge-case",
                "06-01-target-clif",
                "06-02-target-c",
                "06-10-target-wgsl",
                "07-destination-owned-numerics",
                "11-binary-self-discovery",
            ],
        )


if __name__ == "__main__":
    unittest.main()
