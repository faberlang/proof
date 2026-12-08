"""Unit tests for papers/scripta/assemble-pages.py series sorting."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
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

    def test_skips_prework_dirs_without_build_script_and_fails_on_missing_pdf(self) -> None:
        script_path = Path(__file__).resolve().parent / "assemble-pages.py"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Built paper directory
            p0 = root / "papers" / "00-demo"
            (p0 / "scripta").mkdir(parents=True)
            (p0 / "scripta" / "build").write_text("#!/bin/sh\n", encoding="utf-8")
            (p0 / "README.md").write_text("# Demo Paper\n", encoding="utf-8")
            (p0 / "00-demo.pdf").write_bytes(b"%PDF-1.4\n")
            # Pre-work-only directory (no scripta/build) must be skipped cleanly
            prework = root / "papers" / "02-prework-only" / "pre-work"
            prework.mkdir(parents=True)
            (prework / "README.md").write_text("# Pre-work\n", encoding="utf-8")

            out_dir = root / "site"
            res = subprocess.run(
                [sys.executable, str(script_path), "--repo-root", str(root), "--out", str(out_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            self.assertTrue((out_dir / "papers" / "00-demo.pdf").is_file())
            self.assertNotIn("02-prework-only", (out_dir / "index.html").read_text(encoding="utf-8"))

            # Drafted paper with scripta/build but missing PDF must still fail closed
            p1 = root / "papers" / "01-missing-pdf"
            (p1 / "scripta").mkdir(parents=True)
            (p1 / "scripta" / "build").write_text("#!/bin/sh\n", encoding="utf-8")
            res2 = subprocess.run(
                [sys.executable, str(script_path), "--repo-root", str(root), "--out", str(out_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res2.returncode, 0)
            self.assertIn("expected built PDF missing", res2.stderr)


if __name__ == "__main__":
    unittest.main()
