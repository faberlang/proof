#!/usr/bin/env python3
"""Ensure the host JPEG decoder rejects a frame with no decoded scan."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
MODULES = ("util", "bits", "huffman", "idct", "color", "jpeg")


def frame_without_scan() -> bytes:
    dqt = b"\xff\xdb\x00\x43\x00" + bytes([1]) * 64
    sof = b"\xff\xc0\x00\x0b\x08\x00\x01\x00\x01\x01\x01\x11\x00"
    return b"\xff\xd8" + dqt + sof + b"\xff\xd9"


class IncompleteImage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.faber = os.environ.get("FABER", str(ROOT / "target/debug/faber"))
        cls.temp = tempfile.TemporaryDirectory(prefix="jpeg-incomplete-image-")
        cls.addClassCleanup(cls.temp.cleanup)
        cls.package = Path(cls.temp.name) / "package"
        source = cls.package / "src"
        source.mkdir(parents=True)
        shutil.copyfile(HERE / "faber.toml", cls.package / "faber.toml")
        for module in MODULES:
            shutil.copyfile(HERE / "src" / f"{module}.fab", source / f"{module}.fab")
        image = ", ".join(str(value) for value in frame_without_scan())
        (source / "main.fab").write_text(
            'import from "./jpeg" let jpeg\n'
            "main {\n"
            f"    let list<b8> image ← [{image}]\n"
            "    let list<saturating<u8>> pixels ← jpeg.decode_to_samples(image)\n"
            '    panic "incomplete image was accepted"\n'
            "}\n",
            encoding="utf-8",
        )

    def test_frame_header_without_scan_is_refused(self):
        result = subprocess.run(
            [self.faber, "run", str(self.package)],
            capture_output=True,
            text=True,
            timeout=180,
        )
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("no complete image", result.stderr + result.stdout)
        self.assertNotIn("incomplete image was accepted", result.stderr + result.stdout)


if __name__ == "__main__":
    unittest.main()
