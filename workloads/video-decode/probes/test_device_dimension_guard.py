#!/usr/bin/env python3
"""Verify device JPEG dimensions are rejected during SOF parsing, before buffers."""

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

MAIN = '''import from "norma:fs" fs
import from "./jpeg" jpeg

main args args {
    if args.length() ≢ 1 then panic "usage: dimension-probe IMAGE.jpg"
    let list<b8> data ← fs.read_bytes(args[0])
    mut list<int> meta ← empty
    mut list<int> coefs ← empty
    let list<saturating<u8>> samples ← jpeg.decode_core(data, true, mut meta, mut coefs)
    panic "oversized frame was accepted"
}
'''


def frame_header(width: int, height: int) -> bytes:
    # A one-component SOF0 segment is enough to reach the dimension check; no image
    # data or scan is needed. One over-limit axis at a time keeps any accidental late
    # allocation small while still testing both advertised bounds.
    payload = bytes((8,)) + height.to_bytes(2, "big") + width.to_bytes(2, "big") + bytes((1, 1, 0x11, 0))
    return b"\xff\xd8\xff\xc0" + (len(payload) + 2).to_bytes(2, "big") + payload


class DeviceDimensionGuard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.faber = os.environ.get("FABER", str(ROOT / "target/debug/faber"))
        cls.temp = tempfile.TemporaryDirectory(prefix="jpeg-device-dimensions-")
        cls.addClassCleanup(cls.temp.cleanup)
        cls.package = Path(cls.temp.name) / "package"
        source = cls.package / "src"
        source.mkdir(parents=True)
        shutil.copyfile(HERE / "faber.toml", cls.package / "faber.toml")
        for module in MODULES:
            shutil.copyfile(HERE / "src" / f"{module}.fab", source / f"{module}.fab")
        (source / "main.fab").write_text(MAIN)

    def test_oversized_width_and_height_fail_during_decode(self):
        with tempfile.TemporaryDirectory(prefix="jpeg-device-dimensions-input-") as directory:
            image = Path(directory) / "header.jpg"
            for width, height in ((8193, 1), (1, 8193)):
                with self.subTest(width=width, height=height):
                    image.write_bytes(frame_header(width, height))
                    result = subprocess.run(
                        [self.faber, "run", str(self.package), "--", str(image)],
                        capture_output=True,
                        text=True,
                        timeout=180,
                    )
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertIn("device decoder supports dimensions up to 8192", result.stderr + result.stdout)
                    self.assertNotIn("oversized frame was accepted", result.stderr + result.stdout)


if __name__ == "__main__":
    unittest.main()
