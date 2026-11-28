#!/usr/bin/env python3
"""Run the JPEG device pipeline and compare its PNM with the reference and host."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE / "reference"))
import jpeg

VECTORS = (
    "07_33x17_gray_q75.jpg",
    "02_16x16_444_q75.jpg",
    "03_16x16_420_q75.jpg",
    "05_33x17_422_q75.jpg",
)


class DevicePipelinePixels(unittest.TestCase):
    def test_device_matches_reference_and_host_pnm(self):
        faber = os.environ.get("FABER", str(ROOT / "target/debug/faber"))
        env = os.environ.copy()
        env["FABER"] = faber
        env.setdefault("DEVICE", "cpu")
        with tempfile.TemporaryDirectory(prefix="jpeg-device-pixels-") as directory:
            for name in VECTORS:
                with self.subTest(vector=name, device=env["DEVICE"]):
                    image = HERE / "vectors" / name
                    expected = jpeg.decode(image.read_bytes()).to_pnm()
                    device = subprocess.run(
                        ["bash", str(HERE / "device/run.sh"), str(image)],
                        capture_output=True,
                        env=env,
                        timeout=180,
                    )
                    self.assertEqual(
                        device.returncode,
                        0,
                        device.stderr.decode(errors="replace")[-4000:],
                    )
                    self.assertEqual(device.stdout, expected)

                    host_output = Path(directory) / (name + ".host.pnm")
                    host = subprocess.run(
                        [faber, "run", str(HERE), "--", str(image), str(host_output)],
                        capture_output=True,
                        text=True,
                        timeout=180,
                    )
                    self.assertEqual(host.returncode, 0, host.stderr)
                    self.assertEqual(host_output.read_bytes(), expected)
                    self.assertEqual(device.stdout, host_output.read_bytes())


if __name__ == "__main__":
    unittest.main()
