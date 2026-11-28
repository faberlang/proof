#!/usr/bin/env python3
"""Focused IDCT device proof; run with FABER=target/debug/faber DEVICE=cpu|metal.

Builds an IDCT-only temporary package from the current host decoder modules.
Checks the JPEG hand-off and every reconstructed block sample against the
unmodified Python reference, as well as the Faber host IDCT. No upsampling,
colour kernel, PNM driver, or full-vector golden comparison is run.
Missing compilers/devices fail rather than skip this acceptance proof.
"""

from __future__ import annotations

import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE / "reference"))
import jpeg  # noqa: E402

MODULES = ("util", "bits", "huffman", "idct", "color", "jpeg")
# Small, complementary hand-offs: edge padding, sampling, grayscale, restart,
# and high-frequency noise. The full 21-vector PNM comparison is a separate proof.
VECTORS = (
    "01_1x1_444_q75.jpg",
    "05_33x17_422_q75.jpg",
    "06_33x17_420_q95.jpg",
    "07_33x17_gray_q75.jpg",
    "10_64x64_420_q75_rst1b.jpg",
    "12_100x75_440_q75.jpg",
    "13_100x60_411_q75.jpg",
    "14_129x97_444_q95_noise.jpg",
)


def clamp_regression_blocks():
    # A diagonal AC term keeps centered samples in [-512, 511], where the
    # reference table and the host's saturating-byte store agree. Its column
    # workspace exceeds 8191, so clamping that workspace changes visible pixels.
    blocks = []
    for value in (-2047, 2047):
        block = [0] * 64
        block[9] = value
        blocks.append(block)
    return blocks


def synthetic_blocks():
    blocks = [[0] * 64] + clamp_regression_blocks()
    # Include both sides of the negative and positive half-step boundaries.
    for dc in (-8193, -2040, -5, -4, -3, 3, 4, 5, 2040, 8192):
        blocks.append([dc] + [0] * 63)
    # Every natural-order coordinate, both signs: catches transpose/stride errors.
    for position in range(64):
        for value in (-1023, 1023):
            block = [0] * 64
            block[position] = value
            blocks.append(block)
    rng = random.Random(17)
    for _ in range(12):
        blocks.append([rng.randint(-32768, 32767) for _ in range(64)])
    blocks.append([-(1 << 31), (1 << 31) - 1] * 32)
    return blocks


def expected_passes(block):
    """Reference butterfly, with the current Faber host's saturating-byte store.

    Unlike the Python decoder's wraparound range table, the host clamps even
    synthetic inputs outside the valid JPEG sample envelope.
    """
    workspace = [0] * 64
    for column in range(8):
        out = jpeg._idct_1d(*block[column::8])
        for row, value in enumerate(out):
            workspace[row * 8 + column] = (value + 1024) >> 11
    samples = []
    for row in range(8):
        out = jpeg._idct_1d(*workspace[row * 8:row * 8 + 8])
        samples.extend(min(255, max(0, ((value + 131072) >> 18) + 128)) for value in out)
    return workspace, samples


def legacy_clamped_samples(block):
    """Reproduce the removed 13-bit clamp in both passes, not just at output."""
    def butterfly(values):
        return jpeg._idct_1d(*(max(-8192, min(8191, value)) for value in values))

    workspace = [0] * 64
    for column in range(8):
        for row, value in enumerate(butterfly(block[column::8])):
            workspace[row * 8 + column] = (value + 1024) >> 11
    samples = []
    for row in range(8):
        out = butterfly(workspace[row * 8:row * 8 + 8])
        samples.extend(min(255, max(0, ((value + 131072) >> 18) + 128)) for value in out)
    return samples


def reference_blocks(image):
    """Capture the reference decoder's dequantized, component/block-major hand-off.

    Unscanned edge-padding blocks are zero coefficients (neutral samples), just
    as in the Faber hand-off. Stop before colour conversion to isolate the IDCT.
    """
    def collect(comps, width, height, adobe_transform):
        return [
            [0] * 64 if block is None else [
                value * quant for value, quant in zip(block, comp.quant)
            ]
            for comp in comps for block in comp.blocks
        ]

    with patch.object(jpeg, "_output", collect):
        return jpeg.decode(image.read_bytes())


MAIN = '''import from "norma:fs" fs
import from "./jpeg" jpeg
import from "./idct" host_idct
import from "./util" util
import from "./idct_device" device_idct

main args args {
    if args.length() ≢ 1 then panic "usage: idct-probe synthetic|IMAGE.jpg"
    mut list<int> coefs ← empty
    if args[0] ≡ "synthetic" {
        coefs ← [SYNTHETIC_COEFFICIENTS]
    } else {
        let list<b8> data ← fs.read_bytes(args[0])
        mut list<int> meta ← empty
        let list<saturating<u8>> unused ← jpeg.decode_core(data, true, mut meta, mut coefs)
        if unused.length() ≢ 0 then panic "coefficient mode rendered pixels"
        if meta.length() ≢ 6 + 4 * meta[2] then panic "wrong metadata length"
        mut int count ← 0
        for range 0 ‥ meta[2] let component {
            let int at ← 6 + component * 4
            count ← count + meta[at + 2] * meta[at + 3] * 64
        }
        if count ≢ coefs.length() then panic "coefficient layout disagrees with metadata"
    }
    if coefs.length() ≡ 0 or coefs.length() % 64 ≢ 0 then panic "incomplete block hand-off"
    let size N ← coefs.length()
    mut list<i32> values ← empty
    for range 0 ‥ N let i {
        values.append(coefs[i] ↦ i32)
    }
    let tensor<i32, [size N]> input ← values ↦ tensor<i32, [size N]>
    mut tensor<i64, [size N]> columns ← ti64[size N] {}
    mut tensor<i32, [size N]> output ← ti32[size N] {}
    device_idct.idct_cols(input, mut columns)
    device_idct.idct_rows(columns, mut output)
    let list<i64> workspace ← columns.flatten()
    let list<i32> samples ← output.flatten()

    # Also compare to the unmodified Faber host IDCT, including its shortcuts.
    for range 0 ‥ coefs.length() / 64 let block_index {
        let int at ← block_index * 64
        mut list<int> block ← util.zeros_int(64)
        for range 0 ‥ 64 let k {
            block[k] ← coefs[at + k]
        }
        mut list<saturating<u8>> host ← util.filled_sat(64, 0)
        host_idct.idct_block(block, mut host, 8, 0, 0)
        for range 0 ‥ 64 let k {
            let i32 host_sample ← host[k] ↦ i32
            if samples[at + k] ≢ host_sample then panic "device IDCT differs from host"
        }
    }
    for range 0 ‥ N let i {
        print "§,§,§"(coefs[i], workspace[i], samples[i])
    }
}
'''


class IdctBounds(unittest.TestCase):
    def test_clamp_regressions_match_reference_and_change_visible_pixels(self):
        for block in clamp_regression_blocks():
            with self.subTest(coefficient=block[9]):
                workspace, samples = expected_passes(block)
                reference = list(jpeg.idct_islow(block))
                self.assertGreater(max(abs(value) for value in workspace), 8192)
                self.assertEqual(samples, reference)
                self.assertNotEqual(legacy_clamped_samples(block), reference)

    def test_column_workspace_fits_helper_envelope(self):
        # The butterfly is linear. Sum absolute matrix coefficients to bound
        # every column output for the entire i32 input domain, not just vectors.
        basis = [jpeg._idct_1d(*(int(i == j) for i in range(8))) for j in range(8)]
        norm = max(sum(abs(column[row]) for column in basis) for row in range(8))
        largest_workspace = ((1 << 31) * norm + 1024) >> 11
        self.assertLess(largest_workspace, 1 << 40)


class DeviceIdct(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.faber = os.environ.get("FABER", str(ROOT / "target/debug/faber"))
        cls.device = os.environ.get("DEVICE", "cpu")
        cls.temp = tempfile.TemporaryDirectory(prefix="jpeg-idct-")
        cls.addClassCleanup(cls.temp.cleanup)
        cls.package = Path(cls.temp.name)
        source = cls.package / "src"
        source.mkdir()
        shutil.copyfile(HERE / "device/faber.toml", cls.package / "faber.toml")
        for module in MODULES:
            shutil.copyfile(HERE / "src" / f"{module}.fab", source / f"{module}.fab")
        shutil.copyfile(HERE / "device/src/idct_device.fab", source / "idct_device.fab")
        coefficients = ", ".join(str(value) for block in synthetic_blocks() for value in block)
        (source / "main.fab").write_text(MAIN.replace("SYNTHETIC_COEFFICIENTS", coefficients))

    def run_probe(self, argument):
        result = subprocess.run(
            [self.faber, "run", "--device", self.device, str(self.package), "--", str(argument)],
            capture_output=True, text=True, timeout=180,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = [tuple(map(int, line.split(","))) for line in result.stdout.splitlines()]
        self.assertTrue(rows, "probe returned no IDCT samples")
        self.assertEqual(len(rows) % 64, 0, "probe returned an incomplete block")
        self.assertTrue(all(len(row) == 3 for row in rows))
        for at in range(0, len(rows), 64):
            coefficients, columns, samples = map(list, zip(*rows[at:at + 64]))
            expected_columns, expected_samples = expected_passes(coefficients)
            self.assertEqual(columns, expected_columns, f"column pass, block {at // 64}")
            self.assertEqual(samples, expected_samples, f"row pass, block {at // 64}")
        return rows

    def test_synthetic_blocks(self):
        rows = self.run_probe("synthetic")
        self.assertEqual([row[0] for row in rows], [v for b in synthetic_blocks() for v in b])
        self.assertGreater(max(abs(row[1]) for row in rows), 8192)
        self.assertGreater(max(abs(row[1]) for row in rows), (1 << 31) - 1)
        self.assertIn(0, [row[2] for row in rows])
        self.assertIn(255, [row[2] for row in rows])
        # The first synthetic block is zero; the next blocks isolate the clamp
        # regression and must agree with the unmodified reference range table.
        for index, block in enumerate(clamp_regression_blocks(), start=1):
            with self.subTest(coefficient=block[9]):
                samples = [row[2] for row in rows[index * 64:(index + 1) * 64]]
                self.assertEqual(samples, list(jpeg.idct_islow(block)))

    def test_current_decoder_handoff(self):
        for vector in VECTORS:
            with self.subTest(vector=vector, device=self.device):
                image = HERE / "vectors" / vector
                rows = self.run_probe(image)
                blocks = reference_blocks(image)
                coefficients = [value for block in blocks for value in block]
                self.assertEqual([row[0] for row in rows], coefficients)
                reference = [sample for block in blocks for sample in jpeg.idct_islow(block)]
                self.assertEqual([row[2] for row in rows], reference)

    def test_host_module_copies_are_current(self):
        for module in MODULES:
            with self.subTest(module=module):
                self.assertEqual(
                    (HERE / "src" / f"{module}.fab").read_bytes(),
                    (HERE / "device/src" / f"{module}.fab").read_bytes(),
                )


if __name__ == "__main__":
    unittest.main()
