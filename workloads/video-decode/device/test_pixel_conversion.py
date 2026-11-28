#!/usr/bin/env python3
"""Focused source and arithmetic checks for JPEG device pixel conversion."""

from pathlib import Path
import unittest


SOURCE = (Path(__file__).parent / "src" / "device.fab").read_text(encoding="utf-8")


def component_index(x, y, h, v, hmax, vmax, offset, block_width):
    sx = x * h // hmax
    sy = y * v // vmax
    return offset + ((sy // 8 * block_width + sx // 8) * 64) + (sy % 8) * 8 + sx % 8


def host_block_stride(width, hmax, h):
    # jpeg.fab parse path: mcux = ceil(width / (8 * hmax)), component stride = mcux * h.
    return ((width + 8 * hmax - 1) // (8 * hmax)) * h


def clamp(value):
    return max(0, min(255, value))


def ycbcr_to_rgb(y, cb, cr):
    red = y + (91881 * (cr - 128) + 32768) // 65536
    green = y + (-22554 * (cb - 128) - 46802 * (cr - 128) + 32768) // 65536
    blue = y + (116130 * (cb - 128) + 32768) // 65536
    return clamp(red), clamp(green), clamp(blue)


class DevicePixelConversionTests(unittest.TestCase):
    def test_kernel_uses_one_plain_replication_addressing_path(self):
        helper = SOURCE.split("fn component_pixel_index", 1)[1].split("@ kernel", 1)[0]
        self.assertIn("px * ph / phmax", helper)
        self.assertIn("py * pv / pvmax", helper)
        self.assertIn("((block_y * pbw + block_x) * 64)", helper)
        self.assertIn("local_y * 8 + local_x", helper)
        self.assertIn("let i32 px ← x.maximum(0).minimum(8191)", helper)
        self.assertIn("let i32 py ← y.maximum(0).minimum(8191)", helper)
        self.assertIn("let i32 pbw ← block_width.maximum(1).minimum(1026)", helper)
        self.assertEqual(SOURCE.count("component_pixel_index("), 4)
        self.assertIn("so0, sb0)", SOURCE)
        self.assertIn("so1, sb1)", SOURCE)
        self.assertIn("so2, sb2)", SOURCE)

    def test_helper_envelopes_are_identities_for_advertised_frames(self):
        max_stride = 0
        max_plane = 0
        for hmax in range(1, 5):
            for vmax in range(1, 5):
                for h in range(1, hmax + 1):
                    for v in range(1, vmax + 1):
                        stride = host_block_stride(8192, hmax, h)
                        height = ((8192 + 8 * vmax - 1) // (8 * vmax)) * v
                        max_stride = max(max_stride, stride)
                        max_plane = max(max_plane, stride * height * 64)
        self.assertEqual(max_stride, 1026)
        self.assertLess(2 * max_plane, 250000000)
        self.assertLess(8192 * 8192 * 3, 2 ** 31)

    def test_block_stride_passes_through_unclamped(self):
        # The advertised limit is 8192 pixels and an hmax=3 frame that wide needs a
        # component stride of 1026 blocks, so a 1024 clamp would desynchronise the
        # kernel's addressing from the host layout that sized the sample tensor.
        self.assertNotIn("minimum(1024)", SOURCE)
        self.assertIn("let i32 sb0 ← bw0", SOURCE)
        self.assertIn("let i32 sb1 ← bw1", SOURCE)
        self.assertIn("let i32 sb2 ← bw2", SOURCE)

    def test_former_stride_clamp_corrupted_wide_hmax3_frames(self):
        # Within the advertised 8192 the host stride first exceeds 1024 at width 8185
        # with hmax=3. Below that width the old clamp was an identity; from 8185 on it
        # silently redirected every component block row >= 1 to earlier blocks.
        for width in range(1, 8185):
            self.assertLessEqual(host_block_stride(width, 3, 3), 1024)
        for width in range(8185, 8193):
            stride = host_block_stride(width, 3, 3)
            self.assertEqual(stride, 1026)
            clamped = component_index(width - 1, 8, 3, 1, 3, 1, 0, 1024)
            exact = component_index(width - 1, 8, 3, 1, 3, 1, 0, stride)
            self.assertNotEqual(clamped, exact)
            self.assertLess(clamped, exact)

    def test_advertised_envelope_fits_the_padded_component_blocks(self):
        # Every width and height up to the advertised 8192, all sampling factors. The
        # address is monotone in x and y, so the bottom-right pixel bounds a frame;
        # each axis is swept at the other axis' maximum.
        max_region = 0
        max_linear = 0
        for hmax in range(1, 5):
            for vmax in range(1, 5):
                for h in range(1, hmax + 1):
                    for v in range(1, vmax + 1):
                        bw_full = host_block_stride(8192, hmax, h)
                        bh_full = ((8192 + 8 * vmax - 1) // (8 * vmax)) * v
                        for width in range(1, 8193):
                            bw = host_block_stride(width, hmax, h)
                            address = component_index(width - 1, 8191, h, v, hmax, vmax, 0, bw)
                            self.assertLess(address, bw * bh_full * 64)
                        for height in range(1, 8193):
                            bh = ((height + 8 * vmax - 1) // (8 * vmax)) * v
                            address = component_index(
                                8191, height - 1, h, v, hmax, vmax, 0, bw_full)
                            self.assertLess(address, bw_full * bh * 64)
                        max_region = max(max_region, bw_full * bh_full * 64)
                        max_linear = max(
                            max_linear, ((bh_full - 1) * bw_full + bw_full - 1) * 64 + 63)
        # The kernel addresses in i32: the largest index it can form for a
        # three-component 8192x8192 frame (two earlier components, then the last
        # block's last cell) still fits.
        self.assertLess(2 * max_region + max_linear, 2 ** 31)

    def test_kernel_addressing_matches_reference_replication_upsampling(self):
        # reference/jpeg.py _output builds row-major planes and samples output (x, y)
        # at (x*h // hmax, y*v // vmax); the kernel indexes the block-major store the
        # device IDCT writes. Both routes must select the same component sample.
        for hmax in range(1, 5):
            for vmax in range(1, 5):
                for h in range(1, hmax + 1):
                    for v in range(1, vmax + 1):
                        width, height = 33, 19
                        bw = host_block_stride(width, hmax, h)
                        bh = ((height + 8 * vmax - 1) // (8 * vmax)) * v
                        plane = [[(sy * 1000 + sx) for sx in range(bw * 8)] for sy in range(bh * 8)]
                        store = [
                            plane[by * 8 + r][bx * 8 + c]
                            for by in range(bh) for bx in range(bw)
                            for r in range(8) for c in range(8)
                        ]
                        self.assertEqual(len(store), bw * bh * 64)
                        for y in range(height):
                            for x in range(width):
                                expected = plane[y * v // vmax][x * h // hmax]
                                self.assertEqual(
                                    store[component_index(x, y, h, v, hmax, vmax, 0, bw)],
                                    expected,
                                )

    def test_odd_edges_fit_the_padded_component_blocks(self):
        for width, height in ((1, 1), (9, 17), (33, 19)):
            for hmax in range(1, 5):
                for vmax in range(1, 5):
                    blocks_wide = (width + 8 * hmax - 1) // (8 * hmax)
                    blocks_high = (height + 8 * vmax - 1) // (8 * vmax)
                    for h in range(1, hmax + 1):
                        for v in range(1, vmax + 1):
                            bw, bh = blocks_wide * h, blocks_high * v
                            for y in range(height):
                                for x in range(width):
                                    address = component_index(x, y, h, v, hmax, vmax, 0, bw)
                                    self.assertGreaterEqual(address, 0)
                                    self.assertLess(address, bw * bh * 64)

    def test_kernel_keeps_exact_fixed_point_color_rules(self):
        self.assertIn("if md ≡ 2", SOURCE)
        self.assertIn("91881 * (cr - 128) + 32768 ⇒ 16", SOURCE)
        self.assertIn("0 - (22554 * (cb - 128))", SOURCE)
        self.assertIn("0 - (46802 * (cr - 128))", SOURCE)
        self.assertIn("116130 * (cb - 128) + 32768 ⇒ 16", SOURCE)
        self.assertIn("green_sum ⇒ 16", SOURCE)
        self.assertEqual(ycbcr_to_rgb(128, 128, 128), (128, 128, 128))
        self.assertEqual(ycbcr_to_rgb(0, 0, 0), (0, 135, 0))
        self.assertEqual(ycbcr_to_rgb(128, 0, 255), (255, 81, 0))
        self.assertEqual(ycbcr_to_rgb(100, 200, 30), (0, 145, 228))


if __name__ == "__main__":
    unittest.main()
