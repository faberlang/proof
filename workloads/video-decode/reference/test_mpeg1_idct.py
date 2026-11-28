"""Focused tests for MPEG-1 dequantisation and the FFmpeg simple integer IDCT.

Run from this directory with: python3 -m unittest test_mpeg1_idct
"""
import os
import shutil
import unittest

import capture_mpeg1_idct_oracle as idct_oracle
import mpeg1_idct as mpeg_idct


class SimpleIdctTests(unittest.TestCase):
    def test_zero_block_is_zero(self):
        self.assertEqual(mpeg_idct.simple_idct([0] * 64), ((0,) * 8,) * 8)

    def test_dc_only_block(self):
        block = [0] * 64
        block[0] = 1024
        # The simple IDCT's fixed-point column pass maps DC 1024 to 128.
        self.assertEqual(mpeg_idct.simple_idct(block), ((128,) * 8,) * 8)

    def test_ffmpeg_block_outputs_cover_both_axes_and_every_position(self):
        ffmpeg = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
        if not ffmpeg:
            self.skipTest("pinned FFmpeg is required for the block-output oracle")

        fixture = idct_oracle.capture_oracle(ffmpeg)
        self.assertEqual(fixture["format"], "mpeg1-simple-idct-block-oracle-v1")
        self.assertEqual(len(fixture["blocks"]), 29)
        self.assertEqual(fixture["quantiser_scale"], 4)
        self.assertEqual(fixture["intra_quantiser_matrix_scan_order"], [14] * 64)

        covered = set()
        for sample in fixture["blocks"]:
            block = [0] * 64
            for coefficient in sample["dequantized_coefficients"]:
                block[coefficient["index"]] = coefficient["value"]
            key = (sample["axis"], sample["position"], sample["level"])
            covered.add(key)
            with self.subTest(axis=sample["axis"], position=sample["position"],
                              level=sample["level"]):
                self.assertEqual(
                    tuple(tuple(row) for row in sample["pixels"]),
                    mpeg_idct.simple_idct(block),
                )

        self.assertEqual(covered, {("dc", 0, 0)} | {
            (axis, position, level)
            for axis in ("horizontal", "vertical")
            for position in range(1, 8)
            for level in (1, -1)
        })

    def test_sparse_ac_matches_hand_computed_integer_basis(self):
        block = [0] * 64
        block[0] = 1024
        block[1] = 8
        # Hand calculation from FFmpeg's W1/W3/W5/W7 row constants and
        # arithmetic shifts gives row intermediates 8192 +
        # (89, 75, 50, 18, -18, -50, -75, -89). The column pass then gives
        # this same pixel row for each y coordinate.
        expected_row = (129, 129, 129, 128, 128, 127, 127, 127)
        self.assertEqual(mpeg_idct.simple_idct(block), (expected_row,) * 8)

    def test_negative_descaling_rounds_down_before_pixel_clipping(self):
        block = [0] * 64
        block[0] = 1024
        block[1] = -8
        # The negative half of the sparse basis must use arithmetic >> (floor),
        # not truncation toward zero: its last three samples are 129.
        expected_row = (127, 127, 127, 128, 128, 129, 129, 129)
        self.assertEqual(mpeg_idct.simple_idct(block), (expected_row,) * 8)

    def test_put_path_clips_to_eight_bit_samples(self):
        positive = [0] * 64
        positive[0] = 2047
        negative = [0] * 64
        negative[0] = -2048
        self.assertEqual(mpeg_idct.simple_idct(positive), ((255,) * 8,) * 8)
        self.assertEqual(mpeg_idct.simple_idct(negative), ((0,) * 8,) * 8)


class DequantisationTests(unittest.TestCase):
    def test_zero_block_stays_zero(self):
        self.assertEqual(
            mpeg_idct.dequantize_block([0] * 64, 1, intra=True), (0,) * 64,
        )
        self.assertEqual(
            mpeg_idct.dequantize_block([0] * 64, 1, intra=False), (0,) * 64,
        )

    def test_intra_dc_is_scaled_by_eight_and_not_quantised(self):
        block = [0] * 64
        block[0] = 128
        actual = mpeg_idct.dequantize_block(block, 31, intra=True)
        self.assertEqual(actual[0], 1024)
        self.assertEqual(sum(actual[1:]), 0)

    def test_intra_and_non_intra_use_distinct_matrices_and_rules(self):
        levels = [0] * 64
        levels[1] = 1
        intra_matrix = [16] * 64
        intra_matrix[1] = 32
        non_intra_matrix = [16] * 64

        intra = mpeg_idct.dequantize_block(
            levels, 2, intra=True, quantiser_matrix=intra_matrix,
        )
        non_intra = mpeg_idct.dequantize_block(
            levels, 2, intra=False, quantiser_matrix=non_intra_matrix,
        )
        # Intra: floor(1*2*32/8)=8, oddified down to 7.
        # Non-intra: floor((2*1+1)*2*16/16)=6, oddified down to 5.
        self.assertEqual((intra[1], non_intra[1]), (7, 5))

    def test_negative_levels_are_oddified_with_their_sign(self):
        levels = [0] * 64
        levels[1] = -1
        actual = mpeg_idct.dequantize_block(levels, 1, intra=True)
        # Default intra matrix[1] is 16: floor(16/8)=2, oddified to 1.
        self.assertEqual(actual[1], -1)

    def test_coefficients_are_clipped_after_oddification(self):
        levels = [0] * 64
        levels[0] = 400
        levels[1] = 1000
        levels[2] = -1000
        matrix = [255] * 64
        actual = mpeg_idct.dequantize_block(
            levels, 31, intra=True, quantiser_matrix=matrix,
        )
        self.assertEqual(actual[0], 2047)   # intra DC: 400 * 8
        self.assertEqual(actual[1], 2047)
        self.assertEqual(actual[2], -2048)
        self.assertTrue(all(-2048 <= value <= 2047 for value in actual))

    def test_sequence_header_matrix_order_conversion(self):
        scan_order = tuple(range(1, 65))
        natural = mpeg_idct.quantiser_matrix_from_zigzag(scan_order)
        self.assertEqual(natural[0], 1)
        self.assertEqual(natural[1], 2)
        self.assertEqual(natural[8], 3)
        self.assertEqual(natural[63], 64)


if __name__ == "__main__":
    unittest.main()
