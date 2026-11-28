"""Focused tests for the MPEG-1 reference decoder.

Run from this directory with: python3 -m unittest test_mpeg1

The proof is DcOnlySeedClipTests: the committed DC-only intra seed clip
decodes to the pinned framemd5 oracle (golden/mpeg1) frame for frame. The
other classes pin the header, bit-reader and slice-parsing pieces and the
refusals that keep the decoder honest about its DC-only intra subset.
"""
import os
import unittest
from fractions import Fraction

import mpeg1

HERE = os.path.dirname(os.path.abspath(__file__))
SEED_CLIP = os.path.join(HERE, "..", "vectors", "mpeg1", "01_intra_44x36_q2.m1v")
SEED_GOLDEN = os.path.join(HERE, "..", "golden", "mpeg1", "01_intra_44x36_q2.framemd5")


def pack_bits(fields):
    """Pack (value, width) fields MSB-first, padding the last byte with zeroes."""
    bits = "".join(format(value, "0%db" % width) for value, width in fields)
    bits += "0" * (-len(bits) % 8)
    return bytes(int(bits[i:i + 8], 2) for i in range(0, len(bits), 8))


class BitReaderTests(unittest.TestCase):
    def test_msb_first_reads_and_unstuffed_ff(self):
        br = mpeg1.BitReader(b"\xff\x00\xa5")
        self.assertEqual(br.read_bits(8), 0xFF)
        self.assertEqual(br.read_bits(8), 0x00)  # unlike JPEG, FF 00 is not stuffing
        self.assertEqual(br.read_bits(4), 0xA)
        self.assertEqual(br.read_bit(), 0)
        self.assertEqual(br.read_bits(3), 0b101)

    def test_byte_alignment_and_start_code_scan(self):
        br = mpeg1.BitReader(b"\xe0\x99\x00\x00\x01\xb3\x12\x34")
        self.assertEqual(br.read_bits(3), 0b111)
        self.assertEqual(br.byte_align(), 5)
        code = br.next_start_code()
        self.assertEqual(code, mpeg1.StartCode(0xB3, 2))
        self.assertEqual(br.read_bits(8), 0x12)
        self.assertEqual(br.read_bits(8), 0x34)

    def test_unaligned_scan_discards_remaining_current_byte(self):
        br = mpeg1.BitReader(b"\x80\x00\x00\x01\x00")
        self.assertEqual(br.read_bit(), 1)
        self.assertEqual(br.next_start_code().code, 0)

    def test_truncated_and_missing_start_codes_are_clear_errors(self):
        with self.assertRaisesRegex(mpeg1.Mpeg1Error, "truncated.*start code"):
            mpeg1.BitReader(b"\x00\x00\x01").next_start_code()
        with self.assertRaisesRegex(mpeg1.Mpeg1Error, "no MPEG-1 start code"):
            mpeg1.BitReader(b"ordinary bytes").next_start_code()
        with self.assertRaisesRegex(mpeg1.Mpeg1Error, "ended"):
            mpeg1.BitReader(b"").read_bit()


class HeaderTests(unittest.TestCase):
    def test_sequence_dimensions_rate_and_optional_matrices(self):
        fields = [
            (352, 12), (288, 12), (3, 4), (4, 4), (12345, 18),
            (1, 1), (20, 10), (1, 1), (0, 1), (0, 1),
        ]
        header = mpeg1.parse_sequence_header(mpeg1.BitReader(pack_bits(fields)))
        self.assertEqual((header.width, header.height), (352, 288))
        self.assertEqual(header.aspect_ratio_information, 3)
        self.assertEqual(header.frame_rate_code, 4)
        self.assertEqual(header.frame_rate, Fraction(30000, 1001))
        self.assertEqual(header.bit_rate_value, 12345)
        self.assertEqual(header.vbv_buffer_size_value, 20)
        self.assertEqual(header.constrained_parameters_flag, 1)
        self.assertIsNone(header.intra_quantiser_matrix)
        self.assertIsNone(header.non_intra_quantiser_matrix)

    def test_sequence_optional_quantiser_matrices(self):
        intra = list(range(64))
        non_intra = [255 - i for i in range(64)]
        fields = [
            (16, 12), (16, 12), (1, 4), (3, 4), (0, 18),
            (1, 1), (1, 10), (0, 1), (1, 1),
        ]
        fields.extend((value, 8) for value in intra)
        fields.append((1, 1))
        fields.extend((value, 8) for value in non_intra)
        header = mpeg1.parse_sequence_header(mpeg1.BitReader(pack_bits(fields)))
        self.assertEqual(header.intra_quantiser_matrix, tuple(intra))
        self.assertEqual(header.non_intra_quantiser_matrix, tuple(non_intra))

    def test_sequence_rejects_bad_marker_and_reserved_rate(self):
        fields = [
            (16, 12), (16, 12), (1, 4), (3, 4), (0, 18),
            (0, 1), (1, 10), (0, 1), (0, 1), (0, 1),
        ]
        with self.assertRaisesRegex(mpeg1.Mpeg1Error, "marker_bit"):
            mpeg1.parse_sequence_header(mpeg1.BitReader(pack_bits(fields)))
        fields[5] = (1, 1)
        fields[3] = (0, 4)
        with self.assertRaisesRegex(mpeg1.Mpeg1Error, "frame_rate_code"):
            mpeg1.parse_sequence_header(mpeg1.BitReader(pack_bits(fields)))

    def test_gop_time_code_fields(self):
        fields = [
            (1, 1), (7, 5), (42, 6), (1, 1), (13, 6), (25, 6), (1, 1), (0, 1),
        ]
        header = mpeg1.parse_gop_header(mpeg1.BitReader(pack_bits(fields)))
        self.assertEqual(
            (header.drop_frame_flag, header.hours, header.minutes, header.seconds,
             header.pictures, header.closed_gop, header.broken_link),
            (1, 7, 42, 13, 25, 1, 0),
        )

    def test_gop_marker_is_checked(self):
        fields = [(0, 1), (0, 5), (0, 6), (0, 1), (0, 6), (0, 6), (0, 1), (0, 1)]
        with self.assertRaisesRegex(mpeg1.Mpeg1Error, "GOP.*marker_bit"):
            mpeg1.parse_gop_header(mpeg1.BitReader(pack_bits(fields)))

    def test_picture_i_p_and_b_header_fields(self):
        i_fields = [(17, 10), (1, 3), (0x1234, 16), (0, 1)]
        i = mpeg1.parse_picture_header(mpeg1.BitReader(pack_bits(i_fields)))
        self.assertEqual((i.temporal_reference, i.picture_type, i.vbv_delay), (17, "I", 0x1234))
        self.assertIsNone(i.forward_f_code)
        self.assertEqual(i.extra_information_picture, ())

        p_fields = [
            (513, 10), (2, 3), (0xFFFF, 16), (1, 1), (5, 3),
            (1, 1), (0xA5, 8), (0, 1),
        ]
        p = mpeg1.parse_picture_header(mpeg1.BitReader(pack_bits(p_fields)))
        self.assertEqual((p.temporal_reference, p.picture_type), (513, "P"))
        self.assertEqual((p.full_pel_forward_vector, p.forward_f_code), (1, 5))
        self.assertIsNone(p.backward_f_code)
        self.assertEqual(p.extra_information_picture, (0xA5,))

        b_fields = [
            (2, 10), (3, 3), (7, 16), (0, 1), (2, 3), (1, 1), (6, 3), (0, 1),
        ]
        b = mpeg1.parse_picture_header(mpeg1.BitReader(pack_bits(b_fields)))
        self.assertEqual(b.picture_type, "B")
        self.assertEqual((b.forward_f_code, b.backward_f_code), (2, 6))

    def test_picture_rejects_reserved_type_and_zero_f_code(self):
        reserved = pack_bits([(0, 10), (4, 3), (0, 16)])
        with self.assertRaisesRegex(mpeg1.Mpeg1Error, "picture_coding_type"):
            mpeg1.parse_picture_header(mpeg1.BitReader(reserved))
        zero_forward = pack_bits([(0, 10), (2, 3), (0, 16), (0, 1), (0, 3)])
        with self.assertRaisesRegex(mpeg1.Mpeg1Error, "forward f_code"):
            mpeg1.parse_picture_header(mpeg1.BitReader(zero_forward))

    def test_start_code_dispatch_and_slice_refusal(self):
        br = mpeg1.BitReader(b"\x00\x00\x01\x00" + pack_bits([(9, 10), (1, 3), (0, 16), (0, 1)]))
        start_code = br.next_start_code()
        picture = mpeg1.parse_header(br, start_code)
        self.assertEqual(picture.temporal_reference, 9)
        with self.assertRaisesRegex(mpeg1.Mpeg1Error, "slice decoding requires active sequence"):
            mpeg1.parse_header(br, 0x01)


class DcOnlyDecodeTests(unittest.TestCase):
    @staticmethod
    def _stream(width, height, *, ac_bits="10", picture_type=1, pictures=1):
        def start(code, payload=b""):
            return b"\x00\x00\x01" + bytes([code]) + payload

        sequence = pack_bits([
            (width, 12), (height, 12), (1, 4), (3, 4), (0, 18),
            (1, 1), (0, 10), (0, 1), (0, 1), (0, 1),
        ])
        stream = bytearray(start(0xB3, sequence))
        mb_width = (width + 15) // 16
        mb_height = (height + 15) // 16
        for _ in range(pictures):
            picture_header = pack_bits([
                (0, 10), (picture_type, 3), (0xFFFF, 16),
                *(([(0, 1), (1, 3)] if picture_type in (2, 3) else [])),
                (0, 1),
            ])
            stream.extend(start(0x00, picture_header))
            if picture_type != 1:
                continue
            for row in range(mb_height):
                fields = [(2, 5), (0, 1)]
                for mb_x in range(mb_width):
                    fields.extend(((1, 1), (1, 1)))  # address increment, intra type
                    for block in range(6):
                        if block < 4:
                            # A +1 first DC difference verifies prediction within
                            # the slice; the next slice must reset to 128.
                            if row == 0 and mb_x == 0 and block == 0:
                                fields.extend(((0, 2), (1, 1)))
                            else:
                                fields.append((4, 3))  # luma DC-size zero: 100
                        else:
                            fields.append((0, 2))  # chroma DC-size zero: 00
                        fields.append((int(ac_bits, 2), len(ac_bits)))
                stream.extend(start(row + 1, pack_bits(fields)))
        stream.extend(start(0xB7))
        return bytes(stream)

    def test_cropped_yuv420p_placement_and_slice_dc_predictor_reset(self):
        frames = mpeg1.decode(self._stream(17, 17, pictures=3))
        self.assertEqual(len(frames), 3)
        for frame in frames:
            self.assertEqual((frame.width, frame.height, frame.pixel_format), (17, 17, "yuv420p"))
            self.assertEqual(frame.size, 17 * 17 + 2 * 9 * 9)
            y = frame.data[:17 * 17]
            cb, cr = frame.data[17 * 17:17 * 17 + 81], frame.data[17 * 17 + 81:]
            for row in range(17):
                expected = 129 if row < 16 else 128
                self.assertEqual(y[row * 17:(row + 1) * 17], bytes([expected]) * 17)
            self.assertEqual(cb, bytes([128]) * 81)
            self.assertEqual(cr, bytes([128]) * 81)

    def test_macroblock_address_stuffing_and_escape_vlcs(self):
        bits = [
            (int("00000001111", 2), 11),
            (int("00000001000", 2), 11),
            (1, 1),
        ]
        self.assertEqual(
            mpeg1._read_macroblock_address_increment(mpeg1.BitReader(pack_bits(bits))),
            34,
        )

    def test_non_eob_ac_payload_is_refused(self):
        with self.assertRaisesRegex(mpeg1.Mpeg1Error, "unsupported MPEG-1 AC coefficient"):
            mpeg1.decode(self._stream(16, 16, ac_bits="11"))

    def test_inter_picture_is_refused_before_macroblock_decode(self):
        with self.assertRaisesRegex(mpeg1.Mpeg1Error, "unsupported MPEG-1 inter picture type P"):
            mpeg1.decode(self._stream(16, 16, picture_type=2))


def _pinned_framemd5(path):
    """The (size, md5) rows of a committed ffmpeg framemd5 golden."""
    rows = []
    with open(path) as handle:
        for line in handle:
            if line.startswith("#") or not line.strip():
                continue
            fields = [field.strip() for field in line.split(",")]
            rows.append((int(fields[4]), fields[5]))
    return rows


class DcOnlySeedClipTests(unittest.TestCase):
    """The committed DC-only intra seed decodes to the pinned framemd5 oracle."""

    def test_seed_decodes_to_the_pinned_framemd5_for_every_frame(self):
        rows = _pinned_framemd5(SEED_GOLDEN)
        self.assertEqual(len(rows), 3)
        with open(SEED_CLIP, "rb") as handle:
            frames = mpeg1.decode(handle.read())
        self.assertEqual(len(frames), len(rows))
        for index, (frame, (size, digest)) in enumerate(zip(frames, rows)):
            with self.subTest(frame=index):
                self.assertEqual(
                    (frame.width, frame.height, frame.pixel_format),
                    (44, 36, "yuv420p"),
                )
                self.assertEqual(frame.size, size)
                self.assertEqual(frame.md5, digest)
        self.assertEqual(len({frame.md5 for frame in frames}), 3)

    def test_seed_blocks_decode_to_one_constant_value_each(self):
        # A DC-only block is a constant block, so this pins the seed's bytes:
        # an AC coefficient anywhere would break a block's constancy. The
        # 44x36 crop leaves partial blocks on the right and bottom edges.
        with open(SEED_CLIP, "rb") as handle:
            frames = mpeg1.decode(handle.read())
        luma_size, chroma_width, chroma_height = 44 * 36, 22, 18
        for frame in frames:
            planes = (
                (frame.data[:luma_size], 44, 36),
                (frame.data[luma_size:luma_size + chroma_width * chroma_height],
                 chroma_width, chroma_height),
                (frame.data[luma_size + chroma_width * chroma_height:],
                 chroma_width, chroma_height),
            )
            for plane, width, height in planes:
                for y0 in range(0, height, 8):
                    for x0 in range(0, width, 8):
                        block = {
                            plane[y * width + x]
                            for y in range(y0, min(y0 + 8, height))
                            for x in range(x0, min(x0 + 8, width))
                        }
                        self.assertEqual(len(block), 1, (x0, y0, sorted(block)))


if __name__ == "__main__":
    unittest.main()
