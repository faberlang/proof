#!/usr/bin/env python3
"""Deterministic writer for the DC-only MPEG-1 intra seed clip.

    make_dconly_intra.py [OUTPUT.m1v]

Writes the 3-frame 44x36 intra-only elementary stream used as the DC-only
seed (``01_intra_44x36_q2.m1v``). The bytes come from this script alone: no
encoder is involved, so regenerating the clip needs no ffmpeg and every
macroblock is intra with every block carrying exactly one DC coefficient
followed by EOB, by construction. That is the point of the seed: an
ffmpeg-encoded clip at any useful quality carries AC coefficients, which the
DC-only acceptance scope refuses.

The stream is a plain ISO 11172-2 elementary stream: one sequence header
(44x36, 25 fps, default quantiser matrices), one GOP and I-picture header per
frame (like ``-g 1``), one slice per macroblock row with quantiser_scale_code 2
(the ``q2`` in the clip name; the scale never changes a DC-only block), and a
sequence end code. DC differences vary per block, macroblock, plane and frame,
in both signs, so intra DC prediction, its per-slice reset and the 44x36 crop
(three macroblock rows of three macroblocks: luma 48x48 cropped to 44x36,
chroma 24x24 to 22x18) are all exercised.

A DC-only block reconstructs to a constant block: under the pinned simple IDCT
a DC coefficient of 8*dc yields exactly the sample value dc, so this clip's
framemd5 oracle is exact without running ffmpeg. golden/mpeg1/check_golden.sh
still verifies the committed golden against the pinned ffmpeg where it is
installed.
"""

import sys

WIDTH, HEIGHT = 44, 36
FRAMES = 3
QUANTISER_SCALE_CODE = 2
FRAME_RATE_CODE = 3  # 25 fps

SEQUENCE_HEADER_CODE = 0xB3
GROUP_START_CODE = 0xB8
PICTURE_START_CODE = 0x00
SEQUENCE_END_CODE = 0xB7

# dc_dct_size VLCs, ISO 11172-2 tables B.12 (luma) and B.13 (chroma).
LUMA_DC_SIZE_CODES = {
    0: "100", 1: "00", 2: "01", 3: "101", 4: "110", 5: "1110", 6: "11110",
    7: "111110", 8: "1111110", 9: "11111110", 10: "111111110", 11: "111111111",
}
CHROMA_DC_SIZE_CODES = {
    0: "00", 1: "01", 2: "10", 3: "110", 4: "1110", 5: "11110", 6: "111110",
    7: "1111110", 8: "11111110", 9: "111111110", 10: "1111111110",
    11: "1111111111",
}

MACROBLOCK_ADDRESS_INCREMENT_ONE = "1"  # table B.1: increment 1
INTRA_MACROBLOCK_TYPE = "1"             # table B.2, I picture: intra, no DQ
END_OF_BLOCK = "10"                     # table B.14: no first coefficient


class _BitWriter:
    """Collect bits MSB first; byte-align with zero padding (11172-2 2.4.2.2)."""

    def __init__(self):
        self._bytes = bytearray()
        self._cur = 0
        self._used = 0

    def write(self, value, width):
        """Write the low ``width`` bits of a non-negative ``value``."""
        if width < 0 or value < 0 or value >> width:
            raise ValueError("field does not fit: %d in %d bits" % (value, width))
        for shift in range(width - 1, -1, -1):
            self._cur = (self._cur << 1) | ((value >> shift) & 1)
            self._used += 1
            if self._used == 8:
                self._bytes.append(self._cur)
                self._cur = 0
                self._used = 0

    def write_code(self, code):
        """Write a VLC given as a ``"0"``/``"1"`` string."""
        self.write(int(code, 2), len(code))

    def payload(self):
        """The written bits, zero-padded to a byte boundary."""
        padding = bytearray(self._bytes)
        if self._used:
            padding.append(self._cur << (8 - self._used))
        return bytes(padding)


def luma_dc(mb_x, mb_y, block, frame):
    """Luma DC sample of macroblock (mb_x, mb_y), block 0..3, frame 0..2."""
    return 16 + (13 * mb_x + 47 * mb_y + 29 * block + 71 * frame) % 200


def chroma_dc(mb_x, mb_y, plane, frame):
    """Chroma DC sample of macroblock (mb_x, mb_y); plane 0 is Cb, 1 is Cr."""
    return 16 + (53 * mb_x + 19 * mb_y + 97 * plane + 89 * frame) % 200


def _dc_difference(difference, codes):
    """VLC-code one dc_dct_difference: (size code, extra bits, bit width)."""
    if difference == 0:
        return codes[0], 0, 0
    size = abs(difference).bit_length()
    if size > 11:
        raise ValueError("dc_dct_difference %d exceeds the VLC tables" % difference)
    value = difference if difference > 0 else difference + (1 << size) - 1
    return codes[size], value, size


def _write_block(writer, target_dc, predictor, codes):
    """Write one DC-only block (DC difference then EOB); return the predictor."""
    if not 0 <= target_dc <= 255:
        raise ValueError("DC sample %d is outside the 8-bit sample range" % target_dc)
    code, value, width = _dc_difference(target_dc - predictor, codes)
    writer.write_code(code)
    writer.write(value, width)
    writer.write_code(END_OF_BLOCK)
    return target_dc


def _sequence_header_payload():
    writer = _BitWriter()
    writer.write(WIDTH, 12)
    writer.write(HEIGHT, 12)
    writer.write(1, 4)             # aspect_ratio_information: square samples
    writer.write(FRAME_RATE_CODE, 4)
    writer.write(0x3FFFF, 18)      # bit_rate: variable
    writer.write(1, 1)             # marker_bit
    writer.write(20, 10)           # vbv_buffer_size_value
    writer.write(0, 1)             # constrained_parameters_flag
    writer.write(0, 1)             # load_intra_quantiser_matrix
    writer.write(0, 1)             # load_non_intra_quantiser_matrix
    return writer.payload()


def _gop_header_payload(frame):
    writer = _BitWriter()
    seconds, pictures = divmod(frame, 25)
    writer.write(0, 1)             # drop_frame_flag
    writer.write(0, 5)             # time_code hours
    writer.write(0, 6)             # time_code minutes
    writer.write(1, 1)             # marker_bit
    writer.write(seconds, 6)
    writer.write(pictures, 6)
    writer.write(1, 1)             # closed_gop: every picture is intra
    writer.write(0, 1)             # broken_link
    return writer.payload()


def _picture_header_payload():
    writer = _BitWriter()
    writer.write(0, 10)            # temporal_reference
    writer.write(1, 3)             # picture_coding_type: I
    writer.write(0xFFFF, 16)       # vbv_delay: variable
    writer.write(0, 1)             # extra_bit_picture
    return writer.payload()


def _slice_payload(mb_y, frame):
    """One slice: its header fields and a row of DC-only intra macroblocks."""
    writer = _BitWriter()
    writer.write(QUANTISER_SCALE_CODE, 5)
    writer.write(0, 1)             # extra_bit_slice
    mb_width = (WIDTH + 15) // 16
    pred_y = pred_cb = pred_cr = 128  # DC predictors reset at every slice
    for mb_x in range(mb_width):
        writer.write_code(MACROBLOCK_ADDRESS_INCREMENT_ONE)
        writer.write_code(INTRA_MACROBLOCK_TYPE)
        for block in range(4):
            pred_y = _write_block(
                writer, luma_dc(mb_x, mb_y, block, frame), pred_y,
                LUMA_DC_SIZE_CODES,
            )
        pred_cb = _write_block(
            writer, chroma_dc(mb_x, mb_y, 0, frame), pred_cb,
            CHROMA_DC_SIZE_CODES,
        )
        pred_cr = _write_block(
            writer, chroma_dc(mb_x, mb_y, 1, frame), pred_cr,
            CHROMA_DC_SIZE_CODES,
        )
    return writer.payload()


def _unit(code, payload):
    """One byte-aligned start-code unit; a payload may not emulate a prefix."""
    if b"\x00\x00\x01" in payload:
        raise ValueError("payload of unit 0x%02X emulates a start code" % code)
    return b"\x00\x00\x01" + bytes([code]) + payload


def build_stream():
    """Return the complete deterministic DC-only intra elementary stream."""
    stream = bytearray(_unit(SEQUENCE_HEADER_CODE, _sequence_header_payload()))
    mb_height = (HEIGHT + 15) // 16
    for frame in range(FRAMES):
        stream.extend(_unit(GROUP_START_CODE, _gop_header_payload(frame)))
        stream.extend(_unit(PICTURE_START_CODE, _picture_header_payload()))
        for mb_y in range(mb_height):
            stream.extend(_unit(mb_y + 1, _slice_payload(mb_y, frame)))
    stream.extend(_unit(SEQUENCE_END_CODE, b""))
    return bytes(stream)


def main(argv):
    path = argv[0] if argv else "01_intra_44x36_q2.m1v"
    if len(argv) > 1:
        raise SystemExit("usage: make_dconly_intra.py [OUTPUT.m1v]")
    with open(path, "wb") as handle:
        handle.write(build_stream())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
