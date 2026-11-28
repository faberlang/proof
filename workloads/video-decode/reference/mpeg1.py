#!/usr/bin/env python3
"""MPEG-1 video elementary-stream parser and DC-only intra reference decoder.

The decoder intentionally supports only the small MPEG-1 subset used by the
DC-only intra tests. It rejects AC coefficients, non-intra macroblocks, and
P/B pictures explicitly instead of producing a plausible but incomplete frame.
MPEG-1 start codes are byte aligned; there is no JPEG FF 00 byte-stuffing rule.
"""

from dataclasses import dataclass, field
from fractions import Fraction
import hashlib

import mpeg1_idct


class Mpeg1Error(Exception):
    """Malformed or unsupported MPEG-1 input."""


@dataclass(frozen=True)
class StartCode:
    code: int
    offset: int


@dataclass(frozen=True)
class SequenceHeader:
    horizontal_size: int
    vertical_size: int
    aspect_ratio_information: int
    frame_rate_code: int
    frame_rate: Fraction
    bit_rate_value: int
    vbv_buffer_size_value: int
    constrained_parameters_flag: int
    intra_quantiser_matrix: object
    non_intra_quantiser_matrix: object

    @property
    def width(self):
        return self.horizontal_size

    @property
    def height(self):
        return self.vertical_size


@dataclass(frozen=True)
class GroupOfPicturesHeader:
    drop_frame_flag: int
    hours: int
    minutes: int
    seconds: int
    pictures: int
    closed_gop: int
    broken_link: int


@dataclass(frozen=True)
class PictureHeader:
    temporal_reference: int
    picture_coding_type: int
    vbv_delay: int
    full_pel_forward_vector: object
    forward_f_code: object
    full_pel_backward_vector: object
    backward_f_code: object
    extra_information_picture: tuple

    @property
    def picture_type(self):
        return {1: "I", 2: "P", 3: "B"}[self.picture_coding_type]


_FRAME_RATES = {
    1: Fraction(24000, 1001),
    2: Fraction(24, 1),
    3: Fraction(25, 1),
    4: Fraction(30000, 1001),
    5: Fraction(30, 1),
    6: Fraction(50, 1),
    7: Fraction(60000, 1001),
    8: Fraction(60, 1),
}


class BitReader:
    """Read unstuffed MPEG bits MSB first and scan byte-aligned start codes.

    ``pos`` is the next byte to load. ``cnt`` is the number of unread bits in
    ``cur``. In particular, an input byte 0xFF is just eight data bits; neither
    stuffing nor JPEG-style marker interpretation is performed.
    """

    def __init__(self, data, pos=0):
        self.data = bytes(data)
        if pos < 0 or pos > len(self.data):
            raise Mpeg1Error("bit-reader position is outside the input")
        self.pos = pos
        self.cur = 0
        self.cnt = 0

    def _fill(self):
        if self.pos >= len(self.data):
            raise Mpeg1Error("MPEG-1 bitstream ended while reading a header")
        self.cur = self.data[self.pos]
        self.pos += 1
        self.cnt = 8

    def read_bit(self):
        if self.cnt == 0:
            self._fill()
        self.cnt -= 1
        return (self.cur >> self.cnt) & 1

    def read_bits(self, n):
        if n < 0:
            raise Mpeg1Error("cannot read a negative number of bits")
        value = 0
        for _ in range(n):
            value = (value << 1) | self.read_bit()
        return value

    def byte_align(self):
        """Discard any unread bits in the current byte, returning their count."""
        discarded = self.cnt
        self.cnt = 0
        return discarded

    def next_start_code(self):
        """Align, find ``00 00 01 xx``, consume it, and return its code and offset."""
        self.byte_align()
        prefix = b"\x00\x00\x01"
        offset = self.data.find(prefix, self.pos)
        if offset < 0:
            raise Mpeg1Error("no MPEG-1 start code found")
        code_offset = offset + len(prefix)
        if code_offset >= len(self.data):
            raise Mpeg1Error("truncated MPEG-1 start code at byte %d" % offset)
        code = self.data[code_offset]
        self.pos = code_offset + 1
        return StartCode(code, offset)


def parse_sequence_header(br):
    """Parse sequence_header() from a reader positioned after start code 0xB3."""
    width = br.read_bits(12)
    height = br.read_bits(12)
    aspect_ratio = br.read_bits(4)
    rate_code = br.read_bits(4)
    bit_rate = br.read_bits(18)
    if br.read_bit() != 1:
        raise Mpeg1Error("sequence header marker_bit is not 1")
    vbv_size = br.read_bits(10)
    constrained = br.read_bit()
    load_intra = br.read_bit()
    intra = tuple(br.read_bits(8) for _ in range(64)) if load_intra else None
    load_non_intra = br.read_bit()
    non_intra = tuple(br.read_bits(8) for _ in range(64)) if load_non_intra else None
    if rate_code not in _FRAME_RATES:
        raise Mpeg1Error("reserved MPEG-1 frame_rate_code %d" % rate_code)
    if width == 0 or height == 0:
        raise Mpeg1Error("sequence dimensions must be non-zero")
    return SequenceHeader(
        width, height, aspect_ratio, rate_code, _FRAME_RATES[rate_code], bit_rate,
        vbv_size, constrained, intra, non_intra,
    )


def parse_gop_header(br):
    """Parse group_of_pictures_header() after start code 0xB8."""
    drop_frame = br.read_bit()
    hours = br.read_bits(5)
    minutes = br.read_bits(6)
    if br.read_bit() != 1:
        raise Mpeg1Error("GOP time_code marker_bit is not 1")
    seconds = br.read_bits(6)
    pictures = br.read_bits(6)
    closed_gop = br.read_bit()
    broken_link = br.read_bit()
    return GroupOfPicturesHeader(
        drop_frame, hours, minutes, seconds, pictures, closed_gop, broken_link,
    )


def _read_f_code(br, direction):
    full_pel = br.read_bit()
    f_code = br.read_bits(3)
    if f_code == 0:
        raise Mpeg1Error("%s f_code must be non-zero" % direction)
    return full_pel, f_code


def parse_picture_header(br):
    """Parse picture_header() after start code 0x00 (not its slice payload)."""
    temporal_reference = br.read_bits(10)
    picture_coding_type = br.read_bits(3)
    if picture_coding_type not in (1, 2, 3):
        raise Mpeg1Error("reserved MPEG-1 picture_coding_type %d" % picture_coding_type)
    vbv_delay = br.read_bits(16)

    full_forward = forward_f = full_backward = backward_f = None
    if picture_coding_type in (2, 3):
        full_forward, forward_f = _read_f_code(br, "forward")
    if picture_coding_type == 3:
        full_backward, backward_f = _read_f_code(br, "backward")

    extra = []
    while br.read_bit():
        extra.append(br.read_bits(8))
    return PictureHeader(
        temporal_reference, picture_coding_type, vbv_delay,
        full_forward, forward_f, full_backward, backward_f, tuple(extra),
    )


def parse_header(br, start_code):
    """Dispatch a sequence, GOP, or picture header identified by ``start_code``.

    A slice cannot be parsed in isolation: decoding it also requires the active
    sequence dimensions and picture's macroblock state, so callers use
    :func:`decode_slice` or :func:`decode` for slice payloads.
    """
    code = start_code.code if isinstance(start_code, StartCode) else start_code
    if code == 0xB3:
        return parse_sequence_header(br)
    if code == 0xB8:
        return parse_gop_header(br)
    if code == 0x00:
        return parse_picture_header(br)
    if 0x01 <= code <= 0xAF:
        raise Mpeg1Error(
            "MPEG-1 slice decoding requires active sequence and picture context"
        )
    raise Mpeg1Error("unsupported MPEG-1 start code 0x%02X" % code)


@dataclass(frozen=True)
class DecodedFrame:
    """One cropped planar 4:2:0 frame in MPEG-1 Y, Cb, Cr byte order."""

    width: int
    height: int
    data: bytes
    pixel_format: str = "yuv420p"

    @property
    def size(self):
        return len(self.data)

    @property
    def md5(self):
        return hashlib.md5(self.data).hexdigest()


@dataclass
class _PictureBuffer:
    sequence: SequenceHeader
    y: bytearray
    cb: bytearray
    cr: bytearray
    slices: set = field(default_factory=set)


def _new_picture_buffer(sequence):
    width, height = sequence.width, sequence.height
    return _PictureBuffer(
        sequence,
        bytearray(width * height),
        bytearray(((width + 1) // 2) * ((height + 1) // 2)),
        bytearray(((width + 1) // 2) * ((height + 1) // 2)),
    )


def _write_block(plane, plane_width, plane_height, x0, y0, pixels):
    for y, row in enumerate(pixels):
        py = y0 + y
        if py >= plane_height:
            break
        row_start = py * plane_width
        for x, value in enumerate(row):
            px = x0 + x
            if px >= plane_width:
                break
            plane[row_start + px] = value


_DC_LUMA_CODES = {
    "100": 0, "00": 1, "01": 2, "101": 3, "110": 4,
    "1110": 5, "11110": 6, "111110": 7, "1111110": 8,
    "11111110": 9, "111111110": 10, "111111111": 11,
}
_DC_CHROMA_CODES = {
    "00": 0, "01": 1, "10": 2, "110": 3, "1110": 4,
    "11110": 5, "111110": 6, "1111110": 7, "11111110": 8,
    "111111110": 9, "1111111110": 10, "1111111111": 11,
}


def _read_vlc(br, codes, description, max_length=12):
    bits = ""
    for _ in range(max_length):
        bits += str(br.read_bit())
        value = codes.get(bits)
        if value is not None:
            return value
        if not any(code.startswith(bits) for code in codes):
            raise Mpeg1Error("invalid MPEG-1 %s VLC" % description)
    raise Mpeg1Error("overlong MPEG-1 %s VLC" % description)


def _read_dc_difference(br, chroma):
    size = _read_vlc(
        br, _DC_CHROMA_CODES if chroma else _DC_LUMA_CODES,
        "chroma DC size" if chroma else "luma DC size",
    )
    if size == 0:
        return 0
    value = br.read_bits(size)
    if value < (1 << (size - 1)):
        value -= (1 << size) - 1
    return value


_MACROBLOCK_ADDRESS_CODES = {
    "1": 1, "011": 2, "010": 3, "0011": 4, "0010": 5,
    "00011": 6, "00010": 7, "0000111": 8, "0000110": 9,
    "00001011": 10, "00001010": 11, "00001001": 12,
    "00001000": 13, "00000111": 14, "00000110": 15,
    "0000010111": 16, "0000010110": 17, "0000010101": 18,
    "0000010100": 19, "0000010011": 20, "0000010010": 21,
    "00000100011": 22, "00000100010": 23, "00000100001": 24,
    "00000100000": 25, "00000011111": 26, "00000011110": 27,
    "00000011101": 28, "00000011100": 29, "00000011011": 30,
    "00000011010": 31, "00000011001": 32, "00000011000": 33,
}
_MACROBLOCK_ESCAPE = "00000001000"
_MACROBLOCK_STUFFING = "00000001111"
_MACROBLOCK_ADDRESS_VLCS = tuple(_MACROBLOCK_ADDRESS_CODES) + (
    _MACROBLOCK_ESCAPE, _MACROBLOCK_STUFFING,
)


def _read_macroblock_address_increment(br):
    increment = 0
    while True:
        bits = ""
        for _ in range(11):
            bits += str(br.read_bit())
            if bits == _MACROBLOCK_ESCAPE:
                increment += 33
                break
            if bits == _MACROBLOCK_STUFFING:
                break
            value = _MACROBLOCK_ADDRESS_CODES.get(bits)
            if value is not None:
                return increment + value
            if not any(code.startswith(bits) for code in _MACROBLOCK_ADDRESS_VLCS):
                raise Mpeg1Error("invalid MPEG-1 macroblock_address_increment VLC")
        else:
            raise Mpeg1Error("overlong MPEG-1 macroblock_address_increment VLC")
        if bits == _MACROBLOCK_STUFFING:
            continue
        if bits == _MACROBLOCK_ESCAPE:
            continue
        raise Mpeg1Error("invalid MPEG-1 macroblock_address_increment VLC")


def decode_slice(br, start_code, sequence, picture):
    """Decode one DC-only 4:2:0 intra slice into its picture buffer.

    ``start_code`` is the slice's vertical-position code (or ``StartCode``).
    Macroblock skips and all AC/inter payloads are refused: this subset accepts
    contiguous intra macroblocks with EOB immediately after each DC.
    """
    code = start_code.code if isinstance(start_code, StartCode) else start_code
    if not 0x01 <= code <= 0xAF:
        raise Mpeg1Error("invalid MPEG-1 slice start code 0x%02X" % code)
    row = code - 1
    mb_width = (sequence.width + 15) // 16
    mb_height = (sequence.height + 15) // 16
    if row >= mb_height:
        raise Mpeg1Error("MPEG-1 slice row is outside the picture")
    if row in picture.slices:
        raise Mpeg1Error("duplicate MPEG-1 slice row %d" % (row + 1))

    quantiser_scale = br.read_bits(5)
    if quantiser_scale == 0:
        raise Mpeg1Error("MPEG-1 slice quantiser_scale_code must be non-zero")
    while br.read_bit():
        br.read_bits(8)  # extra_information_slice

    pred_y = pred_cb = pred_cr = 128  # reset at each slice, per MPEG-1
    for expected_x in range(mb_width):
        increment = _read_macroblock_address_increment(br)
        if increment != 1:
            raise Mpeg1Error(
                "unsupported skipped MPEG-1 macroblock in DC-only intra slice"
            )
        macroblock_type = br.read_bit()
        if macroblock_type == 0:
            if br.read_bit() != 1:
                raise Mpeg1Error(
                    "unsupported MPEG-1 non-intra/inter macroblock type"
                )
            quantiser_scale = br.read_bits(5)
            if quantiser_scale == 0:
                raise Mpeg1Error("MPEG-1 macroblock quantiser_scale_code must be non-zero")

        mb_x, mb_y = expected_x, row
        for block_index in range(6):
            chroma = block_index >= 4
            difference = _read_dc_difference(br, chroma)
            if block_index < 4:
                pred_y += difference
                dc = pred_y
                plane, plane_width, plane_height = picture.y, sequence.width, sequence.height
                x0 = mb_x * 16 + (block_index % 2) * 8
                y0 = mb_y * 16 + (block_index // 2) * 8
            elif block_index == 4:
                pred_cb += difference
                dc = pred_cb
                plane = picture.cb
                plane_width = (sequence.width + 1) // 2
                plane_height = (sequence.height + 1) // 2
                x0, y0 = mb_x * 8, mb_y * 8
            else:
                pred_cr += difference
                dc = pred_cr
                plane = picture.cr
                plane_width = (sequence.width + 1) // 2
                plane_height = (sequence.height + 1) // 2
                x0, y0 = mb_x * 8, mb_y * 8

            if br.read_bits(2) != 0b10:
                raise Mpeg1Error(
                    "unsupported MPEG-1 AC coefficient payload; DC-only blocks require EOB"
                )
            # The intra DC coefficient is predictor*8; the existing integer
            # reference IDCT performs the same clipping and rounding as FFmpeg.
            coefficients = [0] * 64
            coefficients[0] = dc
            quant_matrix = sequence.intra_quantiser_matrix
            if quant_matrix is not None:
                quant_matrix = mpeg1_idct.quantiser_matrix_from_zigzag(quant_matrix)
            block = mpeg1_idct.dequantize_block(
                coefficients, quantiser_scale, intra=True,
                quantiser_matrix=quant_matrix,
            )
            _write_block(plane, plane_width, plane_height, x0, y0, mpeg1_idct.simple_idct(block))

    picture.slices.add(row)
    unread = br.cur & ((1 << br.cnt) - 1) if br.cnt else 0
    if unread or any(br.data[br.pos:]):
        raise Mpeg1Error("non-zero trailing bits after MPEG-1 slice macroblocks")


def _finish_picture(picture):
    if picture is None:
        return None
    mb_height = (picture.sequence.height + 15) // 16
    missing = sorted(set(range(mb_height)) - picture.slices)
    if missing:
        raise Mpeg1Error(
            "incomplete MPEG-1 intra picture; missing slice row(s) %s"
            % ", ".join(str(row + 1) for row in missing)
        )
    return DecodedFrame(
        picture.sequence.width, picture.sequence.height,
        bytes(picture.y + picture.cb + picture.cr),
    )


def _start_code_units(data):
    data = bytes(data)
    units = []
    offset = 0
    while True:
        prefix = data.find(b"\x00\x00\x01", offset)
        if prefix < 0:
            break
        code_offset = prefix + 3
        if code_offset >= len(data):
            raise Mpeg1Error("truncated MPEG-1 start code at byte %d" % prefix)
        units.append((data[code_offset], prefix, code_offset + 1))
        offset = code_offset + 1
    if not units:
        raise Mpeg1Error("no MPEG-1 start code found")
    if data[:units[0][1]].strip(b"\x00"):
        raise Mpeg1Error("unexpected bytes before first MPEG-1 start code")
    result = []
    for index, (code, start, payload_start) in enumerate(units):
        end = units[index + 1][1] if index + 1 < len(units) else len(data)
        result.append((code, start, data[payload_start:end]))
    return result


def decode(data):
    """Decode an MPEG-1 elementary stream to cropped ``yuv420p`` frames.

    This first vertical slice accepts I pictures whose macroblocks are intra
    and whose six 4:2:0 blocks contain only a DC coefficient followed by EOB.
    AC coefficients and P/B/inter data are rejected with :class:`Mpeg1Error`.
    """
    sequence = None
    picture_header = None
    picture = None
    frames = []
    for code, offset, payload in _start_code_units(data):
        br = BitReader(payload)
        if code == 0xB3:
            finished = _finish_picture(picture)
            if finished is not None:
                frames.append(finished)
            picture = None
            picture_header = None
            sequence = parse_sequence_header(br)
        elif code == 0xB8:
            parse_gop_header(br)
        elif code == 0x00:
            finished = _finish_picture(picture)
            if finished is not None:
                frames.append(finished)
            picture = None
            if sequence is None:
                raise Mpeg1Error("MPEG-1 picture appears before a sequence header")
            picture_header = parse_picture_header(br)
            if picture_header.picture_coding_type != 1:
                raise Mpeg1Error(
                    "unsupported MPEG-1 inter picture type %s; only intra I pictures are supported"
                    % picture_header.picture_type
                )
            picture = _new_picture_buffer(sequence)
        elif 0x01 <= code <= 0xAF:
            if sequence is None or picture is None or picture_header is None:
                raise Mpeg1Error("MPEG-1 slice appears without an active I picture")
            try:
                decode_slice(br, StartCode(code, offset), sequence, picture)
            except Mpeg1Error as error:
                raise Mpeg1Error("slice 0x%02X: %s" % (code, error)) from error
        elif code == 0xB7:
            finished = _finish_picture(picture)
            if finished is not None:
                frames.append(finished)
            picture = None
            picture_header = None
        else:
            raise Mpeg1Error("unsupported MPEG-1 start code 0x%02X" % code)

    finished = _finish_picture(picture)
    if finished is not None:
        frames.append(finished)
    if not frames:
        raise Mpeg1Error("MPEG-1 stream contains no decodable pictures")
    return frames
