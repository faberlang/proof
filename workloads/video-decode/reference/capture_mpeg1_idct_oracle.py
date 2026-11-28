#!/usr/bin/env python3
"""Capture isolated MPEG-1 IDCT blocks decoded by the pinned FFmpeg.

Example:
  python3 capture_mpeg1_idct_oracle.py \\
    --ffmpeg /absolute/path/to/ffmpeg-9.0.2 \\
    --output mpeg1_idct_ffmpeg_9.0.2.json

The generated MPEG-1 stream uses a custom intra quantiser matrix and contains
one block for each horizontal/vertical AC position and sign. Its matrix and
quantiser scale reconstruct each coded AC level to +/-7; the intra DC level is
128, which supplies the 1024 coefficient passed to simple_idct.
"""
import argparse
import json
import pathlib
import subprocess
import tempfile


HERE = pathlib.Path(__file__).resolve().parent
METADATA = HERE.parent / "golden" / "mpeg1" / "metadata.txt"
WIDTH = HEIGHT = 64
QUANTISER_SCALE = 4
QUANTISER_MATRIX = (14,) * 64
ZIGZAG = (
    0, 1, 8, 16, 9, 2, 3, 10,
    17, 24, 32, 25, 18, 11, 4, 5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
)


def _pack(fields):
    bits = "".join(format(value, "0%db" % width) for value, width in fields)
    bits += "0" * (-len(bits) % 8)
    return bytes(int(bits[index:index + 8], 2)
                 for index in range(0, len(bits), 8))


def _start_code(code, payload=b""):
    return b"\x00\x00\x01" + bytes((code,)) + payload


def _dequantized_ac_level(level):
    magnitude = abs(level) * QUANTISER_SCALE * 14 // 8
    magnitude = (magnitude - 1) | 1
    return -magnitude if level < 0 else magnitude


def _patterns():
    yield {"axis": "dc", "position": 0, "level": 0, "natural_index": None}
    for axis in ("horizontal", "vertical"):
        for position in range(1, 8):
            natural_index = position if axis == "horizontal" else position * 8
            for level in (1, -1):
                yield {
                    "axis": axis,
                    "position": position,
                    "level": level,
                    "natural_index": natural_index,
                }


def _sequence_header():
    fields = [
        (WIDTH, 12), (HEIGHT, 12), (1, 4), (3, 4), (1, 18),
        (1, 1), (20, 10), (0, 1), (1, 1),
    ]
    fields.extend((value, 8) for value in QUANTISER_MATRIX)
    fields.append((0, 1))  # no non-intra matrix
    return _pack(fields)


def _block_bits(pattern):
    # Intra DC-size zero: luma VLC 100. All DC predictors start at 128,
    # and a zero differential therefore reconstructs the DC coefficient 128.
    fields = [(0b100, 3)]
    if pattern["natural_index"] is not None:
        scan_index = ZIGZAG.index(pattern["natural_index"])
        run = scan_index - 1
        # MPEG-1 escape: escape, six-bit run, signed eight-bit level.
        fields.extend(((0b000001, 6), (run, 6), (pattern["level"] & 0xFF, 8)))
    fields.append((0b10, 2))  # end_of_block
    return fields


def _stream():
    patterns = list(_patterns())
    # Four luma blocks per macroblock, four macroblocks per row, four rows.
    # The 29 patterns occupy the first 8 macroblocks; remaining blocks are DC.
    block_patterns = patterns + [None] * (64 - len(patterns))
    stream = bytearray(_start_code(0xB3, _sequence_header()))
    picture = _pack([(0, 10), (1, 3), (0xFFFF, 16), (0, 1)])
    stream.extend(_start_code(0x00, picture))

    # Slice vertical position 1, qscale 4, no extra information. Keep all
    # macroblock syntax in this bitstream so no per-macroblock padding appears.
    slice_fields = [(QUANTISER_SCALE, 5), (0, 1)]
    for mb_index in range(16):
        fields = [(1, 1), (1, 1)]  # address increment 1, intra macroblock
        for local_block in range(4):
            pattern = block_patterns[mb_index * 4 + local_block]
            fields.extend(_block_bits(pattern or {
                "natural_index": None, "level": 0,
            }))
        # Chroma intra DC-size zero VLCs, each followed by EOB.
        for _ in range(2):
            fields.extend(((0, 2), (0b10, 2)))
        slice_fields.extend(fields)

    stream.extend(_start_code(0x01, _pack(slice_fields)))
    stream.extend(_start_code(0xB7))
    return bytes(stream), patterns


def _expected_version():
    for line in METADATA.read_text(encoding="utf-8").splitlines():
        if line.startswith("# ffmpeg version "):
            return line[2:]
    raise ValueError("metadata.txt does not name the pinned FFmpeg version")


def capture_oracle(ffmpeg):
    """Return JSON-ready block samples decoded by the verified FFmpeg binary."""
    version_result = subprocess.run(
        [ffmpeg, "-version"], check=True, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True,
    )
    version = version_result.stdout.splitlines()[0]
    expected = _expected_version()
    if version != expected:
        raise RuntimeError(
            "ffmpeg identity mismatch (got: %s; want: %s)" % (version, expected)
        )

    stream, patterns = _stream()
    with tempfile.TemporaryDirectory(prefix="mpeg1-idct-oracle-") as directory:
        input_path = pathlib.Path(directory) / "blocks.m1v"
        input_path.write_bytes(stream)
        command = [
            ffmpeg, "-hide_banner", "-nostdin", "-v", "error",
            "-flags", "+bitexact", "-idct", "simple", "-i", str(input_path),
            "-frames:v", "1", "-pix_fmt", "yuv420p", "-f", "rawvideo", "-",
        ]
        decoded = subprocess.run(
            command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        ).stdout

    y_size = WIDTH * HEIGHT
    expected_size = y_size + 2 * (WIDTH // 2) * (HEIGHT // 2)
    if len(decoded) != expected_size:
        raise RuntimeError(
            "ffmpeg returned %d bytes of raw video; expected %d" %
            (len(decoded), expected_size)
        )

    blocks = []
    for block_number, pattern in enumerate(patterns):
        mb_index, local_block = divmod(block_number, 4)
        mb_x, mb_y = mb_index % 4, mb_index // 4
        block_x = mb_x * 2 + local_block % 2
        block_y = mb_y * 2 + local_block // 2
        x0, y0 = block_x * 8, block_y * 8
        pixels = [
            [decoded[(y0 + y) * WIDTH + x0 + x] for x in range(8)]
            for y in range(8)
        ]
        coefficients = [{"index": 0, "value": 1024}]
        if pattern["natural_index"] is not None:
            coefficients.append({
                "index": pattern["natural_index"],
                "value": _dequantized_ac_level(pattern["level"]),
            })
        blocks.append({
            **pattern,
            "dequantized_coefficients": coefficients,
            "pixels": pixels,
        })

    return {
        "format": "mpeg1-simple-idct-block-oracle-v1",
        "ffmpeg_version": version,
        "decode_options": ["-flags +bitexact", "-idct simple", "-pix_fmt yuv420p"],
        "quantiser_scale": QUANTISER_SCALE,
        "intra_quantiser_matrix_scan_order": list(QUANTISER_MATRIX),
        "blocks": blocks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffmpeg", required=True, help="pinned FFmpeg executable")
    parser.add_argument("--output", required=True, type=pathlib.Path,
                        help="path for the JSON block-output fixture")
    arguments = parser.parse_args()
    fixture = capture_oracle(arguments.ffmpeg)
    arguments.output.write_text(
        json.dumps(fixture, indent=2) + "\n", encoding="utf-8",
    )
    print("captured %d MPEG-1 blocks from %s" %
          (len(fixture["blocks"]), fixture["ffmpeg_version"]))


if __name__ == "__main__":
    main()
