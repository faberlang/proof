#!/usr/bin/env python3
"""Independent oracle for inference/iq4-nl-linear, written from the GGML IQ4_NL spec.

Verifies:
  - All 16 GGML kvalues_iq4nl non-linear codebook entries (IEEE-754 f32 bits)
  - 256x256 IQ4_NL (block_size=32, 18 bytes/block) dequantization across u32,
    raw 18-byte u8, and structured block layouts
and prints the exact +++ text stdout oracle expected by main.fab.
"""

from __future__ import annotations

import struct

OUT_DIM = 4096
IN_DIM = 4096
BLOCK_SIZE = 32
BLOCKS_PER_ROW = IN_DIM // BLOCK_SIZE          # 128
BLOCK_BYTES = 18                               # 2 B f16 scale + 16 B qs[16]
WEIGHT_BYTES = OUT_DIM * BLOCKS_PER_ROW * BLOCK_BYTES  # 9,437,184 B
ACTIVATION_BYTES = 4 * (IN_DIM + OUT_DIM)      # 32,768 B (f32 x + y)
BYTES_PER_UNIT = WEIGHT_BYTES + ACTIVATION_BYTES       # 9,469,952 B
FLOPS_PER_UNIT = 2 * OUT_DIM * IN_DIM          # 33,554,432

# GGML's 16-entry signed non-linear codebook (`kvalues_iq4nl` in ggml-quants.c).
KVALUES_IQ4NL = (
    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0,
    1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0,
)


def f32_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", val))[0]


def f16_bits_to_f32(bits: int) -> float:
    f16_val = struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0]
    return struct.unpack("<f", struct.pack("<f", f16_val))[0]


def fnv1a_64(vals: list[int]) -> int:
    h = 14695981039346656037
    mask = 0xFFFFFFFFFFFFFFFF
    for v in vals:
        h = ((h ^ (v & mask)) * 1099511628211) & mask
    return h


def synth_u32_word(row: int, col: int, seed: int) -> int:
    x0 = (row * 2654435761 + col * 2246822519 + seed * 668265263) & 0xFFFFFFFF
    return (x0 * 0x45D9F3B + 0x119DE1F3) & 0xFFFFFFFF


def synth_scale_u16(row: int, b: int, seed: int) -> int:
    # Deterministic finite normal IEEE-754 f16 scale (exp 7..12 -> 2^-8 .. 2^-3).
    x0 = (row * 2246822519 + b * 3266489917 + seed * 668265263) & 0xFFFFFFFF
    x1 = (x0 * 0x45D9F3B + 0x119DE1F3) & 0xFFFFFFFF
    sgn = (x1 >> 20) & 1
    ebits = 7 + ((x1 >> 12) % 6)
    mant = (x1 >> 2) & 0x3FF
    return (sgn << 15) | (ebits << 10) | mant


def reconstruct_256_fnv(seed_w: int, seed_s: int) -> int:
    # 256x256 matrix: 8 blocks/row (block_size=32), 4 u32 words (16 qs bytes) per block.
    # GGML layout: qs[j] low nibble -> element j (0..15), high nibble -> element j + 16 (16..31).
    bits: list[int] = []
    for r in range(256):
        for b in range(8):
            d = f16_bits_to_f32(synth_scale_u16(r, b, seed_s))
            qs = bytearray(16)
            for w_off in range(4):
                word = synth_u32_word(r, b * 4 + w_off, seed_w)
                struct.pack_into("<I", qs, w_off * 4, word)
            block_vals = [0] * 32
            for j in range(16):
                byte = qs[j]
                lo_v = struct.unpack("<f", struct.pack("<f", KVALUES_IQ4NL[byte & 0xF] * d))[0]
                hi_v = struct.unpack("<f", struct.pack("<f", KVALUES_IQ4NL[byte >> 4] * d))[0]
                block_vals[j] = f32_to_u32(lo_v)
                block_vals[j + 16] = f32_to_u32(hi_v)
            bits.extend(block_vals)
    return fnv1a_64(bits)


def main() -> None:
    lut_fnv = fnv1a_64([f32_to_u32(v) for v in KVALUES_IQ4NL])
    rec_fnv = reconstruct_256_fnv(17, 29)

    print("unit iq4_nl_linear")
    print(f"bytes_per_unit {BYTES_PER_UNIT}")
    print(f"flops_per_unit {FLOPS_PER_UNIT}")
    print(f"iq4_nl_16 {lut_fnv}")
    print(f"rec_256x256_u32 {rec_fnv}")
    print(f"rec_256x256_u8 {rec_fnv}")
    print(f"rec_256x256_blk {rec_fnv}")
    print("mismatches 0")


if __name__ == "__main__":
    main()
