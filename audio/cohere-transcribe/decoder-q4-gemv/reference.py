#!/usr/bin/env python3
"""Independent oracle for audio/cohere-transcribe/decoder-q4-gemv.

Computes IEEE-754 binary16 scales, biases, and packed 4-bit GroupAffine words
for the 256x128 verification slice (group_size=32) and prints the expected
+++ text stdout oracle for main.fab.
"""

from __future__ import annotations

import struct

OUT_DIM = 16384
IN_DIM = 1024
GROUP_SIZE = 32
WEIGHT_BYTES = (OUT_DIM * IN_DIM) // 2           # 8,388,608 B (4-bit nibbles)
META_BYTES = 2 * 2 * (OUT_DIM * IN_DIM) // GROUP_SIZE  # 2,097,152 B (f16 scales + biases)
ACT_BYTES = 4 * (IN_DIM + OUT_DIM)               # 69,632 B (f32 x + y)
BYTES_PER_UNIT = WEIGHT_BYTES + META_BYTES + ACT_BYTES  # 10,555,392 B
FLOPS_PER_UNIT = 2 * OUT_DIM * IN_DIM            # 33,554,432


def to_f16_bits(val: float) -> int:
    return struct.unpack("<H", struct.pack("<e", val))[0]


def from_f16_bits(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits))[0]


def to_f32(val: float) -> float:
    return struct.unpack("<f", struct.pack("<f", val))[0]


def rint_even(val: float) -> int:
    # Python round() uses round-half-to-even, matching IEEE rint / Faber ⌊x⌉.
    return int(round(val))


def fnv1a_64(vals: list[int]) -> int:
    h = 14695981039346656037
    mask = 0xFFFFFFFFFFFFFFFF
    for v in vals:
        h = ((h ^ (v & mask)) * 1099511628211) & mask
    return h


def synth_f16_weight(row: int, col: int, seed: int) -> float:
    v = ((row * 37 + col * 13 + seed) % 61) - 30
    return from_f16_bits(to_f16_bits(to_f32(v * 0.015625)))


def main() -> None:
    w_words: list[int] = []
    s_bits_all: list[int] = []
    b_bits_all: list[int] = []

    for r in range(256):
        row_vals = [synth_f16_weight(r, c, 17) for c in range(128)]
        for g in range(4):
            grp = row_vals[g * 32 : (g + 1) * 32]
            lo = min(grp)
            hi = max(grp)
            s_bits = to_f16_bits(to_f32(to_f32(hi - lo) / 15.0))
            b_bits = to_f16_bits(lo)
            s_bits_all.append(s_bits)
            b_bits_all.append(b_bits)
            s = from_f16_bits(s_bits)
            b = from_f16_bits(b_bits)
            inv = to_f32(1.0 / s) if s > 0.0 else 0.0
            for wi in range(4):
                word = 0
                for k in range(8):
                    v = grp[wi * 8 + k]
                    qf = min(max(to_f32(to_f32(v - b) * inv), 0.0), 15.0)
                    q = rint_even(qf)
                    word |= (q & 0xF) << (k * 4)
                w_words.append(word)

    h_w = fnv1a_64(w_words)
    h_s = fnv1a_64(s_bits_all)
    h_b = fnv1a_64(b_bits_all)

    print("unit decoder_q4_gemv")
    print(f"bytes_per_unit {BYTES_PER_UNIT}")
    print(f"flops_per_unit {FLOPS_PER_UNIT}")
    print(f"quant_256x128_u32 {h_w}")
    print(f"quant_256x128_u8 {h_w}")
    print(f"scales_256x4_f16 {h_s}")
    print(f"biases_256x4_f16 {h_b}")
    print("mismatches 0")


if __name__ == "__main__":
    main()
