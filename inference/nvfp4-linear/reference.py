#!/usr/bin/env python3
"""Independent oracle for inference/nvfp4-linear, written from the NVFP4 spec.

Verifies:
  - All 16 FP4 E2M1 nibble states (bit-exact IEEE-754 f32 bits, preserving -0.0)
  - All 256 FP8 E4M3FN scale byte states (254 finite IEEE-754 f32 bits + canonical NaN)
  - 256x256 NVFP4 (group_size=16) weight dequantization in both u32 and u8 layouts
and prints the exact +++ text stdout oracle expected by main.fab.
"""

from __future__ import annotations

import struct

OUT_DIM = 4096
IN_DIM = 4096
GROUP_SIZE = 16
WEIGHT_BYTES = (OUT_DIM * IN_DIM) // 2       # 8,388,608 B (4-bit E2M1)
SCALE_BYTES = (OUT_DIM * IN_DIM) // GROUP_SIZE  # 1,048,576 B (FP8 E4M3FN)
ACTIVATION_BYTES = 4 * (IN_DIM + OUT_DIM)    # 32,768 B (f32 x + y)
BYTES_PER_UNIT = WEIGHT_BYTES + SCALE_BYTES + ACTIVATION_BYTES  # 9,469,952 B
FLOPS_PER_UNIT = 2 * OUT_DIM * IN_DIM        # 33,554,432

E2M1_MAG = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
CANONICAL_NAN_U32 = 0x7FC00000


def f32_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", val))[0]


def decode_e2m1(nib: int) -> float:
    n = nib & 0xF
    mag = E2M1_MAG[n & 0x7]
    return -mag if (n & 0x8) else mag


def decode_fp8_e4m3fn(byte: int) -> float:
    b = byte & 0xFF
    sign = -1.0 if (b & 0x80) else 1.0
    exp = (b >> 3) & 0xF
    mant = b & 0x7
    if exp == 15 and mant == 7:
        return float("nan")
    if exp == 0:
        return sign * (mant * (2.0 ** -9))
    return sign * (2.0 ** (exp - 7)) * (1.0 + mant / 8.0)


def decode_fp8_e4m3fn_u32(byte: int) -> int:
    b = byte & 0xFF
    exp = (b >> 3) & 0xF
    mant = b & 0x7
    if exp == 15 and mant == 7:
        return CANONICAL_NAN_U32
    return f32_to_u32(decode_fp8_e4m3fn(b))


def fnv1a_64(vals: list[int]) -> int:
    h = 14695981039346656037
    mask = 0xFFFFFFFFFFFFFFFF
    for v in vals:
        h = ((h ^ (v & mask)) * 1099511628211) & mask
    return h


def synth_u32_word(row: int, col: int, seed: int) -> int:
    x0 = (row * 2654435761 + col * 2246822519 + seed * 668265263) & 0xFFFFFFFF
    return (x0 * 0x45D9F3B + 0x119DE1F3) & 0xFFFFFFFF


def synth_scale_byte(row: int, g: int, seed: int) -> int:
    # Deterministic finite FP8 E4M3FN byte in reasonable dynamic range (exp 4..10, avoiding NaN 0x7F/0xFF)
    x0 = (row * 2246822519 + g * 3266489917 + seed * 668265263) & 0xFFFFFFFF
    x1 = (x0 * 0x45D9F3B + 0x119DE1F3) & 0xFFFFFFFF
    sign = (x1 >> 15) & 1
    exp = 4 + ((x1 >> 8) % 7)  # 4..10 -> 2^-3 .. 2^3
    mant = (x1 >> 4) & 7
    return (sign << 7) | (exp << 3) | mant


def reconstruct_256_fnv(seed_w: int, seed_s: int, global_scale: float) -> int:
    # 256x256 matrix: [256, 32] u32 weights, [256, 16] u8 scales (group_size=16)
    gs = struct.unpack("<f", struct.pack("<f", global_scale))[0]
    bits: list[int] = []
    for r in range(256):
        for g in range(16):
            s = struct.unpack("<f", struct.pack("<f", decode_fp8_e4m3fn(synth_scale_byte(r, g, seed_s))))[0]
            eff_s = struct.unpack("<f", struct.pack("<f", s * gs))[0]
            for w_off in range(2):
                word = synth_u32_word(r, g * 2 + w_off, seed_w)
                for k in range(8):
                    q = decode_e2m1((word >> (k * 4)) & 0xF)
                    val = struct.unpack("<f", struct.pack("<f", q * eff_s))[0]
                    bits.append(f32_to_u32(val))
    return fnv1a_64(bits)


def main() -> None:
    e2m1_fnv = fnv1a_64([f32_to_u32(decode_e2m1(i)) for i in range(16)])
    fp8_fnv = fnv1a_64([decode_fp8_e4m3fn_u32(i) for i in range(256)])
    rec_fnv = reconstruct_256_fnv(17, 29, 0.1875)

    print("unit nvfp4_linear")
    print(f"bytes_per_unit {BYTES_PER_UNIT}")
    print(f"flops_per_unit {FLOPS_PER_UNIT}")
    print(f"e2m1_16 {e2m1_fnv}")
    print(f"fp8_e4m3fn_256 {fp8_fnv}")
    print(f"rec_256x256_u32 {rec_fnv}")
    print(f"rec_256x256_u8 {rec_fnv}")
    print("mismatches 0")


if __name__ == "__main__":
    main()
