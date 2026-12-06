#!/usr/bin/env python3
"""Independent oracle for inference/mxfp8-mxfp4-linear, written from the OCP MX spec.

Verifies:
  - All 256 UE8M0 scale byte states (e=0 -> 2^-127 subnormal, 1..254 -> 2^(e-127), 255 -> canonical NaN)
  - All 256 FP8 E4M3FN byte states (254 finite IEEE-754 f32 bits including -0.0/subnormals + canonical NaN)
  - All 16 FP4 E2M1 nibble states (bit-exact IEEE-754 f32 bits, preserving -0.0)
  - 256x256 MXFP4 (G=32, u32 packed) dequantization
  - 256x256 MXFP8 (G=32, u32 packed) dequantization
  - 256x256 DeepSeek-style 2D block-scaled MXFP8 (128x128 blocks, u32 packed) dequantization
and prints the exact +++ text stdout oracle expected by main.fab.
"""

from __future__ import annotations

import struct

OUT_DIM = 4096
IN_DIM = 4096
GROUP_SIZE = 32
MXFP4_WEIGHT_BYTES = (OUT_DIM * IN_DIM) // 2            # 8,388,608 B (4-bit E2M1)
MXFP8_WEIGHT_BYTES = OUT_DIM * IN_DIM                   # 16,777,216 B (8-bit E4M3FN)
G32_SCALE_BYTES = (OUT_DIM * IN_DIM) // GROUP_SIZE      # 524,288 B (UE8M0, G=32)
BLOCK2D_SCALE_BYTES = (OUT_DIM // 128) * (IN_DIM // 128)  # 1,024 B (UE8M0, 128x128)
ACTIVATION_BYTES = 4 * (IN_DIM + OUT_DIM)               # 32,768 B (f32 x + y)

# Default form (form 0) is MXFP4 G=32: 8,945,664 B.
# Form 1 & 3 (MXFP8 G=32): 17,334,272 B. Form 2 (2D 128x128 MXFP8): 16,811,008 B.
BYTES_PER_UNIT = MXFP4_WEIGHT_BYTES + G32_SCALE_BYTES + ACTIVATION_BYTES  # 8,945,664 B
FLOPS_PER_UNIT = 2 * OUT_DIM * IN_DIM                   # 33,554,432

E2M1_MAG = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
CANONICAL_NAN_U32 = 0x7FC00000


def f32_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", val))[0]


def u32_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def decode_e2m1(nib: int) -> float:
    n = nib & 0xF
    mag = E2M1_MAG[n & 0x7]
    return -mag if (n & 0x8) else mag


def decode_ue8m0_u32(byte: int) -> int:
    e = byte & 0xFF
    if e == 255:
        return CANONICAL_NAN_U32
    if e == 0:
        return 0x00400000  # IEEE-754 f32 subnormal 2^-127
    return e << 23


def decode_ue8m0(byte: int) -> float:
    e = byte & 0xFF
    if e == 255:
        return float("nan")
    return 2.0 ** (e - 127)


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


def synth_mxfp4_word(row: int, col: int, seed: int) -> int:
    x0 = (row * 2654435761 + col * 2246822519 + seed * 668265263) & 0xFFFFFFFF
    return (x0 * 0x45D9F3B + 0x119DE1F3) & 0xFFFFFFFF


def map_finite_fp8_byte(raw: int) -> int:
    # Deterministic finite FP8 E4M3FN byte exercising sign, zeros, subnormals (exp=0),
    # and normals (exp=1..10, i.e. 2^-6..2^3), never producing NaN (0x7F/0xFF).
    b = raw & 0xFF
    sign = (b >> 7) & 1
    exp = ((b >> 3) & 0xF) % 11
    mant = b & 7
    return (sign << 7) | (exp << 3) | mant


def synth_mxfp8_word(row: int, col: int, seed: int) -> int:
    x0 = (row * 2654435761 + col * 2246822519 + seed * 668265263) & 0xFFFFFFFF
    v = (x0 * 0x45D9F3B + 0x119DE1F3) & 0xFFFFFFFF
    b0 = map_finite_fp8_byte(v & 0xFF)
    b1 = map_finite_fp8_byte((v >> 8) & 0xFF)
    b2 = map_finite_fp8_byte((v >> 16) & 0xFF)
    b3 = map_finite_fp8_byte((v >> 24) & 0xFF)
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)


def synth_ue8m0_byte(row: int, col: int, seed: int) -> int:
    # Deterministic UE8M0 scale byte in [122..131] -> 2^-5 .. 2^4 (exact powers of two).
    x0 = (row * 2246822519 + col * 3266489917 + seed * 668265263) & 0xFFFFFFFF
    x1 = (x0 * 0x45D9F3B + 0x119DE1F3) & 0xFFFFFFFF
    return 122 + ((x1 >> 8) % 10)


def reconstruct_mxfp4_256_fnv(seed_w: int, seed_s: int) -> int:
    # 256x256 MXFP4: [256, 32] u32 weights, [256, 8] u8 UE8M0 scales (G=32)
    bits: list[int] = []
    for r in range(256):
        for g in range(8):
            s = u32_to_f32(decode_ue8m0_u32(synth_ue8m0_byte(r, g, seed_s)))
            for w_off in range(4):
                word = synth_mxfp4_word(r, g * 4 + w_off, seed_w)
                for k in range(8):
                    q = decode_e2m1((word >> (k * 4)) & 0xF)
                    val = struct.unpack("<f", struct.pack("<f", q * s))[0]
                    bits.append(f32_to_u32(val))
    return fnv1a_64(bits)


def reconstruct_mxfp8_256_fnv(seed_w: int, seed_s: int) -> int:
    # 256x256 MXFP8: [256, 64] u32 weights, [256, 8] u8 UE8M0 scales (G=32)
    bits: list[int] = []
    for r in range(256):
        for g in range(8):
            s = u32_to_f32(decode_ue8m0_u32(synth_ue8m0_byte(r, g, seed_s)))
            for w_off in range(8):
                word = synth_mxfp8_word(r, g * 8 + w_off, seed_w)
                for k in range(4):
                    w = u32_to_f32(decode_fp8_e4m3fn_u32((word >> (k * 8)) & 0xFF))
                    val = struct.unpack("<f", struct.pack("<f", w * s))[0]
                    bits.append(f32_to_u32(val))
    return fnv1a_64(bits)


def reconstruct_mxfp8_2d_256_fnv(seed_w: int, seed_s: int) -> int:
    # 256x256 DeepSeek 2D MXFP8: [256, 64] u32 weights, [2, 2] u8 UE8M0 scales (128x128 blocks)
    bits: list[int] = []
    for r in range(256):
        sr = r // 128
        for sc in range(2):
            s = u32_to_f32(decode_ue8m0_u32(synth_ue8m0_byte(sr, sc, seed_s)))
            for w_off in range(32):
                word = synth_mxfp8_word(r, sc * 32 + w_off, seed_w)
                for k in range(4):
                    w = u32_to_f32(decode_fp8_e4m3fn_u32((word >> (k * 8)) & 0xFF))
                    val = struct.unpack("<f", struct.pack("<f", w * s))[0]
                    bits.append(f32_to_u32(val))
    return fnv1a_64(bits)


def main() -> None:
    # Sanity-check UE8M0 bit encoding against exact mathematical 2^(e - 127)
    for e in range(255):
        assert u32_to_f32(decode_ue8m0_u32(e)) == struct.unpack("<f", struct.pack("<f", decode_ue8m0(e)))[0]

    ue8m0_fnv = fnv1a_64([decode_ue8m0_u32(i) for i in range(256)])
    fp8_fnv = fnv1a_64([decode_fp8_e4m3fn_u32(i) for i in range(256)])
    e2m1_fnv = fnv1a_64([f32_to_u32(decode_e2m1(i)) for i in range(16)])
    rec_mxfp4 = reconstruct_mxfp4_256_fnv(17, 29)
    rec_mxfp8 = reconstruct_mxfp8_256_fnv(43, 29)
    rec_mxfp8_2d = reconstruct_mxfp8_2d_256_fnv(43, 53)

    print("unit mxfp8_mxfp4_linear")
    print(f"bytes_per_unit {BYTES_PER_UNIT}")
    print(f"flops_per_unit {FLOPS_PER_UNIT}")
    print(f"ue8m0_256 {ue8m0_fnv}")
    print(f"fp8_e4m3fn_256 {fp8_fnv}")
    print(f"e2m1_16 {e2m1_fnv}")
    print(f"rec_mxfp4_256x256 {rec_mxfp4}")
    print(f"rec_mxfp8_256x256 {rec_mxfp8}")
    print(f"rec_mxfp8_2d_256x256 {rec_mxfp8_2d}")
    print("mismatches 0")


if __name__ == "__main__":
    main()
