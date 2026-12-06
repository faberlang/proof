#!/usr/bin/env python3
"""Independent oracle for inference/ternary-tq-linear, written from the GGML TQ2_0 and TQ1_0 specs.

Verifies:
  - All 81 valid 4-trit TQ2_0 byte encodings (324 decoded {-1, 0, +1} f32 values)
  - All 256 TQ1_0 base-3 bytes across all 5 trit positions (1,280 decoded {-1, 0, +1} f32 values)
  - 256x256 TQ2_0 block dequantization (u32-packed and 66-byte GGML struct layouts)
  - 256x256 TQ1_0 block dequantization (u32 base-3 SWAR and 54-byte GGML struct layouts)
and prints the exact +++ text stdout oracle expected by main.fab.
"""

from __future__ import annotations

import argparse
import struct

OUT_DIM = 4096
IN_DIM = 4096
BLOCK_SIZE = 256
BLOCKS_PER_ROW = IN_DIM // BLOCK_SIZE          # 16
TOTAL_BLOCKS = OUT_DIM * BLOCKS_PER_ROW        # 65,536

TQ2_0_BYTES = 66                               # 64 B qs + 2 B f16 scale d
TQ1_0_BYTES = 54                               # 48 B qs + 4 B qh + 2 B f16 scale d
ACTIVATION_BYTES = 4 * (IN_DIM + OUT_DIM)      # 32,768 B (f32 x + y)

# Per-form unit byte counts: TQ2_0 (forms 0, 2, 3) reads 4,358,144 B; TQ1_0 (form 1) reads 3,571,712 B.
TQ2_BYTES_PER_UNIT = TOTAL_BLOCKS * TQ2_0_BYTES + ACTIVATION_BYTES  # 4,358,144 B
TQ1_BYTES_PER_UNIT = TOTAL_BLOCKS * TQ1_0_BYTES + ACTIVATION_BYTES  # 3,571,712 B
BYTES_PER_UNIT = TQ2_BYTES_PER_UNIT
FLOPS_PER_UNIT = 2 * OUT_DIM * IN_DIM                               # 33,554,432

POW3 = (1, 3, 9, 27, 81)


def f32_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", val))[0]


def f16_bits_to_f32(bits: int) -> float:
    val_f16 = struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0]
    return struct.unpack("<f", struct.pack("<f", val_f16))[0]


def fnv1a_64(vals: list[int]) -> int:
    h = 14695981039346656037
    mask = 0xFFFFFFFFFFFFFFFF
    for v in vals:
        h = ((h ^ (v & mask)) * 1099511628211) & mask
    return h


def synth_raw_u32(row: int, col: int, seed: int) -> int:
    x0 = (row * 2654435761 + col * 2246822519 + seed * 668265263) & 0xFFFFFFFF
    return (x0 * 0x45D9F3B + 0x119DE1F3) & 0xFFFFFFFF


def synth_tq2_u32(row: int, col: int, seed: int) -> int:
    """Deterministic u32 holding 16 valid 2-bit ternary codes in {0, 1, 2} (maps 11 -> 01)."""
    h = synth_raw_u32(row, col, seed)
    both_ones = h & (h >> 1) & 0x55555555
    return h ^ (both_ones << 1)


def synth_f16_scale_bits(row: int, blk: int, seed: int) -> int:
    """Deterministic finite normal binary16 scale bit pattern (exp 10..16 -> 2^-5..2^1)."""
    x0 = (row * 2246822519 + blk * 3266489917 + seed * 668265263) & 0xFFFFFFFF
    x1 = (x0 * 0x45D9F3B + 0x119DE1F3) & 0xFFFFFFFF
    sgn = (x1 >> 15) & 1
    ebits = 10 + ((x1 >> 10) % 7)
    mant = x1 & 0x3FF
    return (sgn << 15) | (ebits << 10) | mant


def decode_tq2_81x4() -> list[int]:
    """Decode all 81 valid 4-trit TQ2_0 bytes (idx = t0 + 3*t1 + 9*t2 + 27*t3) at scale 1.0."""
    bits: list[int] = []
    for idx in range(81):
        t0 = idx % 3
        t1 = (idx // 3) % 3
        t2 = (idx // 9) % 3
        t3 = (idx // 27) % 3
        byte = t0 | (t1 << 2) | (t2 << 4) | (t3 << 6)
        for s in range(4):
            q = (byte >> (s * 2)) & 3
            bits.append(f32_to_u32(float(q - 1)))
    return bits


def decode_tq1_256x5() -> list[int]:
    """Decode all 256 byte values across all 5 base-3 trit positions via GGML TQ1_0 rule."""
    bits: list[int] = []
    for byte in range(256):
        for m in range(5):
            q_u8 = (byte * POW3[m]) & 0xFF
            xi = (q_u8 * 3) >> 8
            bits.append(f32_to_u32(float(xi - 1)))
    return bits


def reconstruct_tq2_256_fnv(seed_w: int, seed_s: int) -> int:
    """256x256 TQ2_0 block dequantization (256 rows x 1 block of 256 weights)."""
    bits: list[int] = []
    for r in range(256):
        d = f16_bits_to_f32(synth_f16_scale_bits(r, 0, seed_s))
        qs = bytearray(64)
        for wi in range(16):
            word = synth_tq2_u32(r, wi, seed_w)
            qs[wi * 4 + 0] = word & 0xFF
            qs[wi * 4 + 1] = (word >> 8) & 0xFF
            qs[wi * 4 + 2] = (word >> 16) & 0xFF
            qs[wi * 4 + 3] = (word >> 24) & 0xFF
        for k in range(256):
            qs_idx = (k // 128) * 32 + (k % 32)
            sh = ((k // 32) % 4) * 2
            q = (qs[qs_idx] >> sh) & 3
            val = struct.unpack("<f", struct.pack("<f", float(q - 1) * d))[0]
            bits.append(f32_to_u32(val))
    return fnv1a_64(bits)


def reconstruct_tq1_256_fnv(seed_w: int, seed_s: int) -> int:
    """256x256 TQ1_0 block dequantization (256 rows x 1 block of 256 weights)."""
    bits: list[int] = []
    for r in range(256):
        d = f16_bits_to_f32(synth_f16_scale_bits(r, 0, seed_s))
        payload = bytearray(52)
        for wi in range(13):
            word = synth_raw_u32(r, wi, seed_w)
            payload[wi * 4 + 0] = word & 0xFF
            payload[wi * 4 + 1] = (word >> 8) & 0xFF
            payload[wi * 4 + 2] = (word >> 16) & 0xFF
            payload[wi * 4 + 3] = (word >> 24) & 0xFF
        qs = payload[:48]
        qh = payload[48:52]
        for k in range(256):
            if k < 160:
                byte_val = qs[k % 32]
                p = POW3[(k // 32) % 5]
            elif k < 240:
                byte_val = qs[32 + (k % 16)]
                p = POW3[(k // 16) % 5]
            else:
                byte_val = qh[k % 4]
                p = POW3[(k // 4) % 4]
            q_u8 = (byte_val * p) & 0xFF
            xi = (q_u8 * 3) >> 8
            val = struct.unpack("<f", struct.pack("<f", float(xi - 1) * d))[0]
            bits.append(f32_to_u32(val))
    return fnv1a_64(bits)


def main() -> None:
    parser = argparse.ArgumentParser(description="Oracle for inference/ternary-tq-linear.")
    parser.add_argument("--form", type=int, default=0, help="Form index (0..3); form 1 reports TQ1_0 bytes_per_unit")
    args = parser.parse_args()

    bytes_per_unit = TQ1_BYTES_PER_UNIT if args.form == 1 else TQ2_BYTES_PER_UNIT
    tq2_81_fnv = fnv1a_64(decode_tq2_81x4())
    tq1_256_fnv = fnv1a_64(decode_tq1_256x5())
    tq2_rec_fnv = reconstruct_tq2_256_fnv(17, 29)
    tq1_rec_fnv = reconstruct_tq1_256_fnv(41, 53)

    print("unit ternary_tq_linear")
    print(f"bytes_per_unit {bytes_per_unit}")
    print(f"flops_per_unit {FLOPS_PER_UNIT}")
    print(f"tq2_81x4 {tq2_81_fnv}")
    print(f"tq1_256x5 {tq1_256_fnv}")
    print(f"tq2_rec_256x256_u32 {tq2_rec_fnv}")
    print(f"tq2_rec_256x256_blk {tq2_rec_fnv}")
    print(f"tq1_rec_256x256_u32 {tq1_rec_fnv}")
    print(f"tq1_rec_256x256_blk {tq1_rec_fnv}")
    print("mismatches 0")


if __name__ == "__main__":
    main()
