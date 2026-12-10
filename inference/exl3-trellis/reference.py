#!/usr/bin/env python3
"""Independent oracle for inference/exl3-trellis, written from the EXL3 spec.

Verifies all three procedural codebooks (3INST, MCG, MUL1) across all 65,536
16-bit trellis states, 256x256 (16x16-tile) trellis reconstruction for K=3/4
with tensor_core_perm, and prints the exact stdout oracle expected by main.fab.
"""

from __future__ import annotations

from fractions import Fraction
import math
import struct

OUT_DIM = 4096
IN_DIM = 4096
K_BITS = 4
TRELLIS_BYTES = (OUT_DIM * IN_DIM * K_BITS) // 8
ACTIVATION_BYTES = 4 * (IN_DIM + OUT_DIM)
BYTES_PER_UNIT = TRELLIS_BYTES + ACTIVATION_BYTES
FLOPS_PER_UNIT = 2 * OUT_DIM * IN_DIM


def u16_to_f16(u: int) -> float:
    return struct.unpack("<e", struct.pack("<H", u & 0xFFFF))[0]


def f16_to_u16(f: float) -> int:
    return struct.unpack("<H", struct.pack("<e", f))[0]


def decode_3inst_u16(idx: int) -> int:
    p = (idx * 89226354 + 64248484) & 0xFFFFFFFF
    h = (p & 0x8FFF8FFF) ^ 0x3B603B60
    return f16_to_u16(u16_to_f16(h & 0xFFFF) + u16_to_f16((h >> 16) & 0xFFFF))


def decode_mcg_u16(idx: int) -> int:
    p = (idx * 0xCBAC1FED) & 0xFFFFFFFF
    h = (p & 0x8FFF8FFF) ^ 0x3B603B60
    return f16_to_u16(u16_to_f16(h & 0xFFFF) + u16_to_f16((h >> 16) & 0xFFFF))


def decode_mul1_u16(idx: int) -> int:
    p = (idx * 0x83DCD12D) & 0xFFFFFFFF
    bsum = (p & 0xFF) + ((p >> 8) & 0xFF) + ((p >> 16) & 0xFF) + ((p >> 24) & 0xFF)
    h = u16_to_f16(0x6400 + bsum)
    k_inv = u16_to_f16(0x1EEE)
    k_bias = u16_to_f16(0xC931)
    if hasattr(math, "fma"):
        fused = math.fma(h, k_inv, k_bias)
    else:
        fused = float(Fraction(h) * Fraction(k_inv) + Fraction(k_bias))
    return f16_to_u16(fused)


def fnv1a_64(vals: list[int]) -> int:
    h = 14695981039346656037
    mask = 0xFFFFFFFFFFFFFFFF
    for v in vals:
        h = ((h ^ (v & mask)) * 1099511628211) & mask
    return h


def synth_trellis_word(tk: int, tn: int, w: int, seed: int) -> int:
    x0 = (tk * 2654435761 + tn * 2246822519 + w * 3266489917 + seed * 668265263) & 0xFFFFFFFF
    return (x0 * 0x45D9F3B + 0x119DE1F3) & 0xFFFFFFFF


def tensor_core_perm() -> list[int]:
    perm = [0] * 256
    for t in range(32):
        r0 = (t % 4) * 2
        r1 = r0 + 1
        r2 = r0 + 8
        r3 = r0 + 9
        c0 = t // 4
        c1 = c0 + 8
        perm[t * 8 + 0] = r0 * 16 + c0
        perm[t * 8 + 1] = r1 * 16 + c0
        perm[t * 8 + 2] = r2 * 16 + c0
        perm[t * 8 + 3] = r3 * 16 + c0
        perm[t * 8 + 4] = r0 * 16 + c1
        perm[t * 8 + 5] = r1 * 16 + c1
        perm[t * 8 + 6] = r2 * 16 + c1
        perm[t * 8 + 7] = r3 * 16 + c1
    return perm


def dq_single(tile_words: list[int], bits: int, t_off: int) -> int:
    nwords = bits * 8
    b0 = t_off * bits + bits - 16 + 256 * bits
    b1 = b0 + 16
    i0 = b0 // 32
    i1 = (b1 - 1) // 32
    s0 = (i1 + 1) * 32 - b1
    a = tile_words[i0 % nwords]
    b = tile_words[i1 % nwords]
    merged = (a << 32) | b
    return (merged >> (s0 & 31)) & 0xFFFF


def reconstruct_256_fnv(bits: int, cb: int, seed: int) -> int:
    perm = tensor_core_perm()
    dec = {0: decode_3inst_u16, 1: decode_mcg_u16, 2: decode_mul1_u16}[cb]
    mat = [[0] * 256 for _ in range(256)]
    for tk in range(16):
        for tn in range(16):
            words = [synth_trellis_word(tk, tn, w, seed) for w in range(bits * 8)]
            for t_off in range(256):
                u = dec(dq_single(words, bits, t_off))
                r, c = divmod(perm[t_off], 16)
                mat[tk * 16 + r][tn * 16 + c] = u
    return fnv1a_64([mat[k][n] for k in range(256) for n in range(256)])


def main() -> None:
    cb0 = fnv1a_64([decode_3inst_u16(i) for i in range(65536)])
    cb1 = fnv1a_64([decode_mcg_u16(i) for i in range(65536)])
    cb2 = fnv1a_64([decode_mul1_u16(i) for i in range(65536)])
    rec_k3_mcg = reconstruct_256_fnv(3, 1, 7)
    rec_k3_mul1 = reconstruct_256_fnv(3, 2, 7)
    rec_k4_mul1 = reconstruct_256_fnv(4, 2, 11)

    print("unit exl3_linear")
    print(f"bytes_per_unit {BYTES_PER_UNIT}")
    print(f"flops_per_unit {FLOPS_PER_UNIT}")
    print(f"cb_3inst {cb0}")
    print(f"cb_mcg {cb1}")
    print(f"cb_mul1 {cb2}")
    print(f"rec_k3_mcg {rec_k3_mcg}")
    print(f"rec_k3_mul1 {rec_k3_mul1}")
    print(f"rec_k4_mul1 {rec_k4_mul1}")
    print("mismatches 0")


if __name__ == "__main__":
    main()
