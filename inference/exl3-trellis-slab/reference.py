#!/usr/bin/env python3
"""Independent Python oracle for inference/exl3-trellis-slab/main.fab.

Verifies all 65,536 states of the three EXL3 procedural codebooks (3INST, MCG,
MUL1) against raw IEEE-754 f16 bit patterns (FNV-1a 64-bit) and prints the
expected stdout contract for a given output row count (default 4096).
"""

from __future__ import annotations

import argparse
import struct
import numpy as np


def fnv1a_u16(arr: np.ndarray) -> int:
    h = 14695981039346656037
    mask = (1 << 64) - 1
    for v in arr.reshape(-1):
        h = ((h ^ int(v)) * 1099511628211) & mask
    return h


def decode_3inst_bits(idx: np.ndarray) -> np.ndarray:
    p = (idx.astype(np.uint64) * 89226354 + 64248484) & 0xFFFFFFFF
    h = (p & 0x8FFF8FFF) ^ 0x3B603B60
    lo = (h & 0xFFFF).astype(np.uint16).view(np.float16)
    hi = ((h >> 16) & 0xFFFF).astype(np.uint16).view(np.float16)
    return (lo + hi).astype(np.float16).view(np.uint16)


def decode_mcg_bits(idx: np.ndarray) -> np.ndarray:
    p = (idx.astype(np.uint64) * 3417055213) & 0xFFFFFFFF
    h = (p & 0x8FFF8FFF) ^ 0x3B603B60
    lo = (h & 0xFFFF).astype(np.uint16).view(np.float16)
    hi = ((h >> 16) & 0xFFFF).astype(np.uint16).view(np.float16)
    return (lo + hi).astype(np.float16).view(np.uint16)


def decode_mul1_bits(idx: np.ndarray) -> np.ndarray:
    p = (idx.astype(np.uint64) * 2212286765) & 0xFFFFFFFF
    bsum = (p & 0xFF) + ((p >> 8) & 0xFF) + ((p >> 16) & 0xFF) + ((p >> 24) & 0xFF)
    h = (0x6400 + bsum).astype(np.uint16).view(np.float16).astype(np.float32)
    k_inv = np.frombuffer(struct.pack("<H", 0x1EEE), dtype=np.float16)[0].astype(np.float32)
    k_bias = np.frombuffer(struct.pack("<H", 0xC931), dtype=np.float16)[0].astype(np.float32)
    out = np.float16(h * k_inv + k_bias)
    return out.view(np.uint16)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=4096)
    ap.add_argument("--layers", type=int, default=2)
    args = ap.parse_args()
    rows = args.rows
    layers = args.layers
    idx = np.arange(65536, dtype=np.uint32)
    h_3inst = fnv1a_u16(decode_3inst_bits(idx))
    h_mcg = fnv1a_u16(decode_mcg_bits(idx))
    h_mul1 = fnv1a_u16(decode_mul1_bits(idx))
    bytes_per_unit = layers * (rows * 8192 + rows * 4) + 65536
    flops_per_unit = layers * rows * 16384 * 2
    seam_checks = 46 if layers >= 2 else 23
    print("unit exl3_slab_linear")
    print(f"rows {rows}")
    print(f"layers {layers}")
    print(f"bytes_per_unit {bytes_per_unit}")
    print(f"flops_per_unit {flops_per_unit}")
    print(f"cb_3inst {h_3inst}")
    print(f"cb_mcg {h_mcg}")
    print(f"cb_mul1 {h_mul1}")
    print(f"seam_checks {seam_checks}")
    print("mismatches 0")


if __name__ == "__main__":
    main()
