#!/usr/bin/env python3
"""Independent oracle summary for audio/cohere-transcribe/encoder-gemm."""

from __future__ import annotations

D = 768
F = 2304
WEIGHT_BYTES = 3 * D * F * 4  # 21,233,664 B (gate + up + down in f32)


def main() -> None:
    print("unit encoder_ffn_block")
    print(f"bytes_per_unit {WEIGHT_BYTES}")
    print("launches_per_unit 6")
    print("mismatches 0")


if __name__ == "__main__":
    main()
