#!/usr/bin/env python3
"""Verify that Paper 01's headline figures match the committed JSON receipts in faberlang/proof."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def load_json(path: Path) -> dict:
    if not path.is_file():
        raise SystemExit(f"error: missing required receipt: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--proof-root", type=Path, required=True)
    ap.add_argument("--tex-dir", type=Path, required=True)
    ap.add_argument("--pdf", type=Path, default=None)
    args = ap.parse_args()

    proof = args.proof_root.resolve()
    tex_blob = "\n".join(p.read_text(encoding="utf-8") for p in sorted(args.tex_dir.rglob("*.tex")))

    # 1. Verify EXL3 receipts
    exl_metal = load_json(proof / "inference/exl3-trellis-slab/runs/2026-12-07/metal_apple_silicon.json")
    exl_rtx = load_json(proof / "inference/exl3-trellis-slab/runs/2026-12-07/rtx5070_3way.json")
    exl_b300 = load_json(proof / "inference/exl3-trellis-slab/runs/2026-12-07/b300_8x_faber.json")
    exl_base = load_json(proof / "inference/exl3-trellis-slab/runs/2026-12-07/b300_8x_baselines.json")

    m5_peak = max(r["real_gbs"] for d in exl_metal["devices"] for r in d["runs"])
    assert abs(m5_peak - 405.09) < 0.1, f"unexpected M5 Max EXL3 peak: {m5_peak}"
    rtx_peak = max(s["faber"]["real_gbs"] for s in exl_rtx["shapes"])
    assert abs(rtx_peak - 627.8) < 0.1, f"unexpected RTX 5070 EXL3 peak: {rtx_peak}"
    b300_peak = max(r["gbs_loop"] for r in exl_b300["runs"])
    assert abs(b300_peak - 15111.93) < 1.0, f"unexpected 8x B300 EXL3 peak: {b300_peak}"
    exl3_peak = max(r["real_tbs"] for r in exl_base["exllamav3"]["runs"])
    assert abs(exl3_peak - 17.63) < 0.02, f"unexpected ExLlamaV3 peak: {exl3_peak}"

    # 2. Verify NVLink Stencil receipts
    st_b300 = load_json(proof / "simulations/nvlink-stencil/runs/2026-12-07/b300_8x_3way.json")
    st_a100 = load_json(proof / "simulations/nvlink-stencil/runs/2026-12-07/a100_2x_3way.json")
    p8 = next(r for r in st_b300["runs"] if r["partitions"] == 8)
    assert abs(p8["faber"]["loop_gpu_ms"] - 2.691) < 0.005
    assert abs(p8["nvcc_o3"]["gpu_ms"] - 2.722) < 0.005
    assert p8["faber"]["mismatches"] == 0
    a100_p2 = next(r for r in st_a100["runs"] if r["partitions"] == 2)
    assert abs(a100_p2["faber"]["loop_gpu_ms"] - 12.339) < 0.005

    # 3. Verify Global Flood receipts
    gf_b300 = load_json(proof / "simulations/global-flood/runs/2026-12-07/b300_1x_baselines.json")
    gf_a100 = load_json(proof / "simulations/global-flood/runs/2026-12-07/a100_1x_faber.json")
    gf_rtx = load_json(proof / "simulations/global-flood/runs/2026-12-07/rtx5070_baselines.json")
    c8192 = next(r for r in gf_b300["runs"] if r["rung"] == "C8192")
    assert abs(c8192["faber"]["peak_gb"] - 204.75) < 0.05
    assert abs(c8192["faber"]["gpu_ms"] - 1802.201) < 0.05
    assert c8192["faber"]["mass_error_ppb"] == 0
    a100_c4096 = next(r for r in gf_a100["runs"] if r["rung"] == "C4096")
    assert abs(a100_c4096["mcells_per_s"] - 774.58) < 0.05
    rtx_c1536 = next(r for r in gf_rtx["runs"] if r["rung"] == "C1536")
    assert abs(rtx_c1536["faber_vs_compile_x"] - 1.52) < 0.02

    # 4. Verify required key strings appear in TeX sources
    for token in ["15.11", "405.1", "627.8", "2.691", "204.75", "774.58", "1.70", "1.12", "1.33.0-pre"]:
        if token not in tex_blob:
            raise SystemExit(f"error: expected verified token '{token}' missing from Paper 01 TeX")

    # 5. If PDF provided, verify text extraction has zero unresolved refs ('??')
    if args.pdf is not None:
        txt = subprocess.check_output(["pdftotext", str(args.pdf), "-"], text=True)
        if "??" in txt:
            raise SystemExit("error: unresolved LaTeX reference ('??') found in extracted PDF text")
        for token in ["Paper 01", "Faber Language Project", "1.33.0-pre", "15.11", "2.691", "204.75"]:
            if token not in txt:
                raise SystemExit(f"error: expected token '{token}' missing from built PDF text")

    print("[verify-receipts] All Paper 01 receipt assertions passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
