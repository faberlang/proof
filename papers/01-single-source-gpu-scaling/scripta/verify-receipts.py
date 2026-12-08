#!/usr/bin/env python3
"""Verify Paper 01 Rev. 2 tables, TikZ plots, correctness invariants, and prose against all 14 v1.33.0 JSON receipts."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


def load_json(path: Path) -> dict:
    if not path.is_file():
        raise SystemExit(f"error: missing required receipt: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def strip_tex(cell: str) -> str:
    s = cell.strip()
    for _ in range(4):
        s = re.sub(r"\\(?:textbf|emph|code|text|mathrm|mathit)\{([^{}]*)\}", r"\1", s)
    s = s.replace("~", " ").replace(r"\%", "%").replace(r"\times", "x").replace(r"\_", "_")
    s = s.replace("{,}", ",").replace("$", "")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def nums(text: str) -> list[float]:
    cleaned = strip_tex(text)
    out = []
    for m in re.finditer(r"(?<![A-Za-z0-9_])(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?", cleaned):
        raw = m.group(0).replace(",", "")
        out.append(float(raw))
    return out


def check_close(actual: float, expected: float, tol: float, ctx: str) -> None:
    if abs(actual - expected) > tol:
        raise SystemExit(
            f"error: mismatch in {ctx}: manuscript={actual} vs receipt={expected:.6f} (tol={tol})"
        )


def check_contains(cell: str, token: str, ctx: str) -> None:
    s = strip_tex(cell)
    if token not in s:
        raise SystemExit(f"error: row key mismatch in {ctx}: expected '{token}' in '{s}'")


def check_series(
    actual_pts: list[tuple[str, float]],
    expected_pts: list[tuple[str, float]],
    tol: float,
    ctx: str,
) -> None:
    if len(actual_pts) != len(expected_pts):
        raise SystemExit(
            f"error: point count mismatch in {ctx}: manuscript={len(actual_pts)} vs expected={len(expected_pts)}"
        )
    for i, ((ax, ay), (ex, ey)) in enumerate(zip(actual_pts, expected_pts)):
        if ax != ex:
            raise SystemExit(
                f"error: x-coordinate mismatch in {ctx}[{i}]: manuscript='{ax}' vs expected='{ex}'"
            )
        check_close(ay, ey, tol, f"{ctx}[{i}] (x={ax})")


def parse_table_rows(tex: str, label: str) -> list[list[str]]:
    for m in re.finditer(r"\\begin\{table\}.*?\\end\{table\}", tex, flags=re.S):
        blk = m.group(0)
        if f"\\label{{{label}}}" in blk:
            tm = re.search(r"\\begin\{tabular[x*]?\}.*?\\midrule(.*?)\\bottomrule", blk, flags=re.S)
            if not tm:
                raise SystemExit(f"error: could not parse tabular body for {label}")
            rows = []
            for raw_line in tm.group(1).splitlines():
                line = raw_line.strip()
                if not line or line.startswith("%") or line == r"\midrule" or line.startswith(r"\addlinespace"):
                    continue
                if line.endswith(r"\\"):
                    line = line[:-2].strip()
                cells = [c.strip() for c in line.split("&")]
                rows.append(cells)
            return rows
    raise SystemExit(f"error: table label '{label}' not found")


def parse_tikz_plots(tex: str, fig_label: str) -> list[list[tuple[str, float]]]:
    for m in re.finditer(r"\\begin\{figure\}.*?\\end\{figure\}", tex, flags=re.S):
        blk = m.group(0)
        if f"\\label{{{fig_label}}}" in blk:
            plots = []
            for pm in re.finditer(r"\\addplot\[[^\]]*\]\s*coordinates\s*\{([^}]*)\}", blk, flags=re.S):
                pts = []
                for cm in re.finditer(r"\(([^,]+),([^)]+)\)", pm.group(1)):
                    pts.append((cm.group(1).strip(), float(cm.group(2).strip())))
                plots.append(pts)
            return plots
    raise SystemExit(f"error: figure label '{fig_label}' not found")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--proof-root", type=Path, required=True)
    ap.add_argument("--tex-dir", type=Path, required=True)
    ap.add_argument("--pdf", type=Path, default=None)
    args = ap.parse_args()

    proof = args.proof_root.resolve()
    tex_dir = args.tex_dir.resolve()
    tex_files = {p.name: p.read_text(encoding="utf-8") for p in sorted(tex_dir.rglob("*.tex"))}
    tex_blob = "\n".join(tex_files.values())

    # 0. Forbidden stale / private / corrected-bug tokens in public TeX
    for bad in [
        "1.33.0-pre",
        "c04070f45723",
        "Zafar",
        "Simppa Sipil",
        "0.0014 simulated days",
        "5,867",
        "dt = 60",
        r"\Delta t = 60",
        "guiding-center",
        "Guiding-Center",
    ]:
        if bad in tex_blob:
            raise SystemExit(f"error: forbidden stale/erroneous token '{bad}' found in Paper 01 TeX")

    # Load all 14 v1.33.0 JSON receipts + 1 archived CUDA 12.8 ExLlamaV3 B300 baseline
    exl_metal = load_json(proof / "inference/exl3-trellis-slab/runs/2026-12-07-v1.33.0/apple_silicon_metal.json")
    exl_rtx = load_json(proof / "inference/exl3-trellis-slab/runs/2026-12-07-v1.33.0/rtx5070_3way.json")
    exl_b300 = load_json(proof / "inference/exl3-trellis-slab/runs/2026-12-07-v1.33.0/b300_8x_3way.json")
    exl_arch = load_json(proof / "inference/exl3-trellis-slab/runs/2026-12-07/b300_8x_baselines.json")

    st_cpu = load_json(proof / "simulations/nvlink-stencil/runs/2026-12-07-v1.33.0/apple_m5_max_cpu.json")
    st_rtx = load_json(proof / "simulations/nvlink-stencil/runs/2026-12-07-v1.33.0/rtx5070_3way.json")
    st_a100 = load_json(proof / "simulations/nvlink-stencil/runs/2026-12-07-v1.33.0/a100_2x_3way.json")
    st_b300 = load_json(proof / "simulations/nvlink-stencil/runs/2026-12-07-v1.33.0/b300_8x_3way.json")

    gf_cpu = load_json(proof / "simulations/global-flood/runs/2026-12-07-v1.33.0/apple_m5_max_cpu.json")
    gf_rtx = load_json(proof / "simulations/global-flood/runs/2026-12-07-v1.33.0/rtx5070_3way.json")
    gf_a100 = load_json(proof / "simulations/global-flood/runs/2026-12-07-v1.33.0/a100_1x_3way.json")
    gf_b300 = load_json(proof / "simulations/global-flood/runs/2026-12-07-v1.33.0/b300_1x_3way.json")

    fu_metal = load_json(proof / "simulations/fusion-containment/runs/2026-12-07-v1.33.0/apple_silicon_metal.json")
    fu_rtx = load_json(proof / "simulations/fusion-containment/runs/2026-12-07-v1.33.0/rtx5070_2way.json")
    fu_b300 = load_json(proof / "simulations/fusion-containment/runs/2026-12-07-v1.33.0/b300_8x_2way.json")

    pinned_tag = (tex_dir / "faber-version").read_text(encoding="utf-8").strip()
    for rec_doc in (
        exl_metal, exl_rtx, exl_b300,
        st_cpu, st_rtx, st_a100, st_b300,
        gf_cpu, gf_rtx, gf_a100, gf_b300,
        fu_metal, fu_rtx, fu_b300,
    ):
        assert rec_doc["faber"]["release_tag"] == pinned_tag, f"receipt tag mismatch: {rec_doc['faber']}"
        assert rec_doc["faber"]["version_output"] == "faber 1.33.0", f"receipt version_output mismatch: {rec_doc['faber']}"

    # -------------------------------------------------------------------------
    # Verify EXL3 SASS audit, Metal STREAM anchors, and zero-mismatch oracles
    # -------------------------------------------------------------------------
    mma_ops = exl_rtx["exl3"]["exllamav3"]["sass_audit"]["mma_opcodes"]
    hmma_total = sum(v for k, v in mma_ops.items() if k.startswith("HMMA"))
    shfl_total = sum(v for k, v in mma_ops.items() if k.startswith("SHFL"))
    shf_total = sum(v for k, v in mma_ops.items() if k.startswith("SHF."))
    assert hmma_total == 720, hmma_total
    assert shfl_total == 2872 and shf_total == 5095 and (shfl_total + shf_total) == 7967
    m1_stream = exl_metal["apple_m1"]["stream_metal"]["rungs"][1]["median_gbs"]
    m5_stream = exl_metal["apple_m5_max"]["stream_metal"]["rungs"][1]["median_gbs"]
    assert m1_stream == 61.3 and m5_stream == 415.5

    for r in (
        exl_metal["apple_m1"]["exl3_metal"]
        + exl_metal["apple_m5_max"]["exl3_metal"]
        + exl_rtx["exl3"]["faber"]
        + exl_b300["exl3"]["faber"]
    ):
        assert r["verification"]["mismatches"] == 0, f"EXL3 mismatch in {r['label']}"

    def exl_norm_rows(rows: int) -> int:
        return 1048320 if rows == 1048576 else rows

    exl_m1_map = {(r["rows"], r["layers"]): r for r in exl_metal["apple_m1"]["exl3_metal"]}
    exl_m5_map = {(r["rows"], r["layers"]): r for r in exl_metal["apple_m5_max"]["exl3_metal"]}
    exl_rtx_fab = {(r["rows"], r["layers"]): r for r in exl_rtx["exl3"]["faber"]}
    exl_rtx_nv = {(r["rows"], r["layers"]): r for r in exl_rtx["exl3"]["nvcc_default"]["rows"]}
    exl_rtx_r32 = {(r["rows"], r["layers"]): r for r in exl_rtx["exl3"]["nvcc_reg32"]["rows"]}
    exl_rtx_exl_s0 = {(exl_norm_rows(r["rows"]), r["layers"]): r for r in exl_rtx["exl3"]["exllamav3"]["rows"] if r["shape"] == 0}
    exl_rtx_exl_s3 = {(exl_norm_rows(r["rows"]), r["layers"]): r for r in exl_rtx["exl3"]["exllamav3"]["rows"] if r["shape"] == 3}

    exl_b300_fab = {(r["rows"], r["layers"], r["partitions"]): r for r in exl_b300["exl3"]["faber"]}
    exl_b300_nv = {(r["rows"], r["layers"], r["partitions"]): r for r in exl_b300["exl3"]["nvcc_default"]["rows"]}
    exl_b300_r32 = {(r["rows"], r["layers"], r["partitions"]): r for r in exl_b300["exl3"]["nvcc_reg32"]["rows"]}
    exl_b300_arch = {(r["label"], r["partitions"]): r for r in exl_arch["exllamav3"]["runs"]}

    # Verify Table A.1 (tab:app-exl3-edge) — all 16 rows
    rows_a1 = parse_table_rows(tex_files["appendix-a-tables.tex"], "tab:app-exl3-edge")
    assert len(rows_a1) == 16, f"tab:app-exl3-edge expected 16 rows, got {len(rows_a1)}"
    a1_expected_keys = [
        ("Apple M1", 16384, 8), ("Apple M1", 16384, 16), ("Apple M1", 65536, 1), ("Apple M1", 262144, 1),
        ("M5 Max", 16384, 16), ("M5 Max", 16384, 32), ("M5 Max", 65536, 1), ("M5 Max", 262144, 1),
        ("M5 Max", 1048320, 1), ("M5 Max", 1048320, 2),
        ("RTX 5070", 16384, 16), ("RTX 5070", 16384, 32), ("RTX 5070", 65536, 1),
        ("RTX 5070", 262144, 1), ("RTX 5070", 262144, 2), ("RTX 5070", 1048320, 1),
    ]
    for idx, (row, (hw_tok, exp_n, exp_l)) in enumerate(zip(rows_a1, a1_expected_keys)):
        ctx = f"tab:app-exl3-edge row {idx} ({hw_tok} {exp_n}x{exp_l})"
        check_contains(row[0], hw_tok, ctx)
        shape_n = nums(row[1])
        N, L = int(shape_n[0]), int(shape_n[1])
        assert (N, L) == (exp_n, exp_l), f"{ctx}: parsed shape {(N, L)}"
        moved = nums(row[2])[0]
        loop_ms = nums(row[3])[0]
        exec_ms = nums(row[4])[0]
        bw_l, bw_e = nums(row[5])[0], nums(row[5])[1]
        if hw_tok == "Apple M1":
            rec, stream = exl_m1_map[(N, L)], m1_stream
        elif hw_tok == "M5 Max":
            rec, stream = exl_m5_map[(N, L)], m5_stream
        else:
            rec, stream = exl_rtx_fab[(N, L)], None
        check_close(moved, rec["rb_gb"], 0.002, ctx + " moved")
        check_close(loop_ms, rec["loop_gpu_ms"]["median"], 0.002, ctx + " loop_ms")
        check_close(exec_ms, rec["exec_ms"]["median"], 0.002, ctx + " exec_ms")
        check_close(bw_l, rec["gbs_loop"], 0.02, ctx + " gbs_loop")
        check_close(bw_e, rec["gbs_exec"], 0.02, ctx + " gbs_exec")
        if stream is not None:
            pct_l, pct_e = nums(row[9])[0], nums(row[9])[1]
            check_close(pct_l, 100.0 * rec["gbs_loop"] / stream, 0.15, ctx + " pct_loop")
            check_close(pct_e, 100.0 * rec["gbs_exec"] / stream, 0.15, ctx + " pct_exec")
        else:
            nv = exl_rtx_nv[(N, L)]
            r32 = exl_rtx_r32[(N, L)]
            s0 = exl_rtx_exl_s0[(N, L)]
            s3 = exl_rtx_exl_s3.get((N, L))
            nv_ms, nv_bw = nums(row[6])[0], nums(row[6])[1]
            r32_ms, r32_bw = nums(row[7])[0], nums(row[7])[1]
            check_close(nv_ms, nv["gpu_ms_median"], 0.002, ctx + " nvcc_ms")
            check_close(nv_bw, nv["real_gb_per_s"], 0.02, ctx + " nvcc_bw")
            check_close(r32_ms, r32["gpu_ms_median"], 0.002, ctx + " r32_ms")
            check_close(r32_bw, r32["real_gb_per_s"], 0.02, ctx + " r32_bw")
            exl_nums = nums(row[8])
            check_close(exl_nums[0], s0["real_gb_per_s"], 0.02, ctx + " exl_s0")
            if len(exl_nums) > 1:
                assert s3 is not None and s3["status"] == "ok"
                check_close(exl_nums[1], s3["real_gb_per_s"], 0.02, ctx + " exl_s3")
            pct_l, pct_e = nums(row[9])[0], nums(row[9])[1]
            check_close(pct_l, 100.0 * rec["gbs_loop"] / nv["real_gb_per_s"], 0.15, ctx + " vs_nvcc_l")
            check_close(pct_e, 100.0 * rec["gbs_exec"] / nv["real_gb_per_s"], 0.15, ctx + " vs_nvcc_e")

    # Verify Table A.2 (tab:app-exl3-b300) — all 19 rows
    rows_a2 = parse_table_rows(tex_files["appendix-a-tables.tex"], "tab:app-exl3-b300")
    assert len(rows_a2) == 19, f"tab:app-exl3-b300 expected 19 rows, got {len(rows_a2)}"
    a2_expected_keys = [
        (16384, 32, 1), (16384, 32, 8), (16384, 128, 1), (16384, 128, 8),
        (1048320, 4, 1), (1048320, 4, 2), (1048320, 4, 4), (1048320, 4, 8),
        (1048320, 8, 1), (1048320, 8, 8),
        (1048320, 16, 1), (1048320, 16, 8),
        (1048320, 40, 2), (1048320, 40, 4), (1048320, 40, 8),
        (1048320, 80, 4), (1048320, 80, 8),
        (1048320, 128, 8), (1048320, 224, 8),
    ]
    for idx, (row, (exp_n, exp_l, exp_p)) in enumerate(zip(rows_a2, a2_expected_keys)):
        sh = strip_tex(row[0])
        sh_nums = nums(sh)
        N = 16384 if "16K" in sh else 1048320
        L = int(sh_nums[1])
        P = int(nums(row[1])[0])
        ctx = f"tab:app-exl3-b300 row {idx} ({exp_n}x{exp_l} P={exp_p})"
        assert (N, L, P) == (exp_n, exp_l, exp_p), f"{ctx}: parsed {(N, L, P)}"
        rec = exl_b300_fab[(N, L, P)]
        moved_val = sh_nums[2]
        expected_moved = rec["rb_gb"] / 1000.0 if "TB" in sh else rec["rb_gb"]
        check_close(moved_val, expected_moved, 0.02, ctx + " moved")
        l_ms, l_bw = nums(row[2])[0], nums(row[2])[1]
        e_ms, e_bw = nums(row[3])[0], nums(row[3])[1]
        check_close(l_ms, rec["loop_gpu_ms"]["median"], 0.002, ctx + " loop_ms")
        check_close(l_bw, rec["gbs_loop"], 0.2, ctx + " gbs_loop")
        check_close(e_ms, rec["exec_ms"]["median"], 0.002, ctx + " exec_ms")
        check_close(e_bw, rec["gbs_exec"], 0.2, ctx + " gbs_exec")
        peer_kb = nums(row[7])[0]
        peer_val = rec["peer_bytes_per_iter"]["median"] if isinstance(rec["peer_bytes_per_iter"], dict) else rec["peer_bytes_per_iter"]
        check_close(peer_kb, peer_val / 1000.0, 0.2, ctx + " peer_kb")
        if (N, L, P) in exl_b300_nv:
            nv = exl_b300_nv[(N, L, P)]
            r32 = exl_b300_r32[(N, L, P)]
            nv_ms, nv_bw = nums(row[4])[0], nums(row[4])[1]
            r32_ms, r32_bw = nums(row[5])[0], nums(row[5])[1]
            check_close(nv_ms, nv["gpu_ms_median"], 0.002, ctx + " nv_ms")
            check_close(nv_bw, nv["real_gb_per_s"], 0.2, ctx + " nv_bw")
            check_close(r32_ms, r32["gpu_ms_median"], 0.002, ctx + " r32_ms")
            check_close(r32_bw, r32["real_gb_per_s"], 0.2, ctx + " r32_bw")
            p_l, p_e = nums(row[8])[0], nums(row[8])[1]
            check_close(p_l, 100.0 * rec["gbs_loop"] / nv["real_gb_per_s"], 0.15, ctx + " vs_nv_l")
            check_close(p_e, 100.0 * rec["gbs_exec"] / nv["real_gb_per_s"], 0.15, ctx + " vs_nv_e")
        arch = exl_b300_arch[(rec["label"], P)]
        exl_ms, exl_tbs = nums(row[6])[0], nums(row[6])[1]
        check_close(exl_ms, arch["gpu_ms"], 0.002, ctx + " exl_ms")
        check_close(exl_tbs, arch["real_tbs"], 0.02, ctx + " exl_tbs")
        pe_l, pe_e = nums(row[9])[0], nums(row[9])[1]
        exl_gbs = arch["real_tbs"] * 1000.0
        check_close(pe_l, 100.0 * rec["gbs_loop"] / exl_gbs, 0.45, ctx + " vs_exl_l")
        check_close(pe_e, 100.0 * rec["gbs_exec"] / exl_gbs, 0.45, ctx + " vs_exl_e")

    # Verify Table 4 (tab:exl3-synth) — 12 rows including printed row keys
    rows_t3 = parse_table_rows(tex_files["03-exl3.tex"], "tab:exl3-synth")
    assert len(rows_t3) == 12, f"tab:exl3-synth expected 12 rows, got {len(rows_t3)}"
    t3_expected = [
        ("Apple M1", "262Kx1", exl_m1_map[(262144, 1)], None, None, 1.0),
        ("Apple M5 Max", "1Mx2", exl_m5_map[(1048320, 2)], None, None, 1.0),
        ("RTX 5070", "16Kx32", exl_rtx_fab[(16384, 32)], exl_rtx_nv[(16384, 32)], exl_rtx_exl_s0[(16384, 32)]["real_gb_per_s"], 1.0),
        ("RTX 5070", "1Mx1", exl_rtx_fab[(1048320, 1)], exl_rtx_nv[(1048320, 1)], exl_rtx_exl_s0[(1048320, 1)]["real_gb_per_s"], 1.0),
        ("1x B300", "16Kx32", exl_b300_fab[(16384, 32, 1)], exl_b300_nv[(16384, 32, 1)], exl_b300_arch[("16Kx16Kx32", 1)]["real_tbs"], 1000.0),
        ("8x B300", "16Kx32", exl_b300_fab[(16384, 32, 8)], exl_b300_nv[(16384, 32, 8)], exl_b300_arch[("16Kx16Kx32", 8)]["real_tbs"], 1000.0),
        ("8x B300", "16Kx128", exl_b300_fab[(16384, 128, 8)], exl_b300_nv[(16384, 128, 8)], exl_b300_arch[("16Kx16Kx128", 8)]["real_tbs"], 1000.0),
        ("1x B300", "1Mx4", exl_b300_fab[(1048320, 4, 1)], exl_b300_nv[(1048320, 4, 1)], exl_b300_arch[("34.4GB_68.7B", 1)]["real_tbs"], 1000.0),
        ("1x B300", "1Mx16", exl_b300_fab[(1048320, 16, 1)], exl_b300_nv[(1048320, 16, 1)], exl_b300_arch[("137.4GB_275B", 1)]["real_tbs"], 1000.0),
        ("2x B300", "1Mx40", exl_b300_fab[(1048320, 40, 2)], exl_b300_nv[(1048320, 40, 2)], exl_b300_arch[("343.7GB_687B", 2)]["real_tbs"], 1000.0),
        ("4x B300", "1Mx80", exl_b300_fab[(1048320, 80, 4)], exl_b300_nv[(1048320, 80, 4)], exl_b300_arch[("687.4GB_1.37T", 4)]["real_tbs"], 1000.0),
        ("8x B300", "1Mx224", exl_b300_fab[(1048320, 224, 8)], exl_b300_nv[(1048320, 224, 8)], exl_b300_arch[("1.92TB_3.85T", 8)]["real_tbs"], 1000.0),
    ]
    for idx, (row, (hw_tok, sh_tok, fab, nv, exl_val, div)) in enumerate(zip(rows_t3, t3_expected)):
        ctx = f"tab:exl3-synth row {idx} ({hw_tok} {sh_tok})"
        check_contains(row[0], hw_tok, ctx)
        printed_shape = strip_tex(row[1]).split("(")[0].strip().replace(" ", "")
        if printed_shape != sh_tok:
            raise SystemExit(f"error: exact shape mismatch in {ctx}: manuscript='{printed_shape}' vs expected='{sh_tok}'")
        check_close(nums(row[2])[0], fab["gbs_loop"] / div, 0.02, ctx + " loop")
        check_close(nums(row[3])[0], fab["gbs_exec"] / div, 0.02, ctx + " exec")
        if nv is not None:
            check_close(nums(row[4])[0], nv["real_gb_per_s"] / div, 0.02, ctx + " nvcc")
            check_close(nums(row[5])[0], exl_val, 0.02, ctx + " exl3")
            pcts = nums(row[6])
            check_close(pcts[0], 100.0 * fab["gbs_loop"] / nv["real_gb_per_s"], 0.15, ctx + " pct_l")
            if len(pcts) > 1:
                check_close(pcts[1], 100.0 * fab["gbs_exec"] / nv["real_gb_per_s"], 0.15, ctx + " pct_e")
        if "KB/pass" in row[7]:
            peer_val = fab["peer_bytes_per_iter"]["median"] if isinstance(fab["peer_bytes_per_iter"], dict) else fab["peer_bytes_per_iter"]
            check_close(nums(row[7])[0], peer_val / 1000.0, 0.2, ctx + " peer_kb")

    # Verify Figure 1 TikZ coordinates — exact (x, y) pairs and point counts
    fig1_plots = parse_tikz_plots(tex_files["03-exl3.tex"], "fig:exl3-scaling")
    assert len(fig1_plots) == 6, f"fig:exl3-scaling expected 6 plots, got {len(fig1_plots)}"
    f1a_shapes = [
        ("M1", exl_m1_map[(262144, 1)]),
        ("M5 Max", exl_m5_map[(1048320, 2)]),
        ("RTX 5070", exl_rtx_fab[(1048320, 1)]),
        ("1x B300", exl_b300_fab[(1048320, 16, 1)]),
        ("2x B300", exl_b300_fab[(1048320, 40, 2)]),
        ("4x B300", exl_b300_fab[(1048320, 80, 4)]),
        ("8x B300", exl_b300_fab[(1048320, 224, 8)]),
    ]
    check_series(fig1_plots[0], [(x, r["gbs_loop"]) for x, r in f1a_shapes], 0.02, "fig1a loop")
    check_series(fig1_plots[1], [(x, r["gbs_exec"]) for x, r in f1a_shapes], 0.02, "fig1a exec")

    f1b_keys = [
        ("1", (1048320, 16, 1), ("137.4GB_275B", 1)),
        ("2", (1048320, 40, 2), ("343.7GB_687B", 2)),
        ("4", (1048320, 80, 4), ("687.4GB_1.37T", 4)),
        ("8", (1048320, 224, 8), ("1.92TB_3.85T", 8)),
    ]
    check_series(fig1_plots[2], [(x, exl_b300_arch[ka]["real_tbs"]) for x, _, ka in f1b_keys], 0.01, "fig1b exl3")
    check_series(fig1_plots[3], [(x, exl_b300_fab[kf]["gbs_loop"] / 1000.0) for x, kf, _ in f1b_keys], 0.002, "fig1b loop")
    check_series(fig1_plots[4], [(x, exl_b300_nv[kf]["real_gb_per_s"] / 1000.0) for x, kf, _ in f1b_keys], 0.002, "fig1b nvcc")
    check_series(fig1_plots[5], [(x, exl_b300_fab[kf]["gbs_exec"] / 1000.0) for x, kf, _ in f1b_keys], 0.002, "fig1b exec")

    # -------------------------------------------------------------------------
    # Verify NVLink Stencil correctness, tables (tab:app-stencil, tab:stencil-synth), & Fig 2
    # -------------------------------------------------------------------------
    for r in (
        st_cpu["nvlink_stencil_cpu"]
        + st_rtx["nvlink_stencil"]["faber"]
        + st_a100["nvlink_stencil"]["faber"]
        + st_b300["nvlink_stencil"]["faber"]
    ):
        assert r["verification"]["mismatches"] == 0, f"Stencil Faber mismatch: {r}"
        assert float(r["verification"]["max_err"]) == 0.0, f"Stencil Faber max_err != 0: {r}"
    for doc in (st_rtx, st_a100, st_b300):
        for r in doc["nvlink_stencil"]["nvcc"]["rows"]:
            assert r["mismatches"] == 0 and float(r["max_err"]) == 0.0
        for r in doc["nvlink_stencil"]["pytorch"]:
            if r.get("status") == "ok":
                assert r["mismatches"] == 0 and float(r["max_err"]) == 0.0

    st_rows_exp = [
        ("cpu", "M5 Max CPU", 1024, 1, st_cpu["nvlink_stencil_cpu"][0], None, None, None),
        ("cpu", "M5 Max CPU", 4096, 1, st_cpu["nvlink_stencil_cpu"][1], None, None, None),
        ("cpu", "M5 Max CPU", 8192, 1, st_cpu["nvlink_stencil_cpu"][2], None, None, None),
        ("rtx", "RTX 5070", 1024, 1, st_rtx["nvlink_stencil"]["faber"][0], st_rtx["nvlink_stencil"]["nvcc"]["rows"][0],
         next(r for r in st_rtx["nvlink_stencil"]["pytorch"] if r["rows"] == 1024 and r["compiled"]),
         next(r for r in st_rtx["nvlink_stencil"]["pytorch"] if r["rows"] == 1024 and not r["compiled"])),
        ("rtx", "RTX 5070", 4096, 1, st_rtx["nvlink_stencil"]["faber"][1], st_rtx["nvlink_stencil"]["nvcc"]["rows"][1],
         next(r for r in st_rtx["nvlink_stencil"]["pytorch"] if r["rows"] == 4096 and r["compiled"]),
         next(r for r in st_rtx["nvlink_stencil"]["pytorch"] if r["rows"] == 4096 and not r["compiled"])),
        ("rtx", "RTX 5070", 8192, 1, st_rtx["nvlink_stencil"]["faber"][2], st_rtx["nvlink_stencil"]["nvcc"]["rows"][2], None, None),
        ("a100", "2x A100", 32760, 1, st_a100["nvlink_stencil"]["faber"][0], st_a100["nvlink_stencil"]["nvcc"]["rows"][0],
         next(r for r in st_a100["nvlink_stencil"]["pytorch"] if r["partitions"] == 1 and r["compiled"]), None),
        ("a100", "2x A100", 32760, 2, st_a100["nvlink_stencil"]["faber"][1], st_a100["nvlink_stencil"]["nvcc"]["rows"][1],
         next(r for r in st_a100["nvlink_stencil"]["pytorch"] if r["partitions"] == 2 and r["compiled"]),
         next(r for r in st_a100["nvlink_stencil"]["pytorch"] if r["partitions"] == 2 and not r["compiled"])),
    ]
    for p in [1, 2, 4, 8]:
        st_rows_exp.append((
            "b300", "8x B300", 32760, p,
            next(r for r in st_b300["nvlink_stencil"]["faber"] if r["partitions"] == p),
            next(r for r in st_b300["nvlink_stencil"]["nvcc"]["rows"] if r["partitions"] == p),
            next(r for r in st_b300["nvlink_stencil"]["pytorch"] if r["partitions"] == p and r["compiled"]),
            next(r for r in st_b300["nvlink_stencil"]["pytorch"] if r["partitions"] == p and not r["compiled"]),
        ))

    rows_a3 = parse_table_rows(tex_files["appendix-a-tables.tex"], "tab:app-stencil")
    assert len(rows_a3) == 12, f"tab:app-stencil expected 12 rows, got {len(rows_a3)}"
    for idx, (row, (kind, hw_tok, exp_rows, exp_p, fab, nv, pt_c, pt_e)) in enumerate(zip(rows_a3, st_rows_exp)):
        ctx = f"tab:app-stencil row {idx} ({hw_tok} rows={exp_rows} P={exp_p})"
        check_contains(row[0], hw_tok, ctx)
        assert int(nums(row[1])[0]) == exp_rows, f"{ctx}: rows mismatch"
        assert int(nums(row[2])[0]) == exp_p, f"{ctx}: P mismatch"
        if kind == "cpu":
            check_close(nums(row[4])[0], fab["exec_ms"]["median"], 0.002, ctx + " cpu_exec")
            check_close(nums(row[5])[0], fab["gcells_exec"], 0.02, ctx + " cpu_gcells")
            check_close(nums(row[6])[0], fab["eff_gbs_exec"], 0.15, ctx + " cpu_bw")
            check_close(nums(row[7])[0], 0.0, 0.01, ctx + " halo")
        else:
            check_close(nums(row[3])[0], fab["loop_gpu_ms"]["median"], 0.002, ctx + " loop_ms")
            check_close(nums(row[4])[0], fab["exec_ms"]["median"], 0.002, ctx + " exec_ms")
            gc_l, gc_e = nums(row[5])[0], nums(row[5])[1]
            check_close(gc_l, fab["gcells_loop"], 0.15, ctx + " gcells_l")
            check_close(gc_e, fab["gcells_exec"], 0.15, ctx + " gcells_e")
            bw_l, bw_e = nums(row[6])[0], nums(row[6])[1]
            check_close(bw_l, fab["gcells_loop"] * 16.0, 0.25, ctx + " bw_l")
            check_close(bw_e, fab["gcells_exec"] * 16.0, 0.25, ctx + " bw_e")
            peer_bytes = fab["peer_bytes_per_iter"]["median"] if isinstance(fab["peer_bytes_per_iter"], dict) else fab["peer_bytes_per_iter"]
            check_close(nums(row[7])[0], peer_bytes / 1e6, 0.02, ctx + " halo_mb")
            check_close(nums(row[7])[0], nv["halo_mb_per_step"], 0.02, ctx + " nv_halo_mb")
            check_close(nums(row[8])[0], nv["gpu_ms_median"], 0.002, ctx + " nvcc_ms")
            if pt_c is not None:
                check_close(nums(row[9])[0], pt_c["gpu_ms_median"], 0.002, ctx + " pt_c")
            else:
                assert "OOM" in row[9]
            if pt_e is not None:
                check_close(nums(row[10])[0], pt_e["gpu_ms_median"], 0.002, ctx + " pt_e")
            else:
                assert "OOM" in row[10]
            pcts = nums(row[11])
            check_close(pcts[0], 100.0 * nv["gpu_ms_median"] / fab["exec_ms"]["median"], 0.15, ctx + " vs_nvcc")
            if pt_c is not None:
                check_close(pcts[1], 100.0 * pt_c["gpu_ms_median"] / fab["exec_ms"]["median"], 0.15, ctx + " vs_ptc")

    # Verify Table 5 (tab:stencil-synth) — 11 rows including printed row keys
    rows_t4 = parse_table_rows(tex_files["04-nvlink-stencil.tex"], "tab:stencil-synth")
    assert len(rows_t4) == 11, f"tab:stencil-synth expected 11 rows, got {len(rows_t4)}"
    for idx, (row, (kind, hw_tok, exp_rows, exp_p, fab, nv, pt_c, pt_e)) in enumerate(zip(rows_t4, st_rows_exp[1:])):
        ctx = f"tab:stencil-synth row {idx} ({hw_tok} rows={exp_rows} P={exp_p})"
        check_contains(row[0], hw_tok, ctx)
        if kind != "cpu":
            check_contains(row[0], f"({exp_p})", ctx)
        assert int(nums(row[1])[0]) == exp_rows, f"{ctx}: rows mismatch"
        if kind == "cpu":
            check_close(nums(row[3])[0], fab["exec_ms"]["median"], 0.02, ctx + " cpu_exec")
        else:
            check_close(nums(row[2])[0], fab["loop_gpu_ms"]["median"], 0.002, ctx + " loop_ms")
            check_close(nums(row[3])[0], fab["exec_ms"]["median"], 0.002, ctx + " exec_ms")
            check_close(nums(row[4])[0], nv["gpu_ms_median"], 0.002, ctx + " nvcc_ms")
            if pt_c is not None:
                check_close(nums(row[5])[0], pt_c["gpu_ms_median"], 0.002, ctx + " pt_c")
            else:
                assert "OOM" in row[5]
            if pt_e is not None:
                check_close(nums(row[6])[0], pt_e["gpu_ms_median"], 0.002, ctx + " pt_e")
            else:
                assert "OOM" in row[6]
            p_l, p_e = nums(row[7])[0], nums(row[7])[1]
            check_close(p_l, 100.0 * nv["gpu_ms_median"] / fab["loop_gpu_ms"]["median"], 0.12, ctx + " vs_nv_l")
            check_close(p_e, 100.0 * nv["gpu_ms_median"] / fab["exec_ms"]["median"], 0.12, ctx + " vs_nv_e")
            if pt_c is not None:
                check_close(nums(row[8])[0], 100.0 * pt_c["gpu_ms_median"] / fab["exec_ms"]["median"], 0.12, ctx + " vs_ptc")

    # Verify Figure 2 TikZ coordinates — exact (x, y) pairs and point counts
    fig2_plots = parse_tikz_plots(tex_files["04-nvlink-stencil.tex"], "fig:stencil-scaling")
    assert len(fig2_plots) == 8, f"fig:stencil-scaling expected 8 plots, got {len(fig2_plots)}"
    # fig2_plots[0] is the documented archived V1 1.31.0 pre-halo reference series (outside v1.33.0 receipts)
    check_series(
        fig2_plots[0],
        [("1", 21.42), ("2", 32.88), ("4", 66.15), ("8", 131.27)],
        0.01,
        "fig2a archived_1.31.0_ref",
    )
    b300_st = st_rows_exp[8:]
    check_series(fig2_plots[1], [(str(p), fab["loop_gpu_ms"]["median"]) for _, _, _, p, fab, _, _, _ in b300_st], 0.002, "fig2a loop")
    check_series(fig2_plots[2], [(str(p), fab["exec_ms"]["median"]) for _, _, _, p, fab, _, _, _ in b300_st], 0.002, "fig2a exec")
    check_series(fig2_plots[3], [(str(p), fab["gcells_loop"]) for _, _, _, p, fab, _, _, _ in b300_st], 0.02, "fig2b loop_gc")
    check_series(fig2_plots[4], [(str(p), pt_c["gcells_per_s"]) for _, _, _, p, _, _, pt_c, _ in b300_st], 0.02, "fig2b ptc_gc")
    check_series(fig2_plots[5], [(str(p), nv["gcells_per_s"]) for _, _, _, p, _, nv, _, _ in b300_st], 0.02, "fig2b nv_gc")
    check_series(fig2_plots[6], [(str(p), fab["gcells_exec"]) for _, _, _, p, fab, _, _, _ in b300_st], 0.02, "fig2b exec_gc")
    check_series(fig2_plots[7], [(str(p), pt_e["gcells_per_s"]) for _, _, _, p, _, _, _, pt_e in b300_st], 0.02, "fig2b pte_gc")

    # -------------------------------------------------------------------------
    # Verify Global Flood tables (tab:app-gf, tab:gf-synth) & Fig 3
    # -------------------------------------------------------------------------
    assert gf_rtx["global_flood"]["nvcc"]["forcing_mode"] == "dynamic_crust_flip"
    assert abs(gf_rtx["global_flood"]["nvcc"]["forcing_self_test"]["max_rel_err"] - 9.445e-15) < 1e-16
    assert gf_a100["global_flood"]["nvcc"]["forcing_mode"] == "fixed_spin_pre_fix"
    assert gf_b300["global_flood"]["nvcc"]["forcing_mode"] == "fixed_spin_pre_fix"

    def gf_bundle(doc: dict, tier: str, hw_tok: str) -> list[tuple]:
        gf = doc["global_flood"]
        nv_map = {r["n"]: r for r in gf["nvcc"]["rows"]}
        ptc_map = {r["n"]: r for r in gf["pytorch"] if r["compiled"]}
        pte_map = {r["n"]: r for r in gf["pytorch"] if not r["compiled"]}
        out = []
        for r in gf["faber"]:
            n = r["n"]
            assert r["verification"]["final_mass_error_ppb"] == 0
            assert nv_map[n]["mass_error_ppb"] == 0
            assert ptc_map[n]["mass_error_ppb"] == 0
            out.append((tier, hw_tok, r, nv_map.get(n), ptc_map.get(n), pte_map.get(n)))
        return out

    gf_all = []
    for r in gf_cpu["global_flood_cpu"]:
        assert r["verification"]["final_mass_error_ppb"] == 0
        gf_all.append(("cpu", "M5 Max CPU", r, None, None, None))
    gf_all += gf_bundle(gf_rtx, "rtx", "RTX 5070")
    gf_all += gf_bundle(gf_a100, "a100", "1x A100")
    gf_all += gf_bundle(gf_b300, "b300", "1x B300")

    rows_a4 = parse_table_rows(tex_files["appendix-a-tables.tex"], "tab:app-gf")
    assert len(rows_a4) == 18, f"tab:app-gf expected 18 rows, got {len(rows_a4)}"
    for idx, (row, (kind, hw_tok, fab, nv, pt_c, pt_e)) in enumerate(zip(rows_a4, gf_all)):
        ctx = f"tab:app-gf row {idx} ({hw_tok} C{fab['n']})"
        check_contains(row[0], hw_tok, ctx)
        check_contains(row[1], f"C{fab['n']}", ctx)
        if kind == "cpu":
            check_close(nums(row[3])[0], fab["exec_ms"]["median"], 0.002, ctx + " cpu_exec")
            check_close(nums(row[4])[0], fab["mcells_exec"], 0.02, ctx + " cpu_mcells")
            check_close(nums(row[5])[0], fab["peak_gb"], 0.002, ctx + " cpu_gb")
        else:
            check_close(nums(row[2])[0], fab["loop_gpu_ms"]["median"], 0.002, ctx + " loop_ms")
            check_close(nums(row[3])[0], fab["exec_ms"]["median"], 0.002, ctx + " exec_ms")
            mc_l, mc_e = nums(row[4])[0], nums(row[4])[1]
            check_close(mc_l, fab["mcells_loop"], 0.15, ctx + " mc_l")
            check_close(mc_e, fab["mcells_exec"], 0.15, ctx + " mc_e")
            check_close(nums(row[5])[0], fab["peak_gb"], 0.002, ctx + " fab_gb")
            nv_ms, nv_gb = nums(row[6])[0], nums(row[6])[1]
            check_close(nv_ms, nv["gpu_ms_median"], 0.002, ctx + " nv_ms")
            check_close(nv_gb, nv["peak_gb"], 0.002, ctx + " nv_gb")
            ptc_ms, ptc_gb = nums(row[7])[0], nums(row[7])[1]
            check_close(ptc_ms, pt_c["gpu_ms_median"], 0.002, ctx + " ptc_ms")
            check_close(ptc_gb, pt_c["peak_gb"], 0.002, ctx + " ptc_gb")
            if pt_e is None:
                raise SystemExit(f"error: {ctx} missing eager PyTorch receipt row")
            if pt_e.get("status") == "ok":
                pte_ms, pte_gb = nums(row[8])[0], nums(row[8])[1]
                check_close(pte_ms, pt_e["gpu_ms_median"], 0.002, ctx + " pte_ms")
                check_close(pte_gb, pt_e["peak_gb"], 0.002, ctx + " pte_gb")
            elif pt_e.get("status") == "OOM":
                assert "OOM" in row[8], f"{ctx} expected OOM"
            else:
                raise SystemExit(f"error: {ctx} unexpected eager status={pt_e.get('status')!r}")
            check_close(nums(row[9])[0], nv["gpu_ms_median"] / fab["exec_ms"]["median"], 0.015, ctx + " vs_nvcc")
            check_close(nums(row[10])[0], pt_c["gpu_ms_median"] / fab["exec_ms"]["median"], 0.015, ctx + " vs_ptc")

    # Verify Table 6 (tab:gf-synth) — 8 rows including printed row keys
    rows_t5 = parse_table_rows(tex_files["05-global-flood.tex"], "tab:gf-synth")
    assert len(rows_t5) == 8, f"tab:gf-synth expected 8 rows, got {len(rows_t5)}"
    t5_pick = [gf_all[2], gf_all[5], gf_all[6], gf_all[7], gf_all[9], gf_all[11], gf_all[15], gf_all[17]]
    for idx, (row, (kind, hw_tok, fab, nv, pt_c, pt_e)) in enumerate(zip(rows_t5, t5_pick)):
        ctx = f"tab:gf-synth row {idx} ({hw_tok} C{fab['n']})"
        check_contains(row[0], hw_tok, ctx)
        check_contains(row[1], f"C{fab['n']}", ctx)
        if kind == "cpu":
            check_close(nums(row[3])[0], fab["exec_ms"]["median"], 0.02, ctx + " cpu_exec")
        else:
            tol_ms = 0.15 if fab["exec_ms"]["median"] > 1000 else 0.02
            check_close(nums(row[2])[0], fab["loop_gpu_ms"]["median"], tol_ms, ctx + " loop_ms")
            check_close(nums(row[3])[0], fab["exec_ms"]["median"], tol_ms, ctx + " exec_ms")
            check_close(nums(row[4])[0], nv["gpu_ms_median"], tol_ms, ctx + " nv_ms")
            check_close(nums(row[5])[0], pt_c["gpu_ms_median"], tol_ms, ctx + " ptc_ms")
            if pt_e is None:
                raise SystemExit(f"error: {ctx} missing eager PyTorch receipt row")
            if pt_e.get("status") == "ok":
                check_close(nums(row[6])[0], pt_e["gpu_ms_median"], tol_ms, ctx + " pte_ms")
            elif pt_e.get("status") == "OOM":
                assert "OOM" in row[6], f"{ctx} expected OOM"
            else:
                raise SystemExit(f"error: {ctx} unexpected eager status={pt_e.get('status')!r}")
            check_close(nums(row[7])[0], nv["gpu_ms_median"] / fab["exec_ms"]["median"], 0.015, ctx + " vs_nvcc")
            check_close(nums(row[8])[0], pt_c["gpu_ms_median"] / fab["exec_ms"]["median"], 0.015, ctx + " vs_ptc")

    # Verify Figure 3 TikZ coordinates — exact (x, y) pairs and point counts
    fig3_plots = parse_tikz_plots(tex_files["05-global-flood.tex"], "fig:gf-scaling")
    assert len(fig3_plots) == 7, f"fig:gf-scaling expected 7 plots, got {len(fig3_plots)}"
    b300_gf = gf_all[12:]
    check_series(fig3_plots[0], [(f"C{fab['n']}", nv["peak_gb"]) for _, _, fab, nv, _, _ in b300_gf], 0.02, "fig3a nv_gb")
    check_series(fig3_plots[1], [(f"C{fab['n']}", fab["peak_gb"]) for _, _, fab, _, _, _ in b300_gf], 0.02, "fig3a fab_gb")
    check_series(fig3_plots[2], [(f"C{fab['n']}", pt_c["peak_gb"]) for _, _, fab, _, pt_c, _ in b300_gf], 0.02, "fig3a ptc_gb")
    if len(fig3_plots[3]) != len(b300_gf):
        raise SystemExit(f"error: point count mismatch in fig3a pte_gb: {len(fig3_plots[3])} vs {len(b300_gf)}")
    for i, ((ax, ay), (_, _, fab, _, _, pt_e)) in enumerate(zip(fig3_plots[3], b300_gf)):
        exp_x = f"C{fab['n']}"
        if ax != exp_x:
            raise SystemExit(f"error: x-coordinate mismatch in fig3a pte_gb[{i}]: '{ax}' vs '{exp_x}'")
        if pt_e is None:
            raise SystemExit(f"error: fig3a pte_gb[{i}] ({ax}) missing eager PyTorch receipt row")
        status = pt_e.get("status")
        if status == "ok":
            check_close(ay, pt_e["peak_gb"], 0.02, f"fig3a pte_gb[{i}] (x={ax})")
        elif status == "OOM":
            if ay != 0.0:
                raise SystemExit(f"error: fig3a pte_gb[{i}] ({ax}) OOM sentinel must be exact 0.0, got {ay}")
        else:
            raise SystemExit(f"error: fig3a pte_gb[{i}] ({ax}) unexpected eager status={status!r}")
    f3b = [("M5 CPU", gf_all[2]), ("5070 C1536", gf_all[7]), ("B300 C8192", gf_all[17]), ("A100 C4096", gf_all[11])]
    check_series(fig3_plots[4], [(x, row[2]["mcells_exec"]) for x, row in f3b], 0.02, "fig3b fab")
    check_series(fig3_plots[5], [(x, row[3]["mcells_per_s"]) for x, row in f3b[1:]], 0.02, "fig3b nv")
    check_series(fig3_plots[6], [(x, row[4]["mcells_per_s"]) for x, row in f3b[1:]], 0.02, "fig3b ptc")

    # -------------------------------------------------------------------------
    # Verify Fusion Containment correctness, IEEE timings, Boris parity, tables & Fig 4
    # -------------------------------------------------------------------------
    fu_b300_nv_f32 = {r["label"]: r for r in fu_b300["fusion_containment"]["nvcc_f32_fast_math"]["runs"]}
    fu_b300_nv_ieee = {r["label"]: r for r in fu_b300["fusion_containment"]["nvcc_f32_ieee"]["runs"]}
    fu_b300_nv_f64 = {r["label"]: r for r in fu_b300["fusion_containment"]["nvcc_f64"]["runs"]}

    fu_all = [
        ("m1", "Apple M1", "f32", fu_metal["apple_m1"]["fusion_metal"][0], None, None),
        ("m5", "M5 Max", "f32", fu_metal["apple_m5_max"]["fusion_metal"][0], None, None),
        ("m5", "M5 Max", "f32", fu_metal["apple_m5_max"]["fusion_metal"][1], None, None),
        ("m5", "M5 Max", "f32", fu_metal["apple_m5_max"]["fusion_metal"][2], None, None),
        ("rtx_f32", "RTX 5070", "f32", fu_rtx["fusion_containment"]["faber_f32"][0], fu_rtx["fusion_containment"]["nvcc_f32_fast_math"]["runs"][0], None),
        ("rtx_f32", "RTX 5070", "f32", fu_rtx["fusion_containment"]["faber_f32"][1], fu_rtx["fusion_containment"]["nvcc_f32_fast_math"]["runs"][1], fu_rtx["fusion_containment"]["nvcc_f32_ieee"]["runs"][0]),
        ("rtx_f64", "RTX 5070", "f64", fu_rtx["fusion_containment"]["faber_f64"][0], fu_rtx["fusion_containment"]["nvcc_f64"]["runs"][0], None),
    ]
    for r in fu_b300["fusion_containment"]["faber_f32"]:
        fu_all.append(("b300_f32", f"{r['partitions']}x B300", "f32", r, fu_b300_nv_f32.get(r["label"]), fu_b300_nv_ieee.get(r["label"])))
    for r in fu_b300["fusion_containment"]["faber_f64"]:
        fu_all.append(("b300_f64", f"{r['partitions']}x B300", "f64", r, fu_b300_nv_f64.get(r["label"]), None))

    for _, _, _, fab, _, _ in fu_all:
        assert fab["verification"]["mismatches"] == 0, f"Fusion mismatch in {fab['label']}"

    # Verify exact 1.12 TB f64 Boris-only parity from entry_map vs stages_ms
    fab_112 = fu_all[16][3]
    nv_112 = fu_all[16][4]
    fab_boris_ms = fab_112["entry_map"]["kir_k23"]["gpu_ms"] + fab_112["entry_map"]["kir_k24"]["gpu_ms"]
    nv_boris_ms = nv_112["stages_ms"]["first"] + nv_112["stages_ms"]["next"]
    boris_pct = 100.0 * nv_boris_ms / fab_boris_ms
    check_close(boris_pct, 95.88, 0.02, "fusion 1.12TB f64 Boris-only parity")

    def check_fusion_config(cell: str, fab: dict, ctx: str) -> None:
        cleaned = strip_tex(cell)
        m = re.match(r"^(\d+\.\d{1,2})Mx(\d+),\s*S\{?=\}?(\d+)$", cleaned)
        if not m:
            raise SystemExit(f"error: could not parse Fusion config (N with 1-2 decimals, B, S) in {ctx}: '{cleaned}'")
        n_str, banks, steps = m.group(1), int(m.group(2)), int(m.group(3))
        exp_n, exp_steps, exp_epochs, exp_banks, exp_ripple, exp_coll = fab["args"]
        dec = len(n_str.split(".")[1])
        exp_n_str = f"{exp_n / 1e6:.{dec}f}"
        if n_str != exp_n_str:
            raise SystemExit(f"error: {ctx} config_N_M='{n_str}M' vs rounded receipt='{exp_n_str}M'")
        assert banks == exp_banks, f"error: {ctx} banks={banks} vs receipt={exp_banks}"
        assert steps == exp_steps, f"error: {ctx} steps={steps} vs receipt={exp_steps}"
        assert exp_epochs == 2 and exp_ripple == 150 and exp_coll == 0

    rows_a5 = parse_table_rows(tex_files["appendix-a-tables.tex"], "tab:app-fusion")
    assert len(rows_a5) == 17, f"tab:app-fusion expected 17 rows, got {len(rows_a5)}"
    for idx, (row, (kind, hw_tok, prec, fab, nv, nv_ieee)) in enumerate(zip(rows_a5, fu_all)):
        ctx = f"tab:app-fusion row {idx} ({hw_tok} {prec} {fab['label']})"
        check_contains(row[0], hw_tok, ctx)
        check_contains(row[1], prec, ctx)
        check_fusion_config(row[2], fab, ctx)
        p = fab["partitions"]
        assert int(nums(row[3])[0]) == p
        gb, gib = nums(row[4])[0], nums(row[4])[1]
        check_close(gb, fab["peak_gb"], 0.02, ctx + " peak_gb")
        check_close(gib, fab["peak_gb"] / 1.073741824, 0.02, ctx + " peak_gib")
        tol_s = 0.02 if fab["gpu_busy_ms"]["median"] > 100000 else 0.002
        fab_gpu = fab["gpu_busy_ms"]["median"] / 1000.0
        fab_exec = fab["exec_ms"]["median"] / 1000.0
        check_close(nums(row[5])[0], fab_gpu, tol_s, ctx + " fab_gpu")
        check_close(nums(row[6])[0], fab_exec, tol_s, ctx + " fab_exec")
        check_close(nums(row[7])[0], fab["sat_pct"]["median"], 0.02, ctx + " sat")
        if nv is not None:
            nv_gpu = nv["gpu_busy_ms"]["median"] / 1000.0
            nv_exec = nv["exec_ms"]["median"] / 1000.0
            nv_gpu_nums = nums(row[8])
            nv_exec_nums = nums(row[9])
            check_close(nv_gpu_nums[0], nv_gpu, tol_s, ctx + " nv_gpu")
            check_close(nv_exec_nums[0], nv_exec, tol_s, ctx + " nv_exec")
            if nv_ieee is not None:
                check_close(nv_gpu_nums[1], nv_ieee["gpu_busy_ms"]["median"] / 1000.0, tol_s, ctx + " nv_ieee_gpu")
                check_close(nv_exec_nums[1], nv_ieee["exec_ms"]["median"] / 1000.0, tol_s, ctx + " nv_ieee_exec")
            pcts = nums(row[10])
            check_close(pcts[0], 100.0 * nv_gpu / fab_gpu, 0.08, ctx + " vs_nv_gpu")
            if idx == 16:
                check_close(pcts[1], boris_pct, 0.05, ctx + " boris_pct")
            check_close(pcts[-1], 100.0 * nv_exec / fab_exec, 0.08, ctx + " vs_nv_exec")

    # Verify Table 7 (tab:fusion-synth) — 8 rows including row keys & IEEE notes
    rows_t6 = parse_table_rows(tex_files["06-fusion-containment.tex"], "tab:fusion-synth")
    assert len(rows_t6) == 8, f"tab:fusion-synth expected 8 rows, got {len(rows_t6)}"
    t6_pick = [fu_all[0], fu_all[3], fu_all[5], fu_all[6], fu_all[11], fu_all[12], fu_all[15], fu_all[16]]
    for idx, (row, (kind, hw_tok, prec, fab, nv, nv_ieee)) in enumerate(zip(rows_t6, t6_pick)):
        ctx = f"tab:fusion-synth row {idx} ({hw_tok} {prec} {fab['label']})"
        check_contains(row[0], hw_tok, ctx)
        check_contains(row[1], prec, ctx)
        check_fusion_config(row[2], fab, ctx)
        fab_gpu = fab["gpu_busy_ms"]["median"] / 1000.0
        fab_exec = fab["exec_ms"]["median"] / 1000.0
        tol_s = 0.02
        check_close(nums(row[4])[0], fab_gpu, tol_s, ctx + " fab_gpu")
        check_close(nums(row[4])[1], fab_exec, tol_s, ctx + " fab_exec")
        if nv is not None:
            nv_gpu = nv["gpu_busy_ms"]["median"] / 1000.0
            nv_exec = nv["exec_ms"]["median"] / 1000.0
            check_close(nums(row[5])[0], nv_gpu, tol_s, ctx + " nv_gpu")
            check_close(nums(row[5])[1], nv_exec, tol_s, ctx + " nv_exec")
            check_close(nums(row[6])[0], 100.0 * nv_gpu / fab_gpu, 0.08, ctx + " vs_nv_gpu")
            check_close(nums(row[6])[1], 100.0 * nv_exec / fab_exec, 0.08, ctx + " vs_nv_exec")
        if nv_ieee is not None:
            note_pcts = nums(row[7])
            check_close(note_pcts[0], 100.0 * nv_ieee["gpu_busy_ms"]["median"] / fab["gpu_busy_ms"]["median"], 0.08, ctx + " ieee_gpu_pct")
            check_close(note_pcts[1], 100.0 * nv_ieee["exec_ms"]["median"] / fab["exec_ms"]["median"], 0.08, ctx + " ieee_exec_pct")

    # Verify Figure 4 TikZ coordinates — exact (x, y) pairs and point counts
    fig4_plots = parse_tikz_plots(tex_files["06-fusion-containment.tex"], "fig:fusion-scaling")
    assert len(fig4_plots) == 4, f"fig:fusion-scaling expected 4 plots, got {len(fig4_plots)}"
    f4a = [("M1", fu_all[0][3]), ("M5 32c", fu_all[1][3]), ("RTX 5070", fu_all[4][3]), ("1x B300", fu_all[7][3])]
    check_series(fig4_plots[0], [(x, f["gpu_busy_ms"]["median"] / 1000.0) for x, f in f4a], 0.002, "fig4a gpu")
    check_series(fig4_plots[1], [(x, f["exec_ms"]["median"] / 1000.0) for x, f in f4a], 0.002, "fig4a exec")

    f4b = [
        ("5070 f32", fu_all[5]),
        ("5070 f64", fu_all[6]),
        ("B300 359G", fu_all[11]),
        ("B300 1.7TB", fu_all[12]),
        ("B300 23G", fu_all[15]),
        ("B300 1.1TB", fu_all[16]),
    ]
    check_series(
        fig4_plots[2],
        [(x, 100.0 * row[4]["gpu_busy_ms"]["median"] / row[3]["gpu_busy_ms"]["median"]) for x, row in f4b],
        0.05,
        "fig4b gpu",
    )
    check_series(
        fig4_plots[3],
        [(x, 100.0 * row[4]["exec_ms"]["median"] / row[3]["exec_ms"]["median"]) for x, row in f4b],
        0.05,
        "fig4b exec",
    )

    # -------------------------------------------------------------------------
    # Verify required Rev. 2 prose tokens
    # -------------------------------------------------------------------------
    bib_text = (tex_dir / "references.bib").read_text(encoding="utf-8")
    for token in [
        "faber 1.33.0",
        "403.92",
        "415.5",
        "15.13",
        "13.24",
        "2.691",
        "2.951",
        "2.702",
        "7,967",
        "2,872",
        "5,095",
        "0.97 simulated days",
        "204.75",
        "656.11",
        "84.78",
        "640.37",
        "81.67",
        "95.88",
        "Seppo",
    ]:
        if token not in tex_blob and token not in bib_text:
            raise SystemExit(f"error: expected Rev. 2 token '{token}' missing from Paper 01 sources")

    # -------------------------------------------------------------------------
    # If PDF provided, verify extracted PDF text
    # -------------------------------------------------------------------------
    if args.pdf is not None:
        txt = subprocess.check_output(["pdftotext", str(args.pdf), "-"], text=True)
        if "??" in txt:
            raise SystemExit("error: unresolved LaTeX reference ('??') found in extracted PDF text")
        for bad in ["1.33.0-pre", "c04070f45723", "Zafar", "Simppa Sipil", "0.0014", "5,867", "570--860"]:
            if bad in txt:
                raise SystemExit(f"error: forbidden stale/erroneous token '{bad}' found in built PDF text")
        for token in [
            "Paper 01",
            "Faber Language Project",
            "faber 1.33.0",
            "403.92",
            "15.13",
            "13.24",
            "2.691",
            "2.951",
            "2.702",
            "7,967",
            "0.97",
            "204.75",
            "656.11",
            "84.78",
            "Seppo",
        ]:
            if token not in txt:
                raise SystemExit(f"error: expected token '{token}' missing from built PDF text")

    print(
        "[verify-receipts] Verified all 9 tables (121 rows, row keys + IEEE/halo/oracle invariants) "
        "and 4 figures (24 pinned-receipt TikZ series + 1 documented 1.31.0 reference series) "
        "against all 14 v1.33.0 receipts + archived B300 ExLlamaV3 receipt."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
