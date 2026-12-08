#!/usr/bin/env python3
"""Verify Paper 01 Rev. 2 tables, TikZ plots, and prose against all 14 v1.33.0 JSON receipts."""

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


def parse_table_rows(tex: str, label: str) -> list[list[str]]:
    for m in re.finditer(r"\\begin\{table\}.*?\\end\{table\}", tex, flags=re.S):
        blk = m.group(0)
        if f"\\label{{{label}}}" in blk:
            tm = re.search(r"\\begin\{tabular\}.*?\\midrule(.*?)\\bottomrule", blk, flags=re.S)
            if not tm:
                raise SystemExit(f"error: could not parse tabular body for {label}")
            rows = []
            for raw_line in tm.group(1).splitlines():
                line = raw_line.strip()
                if not line or line.startswith("%") or line == r"\midrule":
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

    # -------------------------------------------------------------------------
    # Verify EXL3 SASS audit & Metal STREAM anchors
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

    # Build EXL3 receipt lookup maps
    exl_m1_map = {(r["rows"], r["layers"]): r for r in exl_metal["apple_m1"]["exl3_metal"]}
    exl_m5_map = {(r["rows"], r["layers"]): r for r in exl_metal["apple_m5_max"]["exl3_metal"]}
    exl_rtx_fab = {(r["rows"], r["layers"]): r for r in exl_rtx["exl3"]["faber"]}
    exl_rtx_nv = {(r["rows"], r["layers"]): r for r in exl_rtx["exl3"]["nvcc_default"]["rows"]}
    exl_rtx_r32 = {(r["rows"], r["layers"]): r for r in exl_rtx["exl3"]["nvcc_reg32"]["rows"]}
    def exl_norm_rows(rows: int) -> int:
        return 1048320 if rows == 1048576 else rows

    exl_rtx_exl_s0 = {(exl_norm_rows(r["rows"]), r["layers"]): r for r in exl_rtx["exl3"]["exllamav3"]["rows"] if r["shape"] == 0}
    exl_rtx_exl_s3 = {(exl_norm_rows(r["rows"]), r["layers"]): r for r in exl_rtx["exl3"]["exllamav3"]["rows"] if r["shape"] == 3}

    exl_b300_fab = {(r["rows"], r["layers"], r["partitions"]): r for r in exl_b300["exl3"]["faber"]}
    exl_b300_nv = {(r["rows"], r["layers"], r["partitions"]): r for r in exl_b300["exl3"]["nvcc_default"]["rows"]}
    exl_b300_r32 = {(r["rows"], r["layers"], r["partitions"]): r for r in exl_b300["exl3"]["nvcc_reg32"]["rows"]}
    exl_b300_arch = {(r["label"], r["partitions"]): r for r in exl_arch["exllamav3"]["runs"]}

    # Verify Table A.1 (tab:app-exl3-edge) — all 16 rows
    rows_a1 = parse_table_rows(tex_files["appendix-a-tables.tex"], "tab:app-exl3-edge")
    assert len(rows_a1) == 16, f"tab:app-exl3-edge expected 16 rows, got {len(rows_a1)}"
    for idx, row in enumerate(rows_a1):
        hw = strip_tex(row[0])
        shape_n = nums(row[1])
        N, L = int(shape_n[0]), int(shape_n[1])
        moved = nums(row[2])[0]
        loop_ms = nums(row[3])[0]
        exec_ms = nums(row[4])[0]
        bw_l, bw_e = nums(row[5])[0], nums(row[5])[1]
        if "Apple M1" in hw:
            rec = exl_m1_map[(N, L)]
            stream = m1_stream
        elif "M5 Max" in hw:
            rec = exl_m5_map[(N, L)]
            stream = m5_stream
        else:
            rec = exl_rtx_fab[(N, L)]
            stream = None
        ctx = f"tab:app-exl3-edge row {idx} ({hw} {N}x{L})"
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
    for idx, row in enumerate(rows_a2):
        sh = strip_tex(row[0])
        sh_nums = nums(sh)
        N = 16384 if "16K" in sh else 1048320
        L = int(sh_nums[1])
        P = int(nums(row[1])[0])
        rec = exl_b300_fab[(N, L, P)]
        ctx = f"tab:app-exl3-b300 row {idx} ({N}x{L} P={P})"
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

    # Verify Table 3 (tab:exl3-synth) — 12 rows
    rows_t3 = parse_table_rows(tex_files["03-exl3.tex"], "tab:exl3-synth")
    assert len(rows_t3) == 12, f"tab:exl3-synth expected 12 rows, got {len(rows_t3)}"
    t3_expected = [
        (exl_m1_map[(262144, 1)], None, None, 1.0),
        (exl_m5_map[(1048320, 2)], None, None, 1.0),
        (exl_rtx_fab[(16384, 32)], exl_rtx_nv[(16384, 32)], exl_rtx_exl_s0[(16384, 32)]["real_gb_per_s"], 1.0),
        (exl_rtx_fab[(1048320, 1)], exl_rtx_nv[(1048320, 1)], exl_rtx_exl_s0[(1048320, 1)]["real_gb_per_s"], 1.0),
        (exl_b300_fab[(16384, 32, 1)], exl_b300_nv[(16384, 32, 1)], exl_b300_arch[("16Kx16Kx32", 1)]["real_tbs"], 1000.0),
        (exl_b300_fab[(16384, 32, 8)], exl_b300_nv[(16384, 32, 8)], exl_b300_arch[("16Kx16Kx32", 8)]["real_tbs"], 1000.0),
        (exl_b300_fab[(16384, 128, 8)], exl_b300_nv[(16384, 128, 8)], exl_b300_arch[("16Kx16Kx128", 8)]["real_tbs"], 1000.0),
        (exl_b300_fab[(1048320, 4, 1)], exl_b300_nv[(1048320, 4, 1)], exl_b300_arch[("34.4GB_68.7B", 1)]["real_tbs"], 1000.0),
        (exl_b300_fab[(1048320, 16, 1)], exl_b300_nv[(1048320, 16, 1)], exl_b300_arch[("137.4GB_275B", 1)]["real_tbs"], 1000.0),
        (exl_b300_fab[(1048320, 40, 2)], exl_b300_nv[(1048320, 40, 2)], exl_b300_arch[("343.7GB_687B", 2)]["real_tbs"], 1000.0),
        (exl_b300_fab[(1048320, 80, 4)], exl_b300_nv[(1048320, 80, 4)], exl_b300_arch[("687.4GB_1.37T", 4)]["real_tbs"], 1000.0),
        (exl_b300_fab[(1048320, 224, 8)], exl_b300_nv[(1048320, 224, 8)], exl_b300_arch[("1.92TB_3.85T", 8)]["real_tbs"], 1000.0),
    ]
    for idx, (row, (fab, nv, exl_val, div)) in enumerate(zip(rows_t3, t3_expected)):
        ctx = f"tab:exl3-synth row {idx}"
        check_close(nums(row[2])[0], fab["gbs_loop"] / div, 0.02, ctx + " loop")
        check_close(nums(row[3])[0], fab["gbs_exec"] / div, 0.02, ctx + " exec")
        if nv is not None:
            check_close(nums(row[4])[0], nv["real_gb_per_s"] / div, 0.02, ctx + " nvcc")
            check_close(nums(row[5])[0], exl_val, 0.02, ctx + " exl3")
            pcts = nums(row[6])
            check_close(pcts[0], 100.0 * fab["gbs_loop"] / nv["real_gb_per_s"], 0.15, ctx + " pct_l")
            if len(pcts) > 1:
                check_close(pcts[1], 100.0 * fab["gbs_exec"] / nv["real_gb_per_s"], 0.15, ctx + " pct_e")

    # Verify Figure 1 TikZ coordinates (matched L per tick!)
    fig1_plots = parse_tikz_plots(tex_files["03-exl3.tex"], "fig:exl3-scaling")
    assert len(fig1_plots) == 6, f"fig:exl3-scaling expected 6 plots, got {len(fig1_plots)}"
    f1a_shapes = [
        exl_m1_map[(262144, 1)],
        exl_m5_map[(1048320, 2)],
        exl_rtx_fab[(1048320, 1)],
        exl_b300_fab[(1048320, 16, 1)],
        exl_b300_fab[(1048320, 40, 2)],
        exl_b300_fab[(1048320, 80, 4)],
        exl_b300_fab[(1048320, 224, 8)],
    ]
    for i, rec in enumerate(f1a_shapes):
        check_close(fig1_plots[0][i][1], rec["gbs_loop"], 0.02, f"fig1a loop[{i}]")
        check_close(fig1_plots[1][i][1], rec["gbs_exec"], 0.02, f"fig1a exec[{i}]")
    f1b_keys = [
        ((1048320, 16, 1), ("137.4GB_275B", 1)),
        ((1048320, 40, 2), ("343.7GB_687B", 2)),
        ((1048320, 80, 4), ("687.4GB_1.37T", 4)),
        ((1048320, 224, 8), ("1.92TB_3.85T", 8)),
    ]
    for i, (k_fab, k_arch) in enumerate(f1b_keys):
        check_close(fig1_plots[2][i][1], exl_b300_arch[k_arch]["real_tbs"], 0.01, f"fig1b exl3[{i}]")
        check_close(fig1_plots[3][i][1], exl_b300_fab[k_fab]["gbs_loop"] / 1000.0, 0.002, f"fig1b loop[{i}]")
        check_close(fig1_plots[4][i][1], exl_b300_nv[k_fab]["real_gb_per_s"] / 1000.0, 0.002, f"fig1b nvcc[{i}]")
        check_close(fig1_plots[5][i][1], exl_b300_fab[k_fab]["gbs_exec"] / 1000.0, 0.002, f"fig1b exec[{i}]")

    # -------------------------------------------------------------------------
    # Verify NVLink Stencil tables (tab:app-stencil, tab:stencil-synth) & Fig 2
    # -------------------------------------------------------------------------
    st_rows_exp = [
        ("cpu", st_cpu["nvlink_stencil_cpu"][0], None, None, None),
        ("cpu", st_cpu["nvlink_stencil_cpu"][1], None, None, None),
        ("cpu", st_cpu["nvlink_stencil_cpu"][2], None, None, None),
        ("rtx", st_rtx["nvlink_stencil"]["faber"][0], st_rtx["nvlink_stencil"]["nvcc"]["rows"][0],
         next(r for r in st_rtx["nvlink_stencil"]["pytorch"] if r["rows"] == 1024 and r["compiled"]),
         next(r for r in st_rtx["nvlink_stencil"]["pytorch"] if r["rows"] == 1024 and not r["compiled"])),
        ("rtx", st_rtx["nvlink_stencil"]["faber"][1], st_rtx["nvlink_stencil"]["nvcc"]["rows"][1],
         next(r for r in st_rtx["nvlink_stencil"]["pytorch"] if r["rows"] == 4096 and r["compiled"]),
         next(r for r in st_rtx["nvlink_stencil"]["pytorch"] if r["rows"] == 4096 and not r["compiled"])),
        ("rtx", st_rtx["nvlink_stencil"]["faber"][2], st_rtx["nvlink_stencil"]["nvcc"]["rows"][2], None, None),
        ("a100", st_a100["nvlink_stencil"]["faber"][0], st_a100["nvlink_stencil"]["nvcc"]["rows"][0],
         next(r for r in st_a100["nvlink_stencil"]["pytorch"] if r["partitions"] == 1 and r["compiled"]), None),
        ("a100", st_a100["nvlink_stencil"]["faber"][1], st_a100["nvlink_stencil"]["nvcc"]["rows"][1],
         next(r for r in st_a100["nvlink_stencil"]["pytorch"] if r["partitions"] == 2 and r["compiled"]),
         next(r for r in st_a100["nvlink_stencil"]["pytorch"] if r["partitions"] == 2 and not r["compiled"])),
    ]
    for p in [1, 2, 4, 8]:
        st_rows_exp.append((
            "b300",
            next(r for r in st_b300["nvlink_stencil"]["faber"] if r["partitions"] == p),
            next(r for r in st_b300["nvlink_stencil"]["nvcc"]["rows"] if r["partitions"] == p),
            next(r for r in st_b300["nvlink_stencil"]["pytorch"] if r["partitions"] == p and r["compiled"]),
            next(r for r in st_b300["nvlink_stencil"]["pytorch"] if r["partitions"] == p and not r["compiled"]),
        ))

    rows_a3 = parse_table_rows(tex_files["appendix-a-tables.tex"], "tab:app-stencil")
    assert len(rows_a3) == 12, f"tab:app-stencil expected 12 rows, got {len(rows_a3)}"
    for idx, (row, (kind, fab, nv, pt_c, pt_e)) in enumerate(zip(rows_a3, st_rows_exp)):
        ctx = f"tab:app-stencil row {idx} ({kind})"
        if kind == "cpu":
            check_close(nums(row[4])[0], fab["exec_ms"]["median"], 0.002, ctx + " cpu_exec")
            check_close(nums(row[5])[0], fab["gcells_exec"], 0.02, ctx + " cpu_gcells")
            check_close(nums(row[6])[0], fab["eff_gbs_exec"], 0.15, ctx + " cpu_bw")
        else:
            check_close(nums(row[3])[0], fab["loop_gpu_ms"]["median"], 0.002, ctx + " loop_ms")
            check_close(nums(row[4])[0], fab["exec_ms"]["median"], 0.002, ctx + " exec_ms")
            gc_l, gc_e = nums(row[5])[0], nums(row[5])[1]
            check_close(gc_l, fab["gcells_loop"], 0.15, ctx + " gcells_l")
            check_close(gc_e, fab["gcells_exec"], 0.15, ctx + " gcells_e")
            bw_l, bw_e = nums(row[6])[0], nums(row[6])[1]
            check_close(bw_l, fab["gcells_loop"] * 16.0, 0.25, ctx + " bw_l")
            check_close(bw_e, fab["gcells_exec"] * 16.0, 0.25, ctx + " bw_e")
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

    # Verify Table 4 (tab:stencil-synth) — 11 rows
    rows_t4 = parse_table_rows(tex_files["04-nvlink-stencil.tex"], "tab:stencil-synth")
    assert len(rows_t4) == 11, f"tab:stencil-synth expected 11 rows, got {len(rows_t4)}"
    for idx, (row, (kind, fab, nv, pt_c, pt_e)) in enumerate(zip(rows_t4, st_rows_exp[1:])):
        ctx = f"tab:stencil-synth row {idx} ({kind})"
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

    # Verify Figure 2 TikZ coordinates
    fig2_plots = parse_tikz_plots(tex_files["04-nvlink-stencil.tex"], "fig:stencil-scaling")
    assert len(fig2_plots) == 8, f"fig:stencil-scaling expected 8 plots, got {len(fig2_plots)}"
    for i, (_, fab, nv, pt_c, pt_e) in enumerate(st_rows_exp[8:]):
        check_close(fig2_plots[1][i][1], fab["loop_gpu_ms"]["median"], 0.002, f"fig2a loop[{i}]")
        check_close(fig2_plots[2][i][1], fab["exec_ms"]["median"], 0.002, f"fig2a exec[{i}]")
        check_close(fig2_plots[3][i][1], fab["gcells_loop"], 0.02, f"fig2b loop_gc[{i}]")
        check_close(fig2_plots[4][i][1], pt_c["gcells_per_s"], 0.02, f"fig2b ptc_gc[{i}]")
        check_close(fig2_plots[5][i][1], nv["gcells_per_s"], 0.02, f"fig2b nv_gc[{i}]")
        check_close(fig2_plots[6][i][1], fab["gcells_exec"], 0.02, f"fig2b exec_gc[{i}]")
        check_close(fig2_plots[7][i][1], pt_e["gcells_per_s"], 0.02, f"fig2b pte_gc[{i}]")

    # -------------------------------------------------------------------------
    # Verify Global Flood tables (tab:app-gf, tab:gf-synth) & Fig 3
    # -------------------------------------------------------------------------
    assert gf_rtx["global_flood"]["nvcc"]["forcing_mode"] == "dynamic_crust_flip"
    assert abs(gf_rtx["global_flood"]["nvcc"]["forcing_self_test"]["max_rel_err"] - 9.445e-15) < 1e-16
    assert gf_a100["global_flood"]["nvcc"]["forcing_mode"] == "fixed_spin_pre_fix"
    assert gf_b300["global_flood"]["nvcc"]["forcing_mode"] == "fixed_spin_pre_fix"

    def gf_bundle(doc: dict, tier: str) -> list[tuple]:
        gf = doc["global_flood"]
        nv_map = {r["n"]: r for r in gf["nvcc"]["rows"]}
        ptc_map = {r["n"]: r for r in gf["pytorch"] if r["compiled"]}
        pte_map = {r["n"]: r for r in gf["pytorch"] if not r["compiled"]}
        out = []
        for r in gf["faber"]:
            n = r["n"]
            assert r["verification"]["final_mass_error_ppb"] == 0
            out.append((tier, r, nv_map.get(n), ptc_map.get(n), pte_map.get(n)))
        return out

    gf_all = [("cpu", r, None, None, None) for r in gf_cpu["global_flood_cpu"]]
    gf_all += gf_bundle(gf_rtx, "rtx")
    gf_all += gf_bundle(gf_a100, "a100")
    gf_all += gf_bundle(gf_b300, "b300")

    rows_a4 = parse_table_rows(tex_files["appendix-a-tables.tex"], "tab:app-gf")
    assert len(rows_a4) == 18, f"tab:app-gf expected 18 rows, got {len(rows_a4)}"
    for idx, (row, (kind, fab, nv, pt_c, pt_e)) in enumerate(zip(rows_a4, gf_all)):
        ctx = f"tab:app-gf row {idx} ({kind} C{fab['n']})"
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
            if pt_e is not None and pt_e.get("status") == "ok":
                pte_ms, pte_gb = nums(row[8])[0], nums(row[8])[1]
                check_close(pte_ms, pt_e["gpu_ms_median"], 0.002, ctx + " pte_ms")
                check_close(pte_gb, pt_e["peak_gb"], 0.002, ctx + " pte_gb")
            else:
                assert "OOM" in row[8], f"{ctx} expected OOM"
            check_close(nums(row[9])[0], nv["gpu_ms_median"] / fab["exec_ms"]["median"], 0.015, ctx + " vs_nvcc")
            check_close(nums(row[10])[0], pt_c["gpu_ms_median"] / fab["exec_ms"]["median"], 0.015, ctx + " vs_ptc")

    # Verify Table 5 (tab:gf-synth) — 8 rows
    rows_t5 = parse_table_rows(tex_files["05-global-flood.tex"], "tab:gf-synth")
    assert len(rows_t5) == 8, f"tab:gf-synth expected 8 rows, got {len(rows_t5)}"
    t5_pick = [gf_all[2], gf_all[5], gf_all[6], gf_all[7], gf_all[9], gf_all[11], gf_all[15], gf_all[17]]
    for idx, (row, (kind, fab, nv, pt_c, pt_e)) in enumerate(zip(rows_t5, t5_pick)):
        ctx = f"tab:gf-synth row {idx} ({kind} C{fab['n']})"
        if kind == "cpu":
            check_close(nums(row[3])[0], fab["exec_ms"]["median"], 0.02, ctx + " cpu_exec")
        else:
            tol_ms = 0.15 if fab["exec_ms"]["median"] > 1000 else 0.02
            check_close(nums(row[2])[0], fab["loop_gpu_ms"]["median"], tol_ms, ctx + " loop_ms")
            check_close(nums(row[3])[0], fab["exec_ms"]["median"], tol_ms, ctx + " exec_ms")
            check_close(nums(row[4])[0], nv["gpu_ms_median"], tol_ms, ctx + " nv_ms")
            check_close(nums(row[5])[0], pt_c["gpu_ms_median"], tol_ms, ctx + " ptc_ms")
            if pt_e is not None and pt_e.get("status") == "ok":
                check_close(nums(row[6])[0], pt_e["gpu_ms_median"], tol_ms, ctx + " pte_ms")
            else:
                assert "OOM" in row[6]
            check_close(nums(row[7])[0], nv["gpu_ms_median"] / fab["exec_ms"]["median"], 0.015, ctx + " vs_nvcc")
            check_close(nums(row[8])[0], pt_c["gpu_ms_median"] / fab["exec_ms"]["median"], 0.015, ctx + " vs_ptc")

    # Verify Figure 3 TikZ coordinates
    fig3_plots = parse_tikz_plots(tex_files["05-global-flood.tex"], "fig:gf-scaling")
    assert len(fig3_plots) == 7, f"fig:gf-scaling expected 7 plots, got {len(fig3_plots)}"
    for i, (_, fab, nv, pt_c, pt_e) in enumerate(gf_all[12:]):
        check_close(fig3_plots[0][i][1], nv["peak_gb"], 0.02, f"fig3a nv_gb[{i}]")
        check_close(fig3_plots[1][i][1], fab["peak_gb"], 0.02, f"fig3a fab_gb[{i}]")
        check_close(fig3_plots[2][i][1], pt_c["peak_gb"], 0.02, f"fig3a ptc_gb[{i}]")
        if pt_e is not None and pt_e.get("status") == "ok":
            check_close(fig3_plots[3][i][1], pt_e["peak_gb"], 0.02, f"fig3a pte_gb[{i}]")
        else:
            assert fig3_plots[3][i][1] == 0.0
    f3b = [gf_all[2], gf_all[7], gf_all[17], gf_all[11]]
    for i, (_, fab, _, _, _) in enumerate(f3b):
        check_close(fig3_plots[4][i][1], fab["mcells_exec"], 0.02, f"fig3b fab[{i}]")
    for i, (_, _, nv, pt_c, _) in enumerate(f3b[1:]):
        check_close(fig3_plots[5][i][1], nv["mcells_per_s"], 0.02, f"fig3b nv[{i}]")
        check_close(fig3_plots[6][i][1], pt_c["mcells_per_s"], 0.02, f"fig3b ptc[{i}]")

    # -------------------------------------------------------------------------
    # Verify Fusion Containment tables (tab:app-fusion, tab:fusion-synth) & Fig 4
    # -------------------------------------------------------------------------
    fu_b300_nv_f32 = {r["label"]: r for r in fu_b300["fusion_containment"]["nvcc_f32_fast_math"]["runs"]}
    fu_b300_nv_f64 = {r["label"]: r for r in fu_b300["fusion_containment"]["nvcc_f64"]["runs"]}

    fu_all = [
        ("m1", fu_metal["apple_m1"]["fusion_metal"][0], None),
        ("m5", fu_metal["apple_m5_max"]["fusion_metal"][0], None),
        ("m5", fu_metal["apple_m5_max"]["fusion_metal"][1], None),
        ("m5", fu_metal["apple_m5_max"]["fusion_metal"][2], None),
        ("rtx_f32", fu_rtx["fusion_containment"]["faber_f32"][0], fu_rtx["fusion_containment"]["nvcc_f32_fast_math"]["runs"][0]),
        ("rtx_f32", fu_rtx["fusion_containment"]["faber_f32"][1], fu_rtx["fusion_containment"]["nvcc_f32_fast_math"]["runs"][1]),
        ("rtx_f64", fu_rtx["fusion_containment"]["faber_f64"][0], fu_rtx["fusion_containment"]["nvcc_f64"]["runs"][0]),
    ]
    for r in fu_b300["fusion_containment"]["faber_f32"]:
        fu_all.append(("b300_f32", r, fu_b300_nv_f32.get(r["label"])))
    for r in fu_b300["fusion_containment"]["faber_f64"]:
        fu_all.append(("b300_f64", r, fu_b300_nv_f64.get(r["label"])))

    rows_a5 = parse_table_rows(tex_files["appendix-a-tables.tex"], "tab:app-fusion")
    assert len(rows_a5) == 17, f"tab:app-fusion expected 17 rows, got {len(rows_a5)}"
    for idx, (row, (kind, fab, nv)) in enumerate(zip(rows_a5, fu_all)):
        ctx = f"tab:app-fusion row {idx} ({kind} {fab['label']})"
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
            check_close(nums(row[8])[0], nv_gpu, tol_s, ctx + " nv_gpu")
            check_close(nums(row[9])[0], nv_exec, tol_s, ctx + " nv_exec")
            pcts = nums(row[10])
            check_close(pcts[0], 100.0 * nv_gpu / fab_gpu, 0.08, ctx + " vs_nv_gpu")
            exec_pct = pcts[-1]
            check_close(exec_pct, 100.0 * nv_exec / fab_exec, 0.08, ctx + " vs_nv_exec")

    # Verify Table 6 (tab:fusion-synth) — 8 rows
    rows_t6 = parse_table_rows(tex_files["06-fusion-containment.tex"], "tab:fusion-synth")
    assert len(rows_t6) == 8, f"tab:fusion-synth expected 8 rows, got {len(rows_t6)}"
    t6_pick = [fu_all[0], fu_all[3], fu_all[5], fu_all[6], fu_all[11], fu_all[12], fu_all[15], fu_all[16]]
    for idx, (row, (kind, fab, nv)) in enumerate(zip(rows_t6, t6_pick)):
        ctx = f"tab:fusion-synth row {idx} ({kind} {fab['label']})"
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

    # Verify Figure 4 TikZ coordinates
    fig4_plots = parse_tikz_plots(tex_files["06-fusion-containment.tex"], "fig:fusion-scaling")
    assert len(fig4_plots) == 4, f"fig:fusion-scaling expected 4 plots, got {len(fig4_plots)}"
    f4a = [fu_all[0][1], fu_all[1][1], fu_all[4][1], fu_all[7][1]]
    for i, fab in enumerate(f4a):
        check_close(fig4_plots[0][i][1], fab["gpu_busy_ms"]["median"] / 1000.0, 0.002, f"fig4a gpu[{i}]")
        check_close(fig4_plots[1][i][1], fab["exec_ms"]["median"] / 1000.0, 0.002, f"fig4a exec[{i}]")
    f4b = [fu_all[5], fu_all[6], fu_all[11], fu_all[12], fu_all[15], fu_all[16]]
    for i, (_, fab, nv) in enumerate(f4b):
        check_close(fig4_plots[2][i][1], 100.0 * nv["gpu_busy_ms"]["median"] / fab["gpu_busy_ms"]["median"], 0.05, f"fig4b gpu[{i}]")
        check_close(fig4_plots[3][i][1], 100.0 * nv["exec_ms"]["median"] / fab["exec_ms"]["median"], 0.05, f"fig4b exec[{i}]")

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
        "[verify-receipts] Verified all 9 tables (121 rows) and 4 figures (25 TikZ series) "
        "against all 14 v1.33.0 receipts + archived B300 ExLlamaV3 receipt."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
