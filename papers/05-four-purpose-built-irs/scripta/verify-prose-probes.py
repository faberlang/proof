#!/usr/bin/env python3
"""Check Paper 05 IR schemas, target profiles, cache integrity, selected
acceptance and refusal cases, and mock plugin handshakes against Faber 1.45.0.
Report optional emitters that are unavailable separately from feature behavior.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path


def run(
    cmd: list[str],
    *,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=cwd)


unavailable_probes: list[str] = []


def assert_res(
    label: str,
    res: subprocess.CompletedProcess[str],
    *,
    rc: int,
    must_contain: list[str] | None = None,
) -> None:
    combined = res.stdout + "\n" + res.stderr
    # An optional external emitter may be absent from the release installation.
    # Assert its precise absence for each input; retain the original content or
    # refusal assertions below for installations that provide the emitter.
    optional = {"emit-sexp": "sexp", "fma-sexp": "sexp", "sexp-i128": "sexp",
                "stablehlo-emit": "stablehlo", "stablehlo-main-refusal": "stablehlo",
                "stablehlo-hostfn-refusal": "stablehlo", "stablehlo-string-refusal": "stablehlo",
                "metal-text": "metal-text", "f64-metal-text": "metal-text"}
    if label in optional and res.returncode == 69:
        expected = f"no executable `faber-emit-{optional[label]}`"
        if expected not in combined:
            raise AssertionError(f"[{label}] unexpected unavailable diagnostic: {combined}")
        unavailable_probes.append(label)
        return
    if res.returncode != rc:
        raise AssertionError(
            f"[{label}] expected exit {rc}, got {res.returncode}\n"
            f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
        )
    for needle in must_contain or []:
        if needle not in combined:
            raise AssertionError(
                f"[{label}] missing expected substring {needle!r}\n"
                f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
            )


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def write_plugin(bindir: Path, name: str, body: str) -> Path:
    path = bindir / f"faber-emit-{name}"
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def extract_kir_target_json(kir_sexp: str) -> dict:
    m = re.search(r'\("target"\s+\(string\s+"(\{(?:\\.|[^"\\])*\})"\)\)', kir_sexp)
    if not m:
        raise AssertionError("could not find embedded KIR target JSON string in emitted S-expression")
    raw_json = json.loads(f'"{m.group(1)}"')
    return json.loads(raw_json)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faber", type=Path, required=True)
    parser.add_argument("--paper-dir", type=Path, required=True)
    args = parser.parse_args()

    faber = str(args.faber)
    examples = args.paper_dir / "examples"
    ex1 = examples / "01_hir_mir_pipeline.fab"
    ex2 = examples / "02_air_autodiff.fab"
    ex3 = examples / "03_kir_kernel_profiles.fab"
    ex4 = examples / "04_multi_target_oracle.fab"

    pos_probes = 0
    ref_probes = 0

    with tempfile.TemporaryDirectory(prefix="paper05-probes-") as td:
        tmp = Path(td)

        # 1. Pure multi-target probe (Figures 3 & 4 anchors: HIR schema 173, MIR schema 2, Racket sexp)
        clean_fab = tmp / "clamp_step.fab"
        clean_fab.write_text(
            "@ public\n"
            "fn clamp_step(i16 base, i16 delta) → i32 {\n"
            "    let i32 raw ← base + delta * 2 ∷ i16\n"
            "    if raw ≺ 0 {\n"
            "        return 0\n"
            "    } elif raw ≻ 255 {\n"
            "        return 255\n"
            "    }\n"
            "    return raw\n"
            "}\n",
            encoding="utf-8",
        )
        assert_res(
            "emit-hir",
            run([faber, "emit", "-t", "hir", str(clean_fab)]),
            rc=0,
            must_contain=[
                "+++ sexp hir sha256:7acf0c4a6baf7d8f4a747639e00c05071a0224e305f742cbcdb4bf858e81f8c9",
                "(header 173 12096131061528053179)",
                '"clamp_step.fab"',
            ],
        )
        pos_probes += 1
        assert_res(
            "emit-mir",
            run([faber, "emit", "-t", "mir", str(clean_fab)]),
            rc=0,
            must_contain=["+++ sexp mir", "(schema 2)", "(span ((end 201) (start 52)))"],
        )
        pos_probes += 1
        assert_res(
            "emit-sexp",
            run([faber, "emit", "-t", "sexp", str(clean_fab)]),
            rc=0,
            must_contain=["#lang racket", "(let loop ((p0 'b0))", "(faber-trap (string-append (format"],
        )
        pos_probes += 1

        assert_res("emit-air", run([faber, "emit", "-t", "air", str(ex1)]), rc=0,
                   must_contain=["+++ sexp air", "(schema 1)"])
        assert_res("emit-lir", run([faber, "emit", "-t", "lir", str(ex1)]), rc=0,
                   must_contain=["+++ sexp lir", "(schema 1)"])
        reflection = run([faber, "emit", "-t", "metal", "--reflection", str(ex3)])
        assert_res("metal-reflection", reflection, rc=0)
        metadata = json.loads(reflection.stdout)
        check(metadata["schema_version"] == 1 and metadata["target"] == "metal", "reflection header mismatch")
        resources = metadata["kernels"][0]["resources"]
        check([(r["source_name"], r["role"], r["buffer_byte_len"]) for r in resources] ==
              [("xs", "input", 20), ("scale", "input", 4), ("bias", "input", 4), ("out", "output", 20)],
              f"reflection resources mismatch: {resources}")
        pos_probes += 3

        # 2. In-file HIR --cache and --verify-hir (fresh, stale source, tampered payload)
        cached = tmp / "cached_ex1.fab"
        shutil.copy2(ex1, cached)
        assert_res("hir-cache", run([faber, "emit", "-t", "hir", "--cache", str(cached)]), rc=0)
        check("+++ sexp hir sha256:" in cached.read_text(encoding="utf-8"), "cached file missing +++ sexp hir sha256: section")
        pos_probes += 1
        assert_res("verify-hir-fresh", run([faber, "check", "--verify-hir", str(cached)]), rc=0)
        pos_probes += 1

        stale = tmp / "cached_stale.fab"
        stale.write_text(cached.read_text(encoding="utf-8").replace("delta * 2", "delta * 3"), encoding="utf-8")
        assert_res("verify-hir-stale", run([faber, "check", "--verify-hir", str(stale)]), rc=65,
                   must_contain=["stale portable HIR cache"])
        ref_probes += 1

        tampered = tmp / "cached_tampered.fab"
        tampered.write_text(cached.read_text(encoding="utf-8").replace("cached_ex1.fab", "other.fab"), encoding="utf-8")
        assert_res("verify-hir-tampered", run([faber, "check", "--verify-hir", str(tampered)]), rc=65,
                   must_contain=["cached payload bytes differ"])
        ref_probes += 1

        # 3. AIR placement, advisory JSON schema 2, StableHLO export & refusals
        assert_res("air-json-advisory", run([faber, "check", "--air", "--json", str(ex1)]), rc=0,
                   must_contain=['"schema_version":2'])
        pos_probes += 1

        assert_res("air-check", run([faber, "check", "--deny-warnings", str(ex2)]), rc=0)
        pos_probes += 1

        pure_air = tmp / "pure_air.fab"
        pure_air.write_text(
            "@ faber { lane = \"air\" }\n"
            "@ faber backward \"relu_dot_backward\"\n"
            "@ public\n"
            "fn relu_dot(tensor<f32, [4]> x, tensor<f32, [4]> w) → f32 {\n"
            "    return (x.relu() ⊙ w).sum()\n"
            "}\n",
            encoding="utf-8",
        )
        assert_res(
            "stablehlo-emit",
            run([faber, "emit", "-t", "stablehlo", str(pure_air)]),
            rc=0,
            must_contain=[
                "relu_dot",
                "relu_dot_backward",
                "0x0DA24260",
                '%v12 = "stablehlo.broadcast_in_dim"(%v11)',
                "stablehlo.reduce",
            ],
        )
        pos_probes += 1

        shlo_main = tmp / "shlo_main.fab"
        shlo_main.write_text("main {\n    let i32 x ← 1\n}\n", encoding="utf-8")
        assert_res("stablehlo-main-refusal", run([faber, "emit", "-t", "stablehlo", str(shlo_main)]), rc=65,
                   must_contain=["E1765", "host entry blocks"])
        ref_probes += 1

        shlo_hostfn = tmp / "shlo_hostfn.fab"
        shlo_hostfn.write_text("@ public\nfn f(f32 x) → f32 { return x + 1.0 }\n", encoding="utf-8")
        assert_res("stablehlo-hostfn-refusal", run([faber, "emit", "-t", "stablehlo", str(shlo_hostfn)]), rc=65,
                   must_contain=["E1765", "AIR-lane functions"])
        ref_probes += 1

        shlo_str = tmp / "shlo_str.fab"
        shlo_str.write_text(
            "@ faber { lane = \"air\" }\n"
            "@ public\n"
            "fn f(string s) → string { return s }\n",
            encoding="utf-8",
        )
        assert_res("stablehlo-string-refusal", run([faber, "emit", "-t", "stablehlo", str(shlo_str)]), rc=65,
                   must_contain=["E0002", "UnsupportedType"])
        ref_probes += 1

        nolane = tmp / "nolane.fab"
        nolane.write_text(
            "@ faber backward \"f_bw\"\n"
            "fn f(tensor<f32, [4]> x) → f32 { return x.sum() }\n",
            encoding="utf-8",
        )
        assert_res("air-backward-nolane", run([faber, "check", str(nolane)]), rc=65,
                   must_contain=["E1710"])
        ref_probes += 1

        # 4. KIR 5 target profiles (asserting every Table 5 JSON field & fragment descriptor!) + --deterministic + metal-text + ptx-text
        expected_profiles = [
            ("cranelift", "cranelift", 1, 1024, 32768, False, True, "host-exact", []),
            (
                "metal",
                "metal",
                32,
                1024,
                32768,
                False,
                False,
                "metal-precise-fast",
                [
                    {"elem": "f32", "bits": 32, "acc": "f32", "tier": "default", "shape": {"m": 8, "n": 8, "k": 8}, "precision": "exact"},
                    {"elem": "f32", "bits": 32, "acc": "f32", "tier": "relaxed", "shape": {"m": 8, "n": 8, "k": 8}, "precision": "exact"},
                    {"elem": "f16", "bits": 16, "acc": "f32", "tier": "default", "shape": {"m": 8, "n": 8, "k": 8}, "precision": "exact"},
                ],
            ),
            (
                "nvptx",
                "nvptx-sm80",
                32,
                1024,
                49152,
                False,
                True,
                "libdevice",
                [
                    {"elem": "f32", "bits": 32, "acc": "f32", "tier": "relaxed", "shape": {"m": 16, "n": 8, "k": 8}, "precision": "tf32"},
                    {"elem": "f16", "bits": 16, "acc": "f32", "tier": "default", "shape": {"m": 16, "n": 8, "k": 16}, "precision": "exact"},
                    {"elem": "bf16", "bits": 16, "acc": "f32", "tier": "default", "shape": {"m": 16, "n": 8, "k": 16}, "precision": "exact"},
                    {"elem": "i8", "bits": 8, "acc": "i32", "tier": "default", "shape": {"m": 16, "n": 8, "k": 32}, "precision": "exact"},
                    {"elem": "u8", "bits": 8, "acc": "i32", "tier": "default", "shape": {"m": 16, "n": 8, "k": 32}, "precision": "exact"},
                    {"elem": "i8", "bits": 4, "acc": "i32", "tier": "default", "shape": {"m": 16, "n": 8, "k": 64}, "precision": "exact"},
                    {"elem": "u8", "bits": 4, "acc": "i32", "tier": "default", "shape": {"m": 16, "n": 8, "k": 64}, "precision": "exact"},
                ],
            ),
            (
                "amdgcn",
                "amdgcn-gfx942",
                64,
                1024,
                65536,
                False,
                False,
                "ocml",
                [
                    {"elem": "f32", "bits": 32, "acc": "f32", "tier": "default", "shape": {"m": 16, "n": 16, "k": 4}, "precision": "exact"},
                    {"elem": "f32", "bits": 32, "acc": "f32", "tier": "relaxed", "shape": {"m": 16, "n": 16, "k": 8}, "precision": "xf32"},
                    {"elem": "i8", "bits": 8, "acc": "i32", "tier": "default", "shape": {"m": 16, "n": 16, "k": 32}, "precision": "exact"},
                ],
            ),
            ("wgsl", "wgsl", 1, 256, 16384, True, False, "wgsl-builtins", []),
        ]
        for profile, tid, subg, max_wg, sh_bytes, unif, has_f64, math_lib, exp_frags in expected_profiles:
            res = run([faber, "emit", "-t", "kir", "--kir-target", profile, str(ex3)])
            assert_res(f"kir-profile-{profile}", res, rc=0, must_contain=['("schema" (number 1))', "Bounded"])
            desc = extract_kir_target_json(res.stdout)
            check(desc["schema"] == 1, f"{profile}: schema mismatch: {desc}")
            check(desc["id"] == tid, f"{profile}: id mismatch: {desc}")
            check(desc["subgroup_width"] == subg, f"{profile}: subgroup_width mismatch: {desc}")
            check(desc["max_workgroup"] == max_wg, f"{profile}: max_workgroup mismatch: {desc}")
            check(desc["shared_bytes"] == sh_bytes, f"{profile}: shared_bytes mismatch: {desc}")
            check(desc["uniform_control_required"] is unif, f"{profile}: uniform_control_required mismatch: {desc}")
            check(("float64" in desc["features"]) is has_f64, f"{profile}: float64 mismatch: {desc}")
            check(desc["math_library"] == math_lib, f"{profile}: math_library mismatch: {desc}")
            check(desc["fragments"] == exp_frags, f"{profile}: fragments mismatch: {desc['fragments']} != {exp_frags}")
            pos_probes += 1

        assert_res(
            "kir-deterministic",
            run([faber, "emit", "-t", "kir", "--kir-target", "cranelift", "--deterministic", str(ex3)]),
            rc=0,
            must_contain=["Deterministic"],
        )
        pos_probes += 1

        assert_res("metal-text", run([faber, "emit", "-t", "metal-text", str(ex3)]), rc=0,
                   must_contain=["Generated from KIR by the Metal printer"])
        pos_probes += 1
        assert_res("ptx-text", run([faber, "emit", "-t", "ptx-text", str(ex3)]), rc=0,
                   must_contain=["Generated from KIR by the PTX printer", ".version 7.8", ".target sm_80"])
        pos_probes += 1

        # 5. CLI & artifact-sink refusals (8 CLI + 1 FHIR retired + 1 Release engine)
        assert_res("kir-no-target", run([faber, "emit", "-t", "kir", str(ex3)]), rc=64,
                   must_contain=["--kir-target"])
        assert_res("hir-with-kir-target", run([faber, "emit", "-t", "hir", "--kir-target", "metal", str(ex1)]), rc=64,
                   must_contain=["--kir-target"])
        assert_res("check-kir", run([faber, "check", "-t", "kir", str(ex3)]), rc=64,
                   must_contain=["faber emit"])
        assert_res("build-kir", run([faber, "build", "-t", "kir", str(ex3)]), rc=64,
                   must_contain=["faber emit"])
        assert_res("check-hir", run([faber, "check", "-t", "hir", str(ex1)]), rc=64,
                   must_contain=["faber emit"])
        assert_res("build-mir", run([faber, "build", "-t", "mir", str(ex1)]), rc=64,
                   must_contain=["faber emit"])
        assert_res("cache-with-output", run([faber, "emit", "-t", "hir", "--cache", "-o", str(tmp / "out.fab"), str(cached)]), rc=64)
        assert_res("reflection-refused", run([faber, "emit", "-t", "metal-text", "--reflection", str(ex3)]), rc=64,
                   must_contain=["reflection"])
        ref_probes += 8

        assert_res("fhir-retired", run([faber, "emit", "-t", "fhir", str(ex1)]), rc=65,
                   must_contain=["E0002", "retired"])
        ref_probes += 1

        assert_res("interpreter-refused", run([faber, "run", "--device", "interpreter", str(ex1)]), rc=69,
                   must_contain=["interpreter"])
        ref_probes += 1

        # Host-conditional absent GPU device selection refusal (E0477)
        absent_dev = "cuda" if platform.system() == "Darwin" else "metal"
        assert_res(
            f"device-select-{absent_dev}",
            run([faber, "run", "--device", absent_dev, str(ex3)]),
            rc=69,
            must_contain=["E0477", "no runtime registered"],
        )
        ref_probes += 1

        # f64 kernel profile asymmetry and optional metal-text
        f64_kern = tmp / "f64_kern.fab"
        f64_kern.write_text(
            "@ public\n"
            "kernel scale_f64<size N>(tensor<f64, [N]> xs, mut tensor<f64, [N]> out) → void {\n"
            "    for from xs at [i] thread lane let x {\n"
            "        out[[i]] ← x * 2.0\n"
            "    }\n"
            "}\n"
            "main {\n"
            "    let tensor<f64, [4]> xs ↤ [1.0, 2.0, 3.0, 4.0]\n"
            "    mut tensor<f64, [4]> out ← tf64[4] {}\n"
            "    scale_f64(xs, mut out)\n"
            "}\n",
            encoding="utf-8",
        )
        for p in ("cranelift", "nvptx"):
            assert_res(f"f64-ok-{p}", run([faber, "emit", "-t", "kir", "--kir-target", p, str(f64_kern)]), rc=0)
            pos_probes += 1
        for p in ("amdgcn", "metal", "wgsl"):
            assert_res(f"f64-refuse-{p}", run([faber, "emit", "-t", "kir", "--kir-target", p, str(f64_kern)]), rc=65,
                       must_contain=["E0478"])
            ref_probes += 1
        assert_res("f64-metal-text", run([faber, "emit", "-t", "metal-text", str(f64_kern)]), rc=65,
                   must_contain=["E0500", "f64"])
        ref_probes += 1

        # KIR wide i128 tensor device ABI refusals (2 refusals: E1747 on KIR emit, E0478 on CPU run)
        i128_kern = tmp / "i128_kern.fab"
        i128_kern.write_text(
            "@ public\n"
            "kernel copy_i128<size N>(tensor<i128, [N]> xs, mut tensor<i128, [N]> out) → void {\n"
            "    for from xs at [i] thread lane let x {\n"
            "        out[[i]] ← x\n"
            "    }\n"
            "}\n"
            "main {\n"
            "    let tensor<i128, [2]> xs ↤ [1, 2]\n"
            "    mut tensor<i128, [2]> out ↤ [0, 0]\n"
            "    copy_i128(xs, mut out)\n"
            "}\n",
            encoding="utf-8",
        )
        assert_res("i128-kir-emit", run([faber, "emit", "-t", "kir", "--kir-target", "cranelift", str(i128_kern)]),
                   rc=65, must_contain=["E1747"])
        assert_res("i128-cpu-run", run([faber, "run", "--device", "cpu", str(i128_kern)]),
                   rc=65, must_contain=["E0478", "ABI synthesis failed", "i128"])
        ref_probes += 2

        # Kernel front-end refusals and accepted lane exit
        k_unbounded = tmp / "k_unbounded.fab"
        k_unbounded.write_text(
            "kernel k(mut tensor<f32, [4]> out) → void {\n"
            "    for ∞ let i { out[[0]] ← 1.0 }\n"
            "}\n",
            encoding="utf-8",
        )
        assert_res("k-unbounded", run([faber, "check", str(k_unbounded)]), rc=65, must_contain=["E0695"])

        k_str_int = tmp / "k_str_int.fab"
        k_str_int.write_text("kernel k(string s) → signed { return 0 }\n", encoding="utf-8")
        assert_res("k-str-int", run([faber, "check", str(k_str_int)]), rc=65, must_contain=["E0679", "E1916"])

        k_ranged = tmp / "k_ranged.fab"
        k_ranged.write_text(
            "@ public\n"
            "kernel k(saturating<f32, 0.0 … 1.0> x, mut tensor<f32, [4]> out) → void {\n"
            "    for from out at [i] thread lane { out[[i]] ← x ↦ f32 }\n"
            "}\n",
            encoding="utf-8",
        )
        assert_res("k-ranged-float", run([faber, "check", str(k_ranged)]), rc=65, must_contain=["E0684"])

        k_rebind = tmp / "k_rebind.fab"
        k_rebind.write_text(
            "kernel k(tensor<f32, [4]> a, mut tensor<f32, [4]> out) → void {\n"
            "    out ← a\n"
            "}\n",
            encoding="utf-8",
        )
        assert_res("k-rebind", run([faber, "check", str(k_rebind)]), rc=65, must_contain=["E1561"])

        k_ret_thread = tmp / "k_ret_thread.fab"
        k_ret_thread.write_text(
            "@ public\n"
            "kernel k(tensor<f32, [4]> xs, mut tensor<f32, [4]> out) → void {\n"
            "    for from xs at [i] thread lane let x {\n"
            "        if x ≺ 0.0 { return thread }\n"
            "        out[[i]] ← x\n"
            "    }\n"
            "}\n",
            encoding="utf-8",
        )
        assert_res("k-return-thread", run([faber, "check", str(k_ret_thread)]), rc=0)
        ref_probes += 4
        pos_probes += 1

        # FMA and wide-int refusals; ranged-float TS emission
        fma_fab = tmp / "fma.fab"
        fma_fab.write_text(
            "@ public\n"
            "fn f(f64 a, f64 b, f64 c) → f64 { return a.fma(b, c) }\n",
            encoding="utf-8",
        )
        assert_res("fma-ts", run([faber, "emit", "-t", "ts", str(fma_fab)]), rc=70, must_contain=["target_refusal", "fused multiply-add"])
        assert_res("fma-py", run([faber, "emit", "-t", "python", str(fma_fab)]), rc=65, must_contain=["E1765"])
        assert_res("fma-wasm", run([faber, "emit", "-t", "wasm-text", str(fma_fab)]), rc=70, must_contain=["E1933", "169", "173"])
        assert_res("fma-sexp", run([faber, "emit", "-t", "sexp", str(fma_fab)]), rc=65, must_contain=["E0002"])
        ref_probes += 4

        i128_sexp = tmp / "i128_sexp.fab"
        i128_sexp.write_text("@ public\nfn f(i64 a, i64 b) → i128 { return a + b }\n", encoding="utf-8")
        assert_res("sexp-i128", run([faber, "emit", "-t", "sexp", str(i128_sexp)]), rc=65,
                   must_contain=["E1765", "i128", "MirSexp"])
        ref_probes += 1

        ts_ranged = tmp / "ts_ranged.fab"
        ts_ranged.write_text(
            "main {\n"
            "    mut saturating<f64, 0.0 … 1.0> y ← 1.5\n"
            "    y ← 0.5\n"
            "}\n",
            encoding="utf-8",
        )
        assert_res("ts-ranged-float", run([faber, "emit", "-t", "ts", str(ts_ranged)]), rc=0,
                   must_contain=["Number.isNaN", "__r < 0", "__r > 1.0"])
        pos_probes += 1

        # 6. External faber-emit-* plugin protocol probes (3 positive stdin-verifying + 1 targets probe + 5 refusals)
        cat_bin = shutil.which("cat")
        grep_bin = shutil.which("grep")
        check(cat_bin is not None and grep_bin is not None, "cat and grep are required for mock plugin probes")
        cat_cmd = shlex.quote(cat_bin)
        grep_cmd = shlex.quote(grep_bin)
        bindir = tmp / "bin"
        bindir.mkdir()
        write_plugin(
            bindir,
            "demo",
            f"""#!/bin/sh
if [ "$1" = "capabilities" ]; then
  printf '{{"protocol_version":1,"target":"demo","input_tiers":[{{"tier":"hir","schema_version":173}}]}}\\n'
  exit 0
fi
payload="$({cat_cmd})"
printf '%s' "$payload" | {grep_cmd} -Fq '+++ sexp hir' || exit 2
printf '%s' "$payload" | {grep_cmd} -Fq '(header 173 12096131061528053179)' || exit 2
printf '; demo verified hir 173\\n'
""",
        )
        write_plugin(
            bindir,
            "mirdemo",
            f"""#!/bin/sh
if [ "$1" = "capabilities" ]; then
  printf '{{"protocol_version":1,"target":"mirdemo","input_tiers":[{{"tier":"mir","schema_version":2}}]}}\\n'
  exit 0
fi
payload="$({cat_cmd})"
printf '%s' "$payload" | {grep_cmd} -Fq '+++ sexp mir' || exit 2
printf '%s' "$payload" | {grep_cmd} -Fq '(schema 2)' || exit 2
printf '; mirdemo verified mir 2\\n'
""",
        )
        write_plugin(
            bindir,
            "kirdemo",
            f"""#!/bin/sh
if [ "$1" = "capabilities" ]; then
  printf '{{"protocol_version":1,"target":"kirdemo","input_tiers":[{{"tier":"kir","schema_version":1}}],"kir_target":"metal"}}\\n'
  exit 0
fi
payload="$({cat_cmd})"
printf '%s' "$payload" | {grep_cmd} -Fq '+++ sexp kir' || exit 2
printf '%s' "$payload" | {grep_cmd} -Fq '("schema" (number 1))' || exit 2
printf '; kirdemo verified kir 1\\n'
""",
        )
        write_plugin(
            bindir,
            "stale",
            """#!/bin/sh
printf '{"protocol_version":1,"target":"stale","input_tiers":[{"tier":"hir","schema_version":153}]}\\n'
""",
        )
        write_plugin(
            bindir,
            "badproto",
            """#!/bin/sh
printf '{"protocol_version":2,"target":"badproto","input_tiers":[{"tier":"hir","schema_version":173}]}\\n'
""",
        )
        write_plugin(
            bindir,
            "refuser",
            f"""#!/bin/sh
if [ "$1" = "capabilities" ]; then
  printf '{{"protocol_version":1,"target":"refuser","input_tiers":[{{"tier":"hir","schema_version":173}}]}}\\n'
  exit 0
fi
{cat_cmd} >/dev/null
printf '{{"kind":"refusal","category":"unsupported_type","message":"target does not support this feature"}}\\n' >&2
exit 65
""",
        )

        fake_home = tmp / "fake_home"
        fake_home.mkdir()
        plugin_env = {
            k: v
            for k, v in os.environ.items()
            if k not in {"HOME", "USERPROFILE", "PATH", "XDG_CONFIG_HOME", "XDG_DATA_HOME"}
        }
        plugin_env["HOME"] = str(fake_home)
        plugin_env["PATH"] = str(bindir)

        assert_res("plugin-hir", run([faber, "emit", "-t", "demo", str(clean_fab)], env=plugin_env), rc=0,
                   must_contain=["; demo verified hir 173"])
        assert_res("plugin-mir", run([faber, "emit", "-t", "mirdemo", str(clean_fab)], env=plugin_env), rc=0,
                   must_contain=["; mirdemo verified mir 2"])
        assert_res("plugin-kir", run([faber, "emit", "-t", "kirdemo", str(ex3)], env=plugin_env), rc=0,
                   must_contain=["; kirdemo verified kir 1"])
        pos_probes += 3

        assert_res(
            "plugin-targets-probe",
            run([faber, "targets"], env=plugin_env),
            rc=0,
            must_contain=["stale available=no", "badproto available=no"],
        )
        pos_probes += 1

        assert_res("plugin-stale", run([faber, "emit", "-t", "stale", str(clean_fab)], env=plugin_env), rc=70,
                   must_contain=["153", "173"])
        assert_res("plugin-badproto", run([faber, "emit", "-t", "badproto", str(clean_fab)], env=plugin_env), rc=70,
                   must_contain=["protocol version 2"])
        assert_res("plugin-refuser", run([faber, "emit", "-t", "refuser", str(clean_fab)], env=plugin_env), rc=65,
                   must_contain=["unsupported_type"])
        assert_res("plugin-wgsl-text", run([faber, "emit", "-t", "wgsl-text", str(ex3)], env=plugin_env), rc=70,
                   must_contain=["E1933", "169", "173"])
        assert_res("plugin-missing", run([faber, "emit", "-t", "nonexistent_plugin_probe", str(clean_fab)], env=plugin_env), rc=69,
                   must_contain=["faber-emit-nonexistent_plugin_probe"])
        ref_probes += 5

        # 7. Package FHIR bundle build (schema 1 / unit 173)
        pkg_dir = tmp / "fhir_pkg"
        (pkg_dir / "src").mkdir(parents=True)
        (pkg_dir / "faber.toml").write_text(
            "[package]\nname = \"paper05_fhir_probe\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n"
            "\n[paths]\nentry = \"main.fab\"\n",
            encoding="utf-8",
        )
        shutil.copy2(ex4, pkg_dir / "src" / "main.fab")
        assert_res("build-fhir", run([faber, "build", "-t", "fhir", str(pkg_dir)]), rc=0)
        manifest = (pkg_dir / "target" / "faber-hir" / "faber-hir.toml").read_text(encoding="utf-8")
        check(
            "bundle_schema_version = 1" in manifest and "unit_schema_version = 173" in manifest,
            f"FHIR manifest missing expected schema versions:\n{manifest}",
        )
        pos_probes += 1

    total = pos_probes + ref_probes
    print(f"[build] Checked {total} Paper 05 probe inputs; {len(unavailable_probes)} reported optional emitters unavailable: {', '.join(unavailable_probes)}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
