#!/usr/bin/env python3
"""Live-verify all 38 Paper 10 probes against faber 1.33.0:
  - 29 Table 2 AD/purity/target/record/StableHLO refusal and trap probes (all 18 rows)
  - 4 Section 5.3 numeric-primitive guardrail refusal probes
  - 5 positive/diagnostic behavior probes (StableHLO emit, matmul JIT-vs-AOT,
    python HIR-direct companion omission, relu VJP singularity, and float[1,2,1]/UE8M0 edges)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path


def run_faber(faber: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(faber), *args],
        capture_output=True,
        text=True,
    )


def write_probe(tmp: Path, name: str, source: str) -> Path:
    path = tmp / name
    path.write_text(source, encoding="utf-8")
    return path


def expect_reject(
    faber: Path,
    tmp: Path,
    label: str,
    source: str,
    cmd_prefix: list[str],
    expected_codes: list[str],
    expected_exit: int | None = None,
    expected_substrings: list[str] | None = None,
) -> None:
    p = write_probe(tmp, f"{label}.fab", source)
    res = run_faber(faber, [*cmd_prefix, str(p)])
    combined = res.stdout + "\n" + res.stderr
    if res.returncode == 0:
        raise AssertionError(f"probe {label} unexpectedly succeeded:\n{combined}")
    if expected_exit is not None and res.returncode != expected_exit:
        raise AssertionError(f"probe {label} exited {res.returncode}, expected {expected_exit}:\n{combined}")
    for code in expected_codes:
        if code not in combined:
            raise AssertionError(f"probe {label} missing diagnostic {code}:\n{combined}")
    for sub in expected_substrings or []:
        if sub not in combined:
            raise AssertionError(f"probe {label} missing text {sub!r}:\n{combined}")


def expect_pkg_reject(
    faber: Path,
    tmp: Path,
    label: str,
    main_source: str,
    expected_codes: list[str],
    expected_exit: int = 65,
    expected_substrings: list[str] | None = None,
) -> None:
    pkg = tmp / f"pkg_{label}"
    (pkg / "src").mkdir(parents=True)
    (pkg / "faber.toml").write_text(
        f'[package]\nname = "pkg_{label}"\nversion = "0.1.0"\n[paths]\nentry = "main.fab"\n[build]\nkind = "bin"\n',
        encoding="utf-8",
    )
    (pkg / "src" / "main.fab").write_text(main_source, encoding="utf-8")
    res = run_faber(faber, ["build", "-t", "clif", str(pkg)])
    combined = res.stdout + "\n" + res.stderr
    if res.returncode != expected_exit:
        raise AssertionError(f"package probe {label} exited {res.returncode}, expected {expected_exit}:\n{combined}")
    for code in expected_codes:
        if code not in combined:
            raise AssertionError(f"package probe {label} missing diagnostic {code}:\n{combined}")
    for sub in expected_substrings or []:
        if sub not in combined:
            raise AssertionError(f"package probe {label} missing text {sub!r}:\n{combined}")


EXPECTED_DENSE_LOSS_STABLEHLO = (
    'module @"main" {\n'
    '  func.func public @"dense_loss"(%v0: tensor<2x3xf32>, %v1: tensor<3x4xf32>) -> tensor<f32> {\n'
    '    %v2 = "stablehlo.dot_general"(%v0, %v1) <{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [], rhs_batching_dimensions = [], lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>}> : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>\n'
    '    %v3 = stablehlo.constant dense<0x00000000> : tensor<2x4xf32>\n'
    '    %v4 = stablehlo.maximum %v2, %v3 : tensor<2x4xf32>\n'
    '    %wide5 = stablehlo.convert %v4 : (tensor<2x4xf32>) -> tensor<2x4xf64>\n'
    '    %init5 = stablehlo.constant dense<0.000000e+00> : tensor<f64>\n'
    '    %reduced5 = "stablehlo.reduce"(%wide5, %init5) ({\n'
    '    ^bb0(%lhs5: tensor<f64>, %rhs5: tensor<f64>):\n'
    '      %sum5 = stablehlo.add %lhs5, %rhs5 : tensor<f64>\n'
    '      stablehlo.return %sum5 : tensor<f64>\n'
    '    }) {dimensions = array<i64: 0, 1>} : (tensor<2x4xf64>, tensor<f64>) -> tensor<f64>\n'
    '    %v5 = stablehlo.convert %reduced5 : (tensor<f64>) -> tensor<f32>\n'
    '    return %v5 : tensor<f32>\n'
    '  }\n'
    '  func.func public @"dense_loss_backward"(%v0: tensor<2x3xf32>, %v1: tensor<3x4xf32>, %v2: tuple<>, %v3: tensor<f32>) -> tuple<tensor<2x3xf32>, tensor<3x4xf32>> {\n'
    '    %v4 = "stablehlo.dot_general"(%v0, %v1) <{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [], rhs_batching_dimensions = [], lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>}> : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>\n'
    '    %v5 = stablehlo.constant dense<0x00000000> : tensor<2x4xf32>\n'
    '    %v6 = stablehlo.maximum %v4, %v5 : tensor<2x4xf32>\n'
    '    %wide7 = stablehlo.convert %v6 : (tensor<2x4xf32>) -> tensor<2x4xf64>\n'
    '    %init7 = stablehlo.constant dense<0.000000e+00> : tensor<f64>\n'
    '    %reduced7 = "stablehlo.reduce"(%wide7, %init7) ({\n'
    '    ^bb0(%lhs7: tensor<f64>, %rhs7: tensor<f64>):\n'
    '      %sum7 = stablehlo.add %lhs7, %rhs7 : tensor<f64>\n'
    '      stablehlo.return %sum7 : tensor<f64>\n'
    '    }) {dimensions = array<i64: 0, 1>} : (tensor<2x4xf64>, tensor<f64>) -> tensor<f64>\n'
    '    %v7 = stablehlo.convert %reduced7 : (tensor<f64>) -> tensor<f32>\n'
    '    %v8 = "stablehlo.broadcast_in_dim"(%v3) <{broadcast_dimensions = array<i64>}> : (tensor<f32>) -> tensor<2x4xf32>\n'
    '    %v9 = stablehlo.constant dense<0x0DA24260> : tensor<f32>\n'
    '    %v10 = "stablehlo.broadcast_in_dim"(%v9) <{broadcast_dimensions = array<i64>}> : (tensor<f32>) -> tensor<2x4xf32>\n'
    '    %v11 = stablehlo.add %v4, %v10 : tensor<2x4xf32>\n'
    '    %v12 = stablehlo.divide %v6, %v11 : tensor<2x4xf32>\n'
    '    %v13 = stablehlo.multiply %v8, %v12 : tensor<2x4xf32>\n'
    '    %v14 = "stablehlo.transpose"(%v1) <{permutation = array<i64: 1, 0>}> : (tensor<3x4xf32>) -> tensor<4x3xf32>\n'
    '    %v15 = "stablehlo.dot_general"(%v13, %v14) <{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [], rhs_batching_dimensions = [], lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>}> : (tensor<2x4xf32>, tensor<4x3xf32>) -> tensor<2x3xf32>\n'
    '    %v16 = "stablehlo.transpose"(%v0) <{permutation = array<i64: 1, 0>}> : (tensor<2x3xf32>) -> tensor<3x2xf32>\n'
    '    %v17 = "stablehlo.dot_general"(%v16, %v13) <{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [], rhs_batching_dimensions = [], lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>}> : (tensor<3x2xf32>, tensor<2x4xf32>) -> tensor<3x4xf32>\n'
    '    %v18 = "stablehlo.tuple"(%v15, %v17) : (tensor<2x3xf32>, tensor<3x4xf32>) -> tuple<tensor<2x3xf32>, tensor<3x4xf32>>\n'
    '    return %v18 : tuple<tensor<2x3xf32>, tensor<3x4xf32>>\n'
    '  }\n'
    '}\n'
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faber", type=Path, required=True, help="Path to faber binary")
    args = parser.parse_args()
    faber = args.faber.resolve()

    with tempfile.TemporaryDirectory(prefix="paper10-probes-") as td:
        tmp = Path(td)
        refusal_count = 0
        quant_guardrail_count = 0
        behavior_count = 0

        # =====================================================================
        # PART A: All 28 Table 2 Refusal & Runtime-Trap Probes (18 rows)
        # =====================================================================

        # Row 1 (3 probes): Attribute syntax E1711, E1713, E1712
        expect_reject(
            faber, tmp, "attr_missing_name",
            '@ faber { lane = "air" }\n@ faber backward\nfn f(tf32[2] x) → f32 { return x.sum() }\nmain { pass }\n',
            ["check"], ["E1711"], expected_exit=65,
        )
        expect_reject(
            faber, tmp, "attr_non_string",
            '@ faber { lane = "air" }\n@ faber backward 42\nfn f(tf32[2] x) → f32 { return x.sum() }\nmain { pass }\n',
            ["check"], ["E1713"], expected_exit=65,
        )
        expect_reject(
            faber, tmp, "attr_extra_arg",
            '@ faber { lane = "air" }\n@ faber backward "a" "b"\nfn f(tf32[2] x) → f32 { return x.sum() }\nmain { pass }\n',
            ["check"], ["E1712"], expected_exit=65,
        )
        refusal_count += 3

        # Row 2 (3 probes): Conflicting backward, non-AIR lane, name collision
        expect_reject(
            faber, tmp, "attr_conflicting",
            '@ faber { lane = "air" }\n@ faber backward "a"\n@ faber backward "b"\nfn f(tf32[2] x) → f32 { return x.sum() }\nmain { pass }\n',
            ["check"], ["E1709"], expected_exit=65,
        )
        expect_reject(
            faber, tmp, "attr_non_air_lane",
            '@ faber { lane = "mir" }\n@ faber backward "f_bwd"\nfn f(tf32[2] x) → f32 { return x.sum() }\nmain { pass }\n',
            ["check"], ["E1710"], expected_exit=65,
        )
        expect_reject(
            faber, tmp, "attr_name_collision",
            '@ faber { lane = "air" }\n@ faber backward "clash"\nfn f(tf32[2] x) → f32 { return x.sum() }\nfn clash() → void { pass }\nmain { pass }\n',
            ["check"], ["E0554"], expected_exit=65,
        )
        refusal_count += 3

        # Rows 3-7 (10 probes): AIR purity refusals
        expect_reject(
            faber, tmp, "air_side_effect",
            'import from "norma:console"\n@ faber { lane = "air" }\n@ faber backward "bad_bwd"\nfn bad(tf32[2] x) → f32 {\n    console.out ⇇ "hi\\n"\n    return x.sum()\n}\nmain { pass }\n',
            ["check", "-t", "clif"], ["E1595", "E1583"], expected_exit=65,
        )
        expect_reject(
            faber, tmp, "air_non_air_call",
            'fn helper(f32 v) → f32 { return v + 1.0 }\n@ faber { lane = "air" }\n@ faber backward "bad_bwd"\nfn bad(tf32[2] x) → f32 { return helper(x.sum()) }\nmain { pass }\n',
            ["check", "-t", "clif"], ["E1610"], expected_exit=65,
        )
        expect_reject(
            faber, tmp, "air_mut_binding",
            '@ faber { lane = "air" }\nfn bad(tf32[2] x) → f32 {\n    mut f32 s ← x.sum()\n    return s\n}\nmain { pass }\n',
            ["check", "-t", "clif"], ["E1608"], expected_exit=65,
        )
        expect_reject(
            faber, tmp, "air_dynamic_for",
            '@ faber { lane = "air" }\nfn bad(int n, tf32[2] x) → f32 {\n    for exclusive n let ? { pass }\n    return x.sum()\n}\nmain { pass }\n',
            ["check", "-t", "clif"], ["E1601"], expected_exit=65,
        )
        expect_reject(
            faber, tmp, "air_dynamic_carry",
            '@ faber { lane = "air" }\nfn bad(int n) → int {\n    return reduce exclusive n carry 0 as acc let i { return acc + i }\n}\nmain { pass }\n',
            ["check", "-t", "clif"], ["E1626"], expected_exit=65,
        )
        expect_reject(
            faber, tmp, "air_inf_int",
            '@ faber { lane = "air" }\nfn bad(inf x) → inf { return x }\nmain { pass }\n',
            ["check", "-t", "clif"], ["E1581"], expected_exit=65,
        )
        expect_reject(
            faber, tmp, "air_async",
            '@ faber { lane = "air" }\nfn bad(tf32[2] x) async → f32 { return x.sum() }\nmain { pass }\n',
            ["check", "-t", "clif"], ["E1584"], expected_exit=65,
        )
        expect_reject(
            faber, tmp, "air_generator",
            '@ faber { lane = "air" }\nfn bad(tf32[2] x) generator → f32 { yield x.sum() }\nmain { pass }\n',
            ["check", "-t", "clif"], ["E1596"], expected_exit=65,
        )
        expect_reject(
            faber, tmp, "air_closure",
            '@ faber { lane = "air" }\nfn bad(tf32[2] x) → f32 {\n    let _ f ← fn (f32 v) → f32 ∴ v + 1.0\n    return f(x.sum())\n}\nmain { pass }\n',
            ["check", "-t", "clif"], ["E1588"], expected_exit=65,
        )
        expect_reject(
            faber, tmp, "air_unsupported_method",
            '@ faber { lane = "air" }\nfn bad(string s) → int { return s.length() }\nmain { pass }\n',
            ["check", "-t", "clif"], ["E1605"], expected_exit=65,
        )
        refusal_count += 10

        # Row 8 (1 probe): Unsupported op x.max()
        max_src = '@ faber { lane = "air" }\n@ faber backward "f_bwd"\nfn f(tf32[2] x) → f32 { return x.max() }\nfn nil() → void { pass }\nmain {\n    let tf32[2] x ↤ [1.0, 2.0]\n    let _ g ← f_bwd(x, nil(), 1.0)\n}\n'
        expect_reject(faber, tmp, "ad_max_clif", max_src, ["emit", "-t", "clif"], ["E0002"], expected_exit=65, expected_substrings=["reverse_ad_unsupported_op"])
        expect_reject(faber, tmp, "ad_max_run", max_src, ["run"], ["E0051"], expected_exit=69, expected_substrings=["reverse_ad_unsupported_op"])
        refusal_count += 1

        # Row 9 (1 probe): Dynamic if / when branch in @ faber backward
        dyn_if_shlo = '@ public\n@ faber { lane = "air" }\n@ faber backward "f_bwd"\nfn f(bool flag, tf32[2] x) → f32 {\n    return when flag then x.sum() else (x * 2.0).sum()\n}\n'
        dyn_if_run = dyn_if_shlo + 'fn nil() → void { pass }\nmain {\n    let tf32[2] x ↤ [1.0, 2.0]\n    let _ g ← f_bwd(true, x, nil(), 1.0)\n}\n'
        expect_reject(faber, tmp, "ad_dyn_if_shlo", dyn_if_shlo, ["emit", "-t", "stablehlo"], ["E1765"], expected_exit=65)
        expect_reject(faber, tmp, "ad_dyn_if_run", dyn_if_run, ["run"], ["E0051"], expected_exit=69)
        refusal_count += 1

        # Row 10 (1 probe): Mutual call-graph recursion cycle
        cycle_shlo = '@ public\n@ faber { lane = "air" }\n@ faber backward "a_bwd"\nfn a(tf32[2] x) → f32 { return b(x) }\n@ public\n@ faber { lane = "air" }\nfn b(tf32[2] x) → f32 { return a(x) }\n'
        cycle_run = cycle_shlo + 'fn nil() → void { pass }\nmain {\n    let tf32[2] x ↤ [1.0, 2.0]\n    let _ g ← a_bwd(x, nil(), 1.0)\n}\n'
        expect_reject(faber, tmp, "ad_cycle_shlo", cycle_shlo, ["emit", "-t", "stablehlo"], ["E0002"], expected_exit=65, expected_substrings=["mutual recursion cycle"])
        expect_reject(faber, tmp, "ad_cycle_run", cycle_run, ["run"], ["E0051"], expected_exit=69, expected_substrings=["mutual recursion cycle"])
        refusal_count += 1

        # Row 11 (1 probe): Sparse leaf in record gradient (single-file E0002/E0051 + package E0470)
        sparse_src = '@ public\n@ faber { lane = "air" }\n@ faber backward "loss_bwd"\nfn loss(record<w: tf32[2], s: sparse<f32, [2]>> m) → f32 { return m.w.sum() }\nmain { pass }\n'
        expect_reject(faber, tmp, "ad_sparse_clif", sparse_src, ["check", "-t", "clif"], ["E0002"], expected_exit=65, expected_substrings=["record_gradient_sparse_unsettled"])
        expect_reject(faber, tmp, "ad_sparse_run", sparse_src, ["run"], ["E0051"], expected_exit=69, expected_substrings=["record_gradient_sparse_unsettled"])
        expect_pkg_reject(faber, tmp, "ad_sparse_pkg", sparse_src, ["E0470"], expected_exit=65, expected_substrings=["record_gradient_sparse_unsettled"])
        refusal_count += 1

        # Row 12 (1 probe): Nested type-alias record (single-file E0002/E0051 + package E0470)
        alias_src = 'type Weights = record<w: tf32[2]>\ntype Model = record<enc: Weights, step: int>\n@ public\n@ faber { lane = "air" }\n@ faber backward "loss_bwd"\nfn loss(Model m) → f32 { return m.enc.w.sum() }\nmain { pass }\n'
        expect_reject(faber, tmp, "ad_nested_alias_clif", alias_src, ["check", "-t", "clif"], ["E0002"], expected_exit=65, expected_substrings=["reverse_ad_record_gradient_shape_mismatch"])
        expect_reject(faber, tmp, "ad_nested_alias_run", alias_src, ["run"], ["E0051"], expected_exit=69, expected_substrings=["reverse_ad_record_gradient_shape_mismatch"])
        expect_pkg_reject(faber, tmp, "ad_nested_alias_pkg", alias_src, ["E0470"], expected_exit=65, expected_substrings=["reverse_ad_record_gradient_shape_mismatch"])
        refusal_count += 1

        # Row 13 (1 probe): Device kernel record gradient E1750 (--device cpu and -t metal-text)
        dev_rec_src = '@ public\n@ faber { lane = "air" }\n@ faber backward "k_loss_bwd"\nkernel k_loss(record<w: tf32[2]> m) → f32 { return m.w.sum() }\nfn nil() → void { pass }\nmain {\n    let tf32[2] w ↤ [1.0, 2.0]\n    let record<w: tf32[2]> m ← { w = w }\n    let f32 p ← k_loss(m)\n    let _ g ← k_loss_bwd(m, nil(), 1.0)\n    assert p ≡ 3.0 and g[0].w[[0]] ≡ 1.0\n}\n'
        expect_reject(faber, tmp, "ad_device_record_cpu", dev_rec_src, ["run", "--device", "cpu"], ["E1750"], expected_exit=1)
        expect_reject(faber, tmp, "ad_device_record_metal", dev_rec_src, ["emit", "-t", "metal-text"], ["E1750"], expected_exit=1)
        refusal_count += 1

        # Row 14 (1 probe): Target routing refusals (rust/ts/go/swift E1667, c E1765)
        pure_air_src = '@ public\n@ faber { lane = "air" }\n@ faber backward "f_bwd"\nfn f(tf32[2] x) → f32 { return x.sum() }\n'
        expect_reject(faber, tmp, "target_rust_e1667", pure_air_src, ["check"], ["E1667"], expected_exit=65)
        for tgt in ("ts", "go", "swift"):
            expect_reject(faber, tmp, f"target_{tgt}_e1667", pure_air_src, ["emit", "-t", tgt], ["E1667"], expected_exit=65)
        expect_reject(faber, tmp, "target_c_e1765", pure_air_src, ["emit", "-t", "c"], ["E1765"], expected_exit=65)
        refusal_count += 1

        # Row 15 (1 probe): Postfix ∇ syntax E0888
        expect_reject(
            faber, tmp, "ad_nabla_e0888",
            'fn product(f32 x, f32 y) → f32 { return x * y }\nmain {\n    let f32 x ← 2.0\n    let f32 y ← 3.0\n    let _ d ← product(x, y) ∇ [x, y]\n}\n',
            ["check"], ["E0888"], expected_exit=65,
        )
        refusal_count += 1

        # Rows 16-17 (4 probes): StableHLO refusals (host main, non-AIR host fn, LayerNorm, record)
        expect_reject(
            faber, tmp, "stablehlo_host_entry",
            '@ faber { lane = "air" }\nfn add_vec(tf32[2] a, tf32[2] b) → tf32[2] { return a + b }\nmain { pass }\n',
            ["emit", "-t", "stablehlo"], ["E1765"], expected_exit=65, expected_substrings=["host entry"],
        )
        expect_reject(
            faber, tmp, "stablehlo_non_air_fn",
            '@ public\nfn plain_host(f32 x) → f32 { return x }\n@ public\n@ faber { lane = "air" }\nfn add_vec(tf32[2] a, tf32[2] b) → tf32[2] { return a + b }\n',
            ["emit", "-t", "stablehlo"], ["E1765"], expected_exit=65, expected_substrings=["AIR-lane"],
        )
        expect_reject(
            faber, tmp, "stablehlo_layernorm",
            '@ public\n@ faber { lane = "air" }\nfn ln(tf32[2, 4] x, tf32[4] g, tf32[4] b) → tf32[2, 4] {\n    return x.layer_norm(axis 1, 0.00001, g, b)\n}\n',
            ["emit", "-t", "stablehlo"], ["E1765"], expected_exit=65, expected_substrings=["LayerNorm"],
        )
        expect_reject(
            faber, tmp, "stablehlo_record",
            '@ public\n@ faber { lane = "air" }\nfn f(record<w: tf32[2]> m) → f32 { return m.w.sum() }\n',
            ["emit", "-t", "stablehlo"], ["E0002"], expected_exit=65, expected_substrings=["UnsupportedType"],
        )
        refusal_count += 4

        # Row 18 (1 probe): Negative sqrt backward runtime trap (exit 70)
        expect_reject(
            faber, tmp, "ad_sqrt_neg_trap",
            '@ faber { lane = "air" }\n@ faber backward "sqrt_sum_bwd"\nfn sqrt_sum(tf32[2] x) → f32 { return x.sqrt().sum() }\nfn nil() → void { pass }\nmain {\n    let tf32[2] x ↤ [4.0, -1.0]\n    let _ g ← sqrt_sum_bwd(x, nil(), 1.0)\n}\n',
            ["run"], ["tensor sqrt of negative float"], expected_exit=70,
        )
        refusal_count += 1

        # =====================================================================
        # PART B: 4 Section 5.3 Numeric-Primitive Guardrail Probes
        # =====================================================================
        expect_reject(faber, tmp, "quant_bad_float", "main { let float[2, 4, 3] bad ← 1.0 }\n", ["check"], ["E0701"], expected_exit=65)
        expect_reject(faber, tmp, "quant_bits_add", "main { let bits[4] a ← 0x3\n let bits[4] b ← 0x4\n let bits[4] c ← a + b }\n", ["check"], ["E1107"], expected_exit=65)
        expect_reject(faber, tmp, "quant_bits_zero", "main { let bits[0] z ← 0 }\n", ["check"], ["E1798"], expected_exit=65)
        expect_reject(faber, tmp, "quant_wrap_float", "main { let wrapping<f32, 0.0 … 1.0> w ← 0.5 }\n", ["check"], ["E0666"], expected_exit=65)
        quant_guardrail_count += 4

        # =====================================================================
        # PART C: 5 Positive / Diagnostic Behavior Probes
        # =====================================================================

        # 1. StableHLO positive emission: exact byte-for-byte MLIR fixture match
        shlo_pos = write_probe(
            tmp, "stablehlo_pos.fab",
            '@ public\n@ faber { lane = "air" }\n@ faber backward "dense_loss_backward"\nfn dense_loss(tf32[2, 3] x, tf32[3, 4] w) → f32 {\n    let tf32[2, 4] z ← x ⋅ w\n    return z.relu().sum()\n}\n',
        )
        res_shlo = run_faber(faber, ["emit", "-t", "stablehlo", "--deny-warnings", "--deny-deprecated", str(shlo_pos)])
        if res_shlo.returncode != 0:
            raise AssertionError(f"StableHLO positive probe failed:\n{res_shlo.stdout}\n{res_shlo.stderr}")
        if res_shlo.stdout != EXPECTED_DENSE_LOSS_STABLEHLO:
            raise AssertionError(
                "StableHLO emitted MLIR diverged from verbatim fixture:\n"
                f"--- expected ---\n{EXPECTED_DENSE_LOSS_STABLEHLO}\n--- actual ---\n{res_shlo.stdout}"
            )
        behavior_count += 1

        # 2. matmul VJP clif-jit execution vs clif AOT E1765
        mm_probe = write_probe(
            tmp, "matmul_vjp.fab",
            'import from "norma:console"\n@ faber { lane = "air" }\n@ faber backward "mm_bwd"\nfn mm_energy(tf32[2, 2] x, tf32[2, 2] w) → f32 {\n    let tf32[2, 2] y ← (x ⋅ w).relu()\n    return (y ⊙ y).sum() * 0.5\n}\nfn nil() → void { pass }\nmain {\n    let tf32[2, 2] x ↤ [[1.0, -2.0], [0.5, 1.0]]\n    let tf32[2, 2] w ↤ [[2.0, 1.0], [1.0, 2.0]]\n    let f32 e ← mm_energy(x, w)\n    let _ gs ← mm_bwd(x, w, nil(), 2.0)\n    console.out ⇇ "e=§ dx=[§,§] dw=[§,§]\\n"(e, gs[0][[1, 0]], gs[0][[1, 1]], gs[1][[0, 0]], gs[1][[1, 1]])\n}\n',
        )
        res_mm_check = run_faber(faber, ["check", "-t", "clif", str(mm_probe)])
        if res_mm_check.returncode != 65 or "E1765" not in (res_mm_check.stdout + res_mm_check.stderr):
            raise AssertionError(f"matmul clif AOT check expected E1765:\n{res_mm_check.stdout}\n{res_mm_check.stderr}")
        res_mm_run = run_faber(faber, ["run", str(mm_probe)])
        if res_mm_run.returncode != 0 or res_mm_run.stdout.strip() != "e=5.125 dx=[13.0,14.0] dw=[2.0,5.0]":
            raise AssertionError(f"matmul clif-jit run mismatch:\n{res_mm_run.stdout}\n{res_mm_run.stderr}")
        behavior_count += 1

        # 3. python HIR-direct target behavior: omits uncalled companion; E0002 when companion is called
        py_uncalled = write_probe(tmp, "py_uncalled.fab", pure_air_src)
        res_py_u = run_faber(faber, ["emit", "-t", "python", str(py_uncalled)])
        if res_py_u.returncode != 0 or "def f(" not in res_py_u.stdout or "f_bwd" in res_py_u.stdout:
            raise AssertionError(f"python uncalled AIR probe unexpected output:\n{res_py_u.stdout}\n{res_py_u.stderr}")
        py_called_src = pure_air_src + 'fn nil() → void { pass }\n@ public\nfn call_bwd(tf32[2] x) → tf32[2] {\n    let _ g ← f_bwd(x, nil(), 1.0)\n    return g[0]\n}\n'
        expect_reject(faber, tmp, "py_called", py_called_src, ["emit", "-t", "python"], ["E0002"], expected_exit=65, expected_substrings=["unresolved definition"])
        behavior_count += 1

        # 4. AIR relu VJP numerical singularity (z = -0x0da24260 -> NaN, +1e-30 -> 0.5, +inf -> NaN)
        relu_sing = write_probe(
            tmp, "relu_singularity.fab",
            'import from "norma:console"\n@ faber { lane = "air" }\n@ faber backward "r_bwd"\nfn r(tf32[4] z) → f32 { return z.relu().sum() }\nfn nil() → void { pass }\nmain {\n    let f32 neg_eps ← ((0x8da24260 ∷ u32) ↦ b32) ↦ f32\n    let tf32[4] z ↤ [neg_eps, 1.0e-30, ∞, -∞]\n    let _ g ← r_bwd(z, nil(), 1.0)\n    let tf32[4] dz ← g[0]\n    assert dz[[0]].nan() and dz[[1]] ≡ 0.5 and dz[[2]].nan() and dz[[3]] ≡ 0.0\n    console.out ⇇ "relu_singularity: nans=[§,§,§,§] pos_eps=§\\n"(dz[[0]].nan(), dz[[1]].nan(), dz[[2]].nan(), dz[[3]].nan(), dz[[1]])\n}\n',
        )
        res_rs = run_faber(faber, ["run", str(relu_sing)])
        if res_rs.returncode != 0 or res_rs.stdout.strip() != "relu_singularity: nans=[true,false,true,false] pos_eps=0.5":
            raise AssertionError(f"relu singularity probe mismatch:\n{res_rs.stdout}\n{res_rs.stderr}")
        behavior_count += 1

        # 5. Quantization primitives: IEEE float[1,2,1] edges + UE8M0 .finite() quirk
        q_edges = write_probe(
            tmp, "quant_edges.fab",
            'import from "norma:console"\nmain {\n    let float[1, 2, 1] max_fin ↤ (5 ∷ unsigned[4]) ↦ bits[4]\n    let float[1, 2, 1] pos_inf ↤ (6 ∷ unsigned[4]) ↦ bits[4]\n    let float[1, 2, 1] q_nan ↤ (7 ∷ unsigned[4]) ↦ bits[4]\n    assert max_fin.finite() and (max_fin ↦ f32) ≡ 3.0\n    assert pos_inf.infinite() and q_nan.nan()\n    let float[0, 8, 0] e_one ↤ (127 ∷ u8) ↦ b8\n    let float[0, 8, 0] e_nan ↤ (255 ∷ u8) ↦ b8\n    assert (e_one ↦ f32) ≡ 1.0 and (e_one ↦ f32).finite() and e_nan.nan()\n    console.out ⇇ "ok fin=§\\n"(e_one.finite())\n}\n',
        )
        res_q = run_faber(faber, ["run", str(q_edges)])
        if res_q.returncode != 0 or res_q.stdout.strip() != "ok fin=false":
            raise AssertionError(f"quant_edges mismatch:\n{res_q.stdout}\n{res_q.stderr}")
        behavior_count += 1

        total = refusal_count + quant_guardrail_count + behavior_count
        assert refusal_count == 29 and quant_guardrail_count == 4 and behavior_count == 5 and total == 38
        print(
            f"[build] Verified all {total} live probes "
            f"({refusal_count} Table 2 refusal/trap + {quant_guardrail_count} quant guardrail + {behavior_count} behavior) "
            f"against {faber}."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
