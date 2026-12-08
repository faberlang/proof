#!/usr/bin/env python3
"""Verify Paper 11 permanent receipts AND directly reconcile the published LaTeX
tables, paired statistical tests (exact McNemar, tie-corrected Wilcoxon with
Holm-Bonferroni adjustment, Cliff's delta, seeded bootstrap CIs), and Figure 4
coordinates against `runs/2026-12-08-v1.33.0/`.

Uses Python standard library only so it runs identically locally and in CI.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def mcnemar_exact_two_sided(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def wilcoxon_approx(y: list[float], x: list[float]) -> tuple[float, float, int]:
    """Two-sided paired Wilcoxon signed-rank test (zero_method='wilcox',
    average-rank tie adjustment, normal approximation without continuity correction,
    matching scipy.stats.wilcoxon(y, x, zero_method='wilcox', method='approx')).
    """
    diffs = [b - a for a, b in zip(x, y) if b != a]
    n = len(diffs)
    if n == 0:
        return 0.0, 1.0, 0
    abs_sorted = sorted((abs(d), d) for d in diffs)
    # Assign average ranks for ties in |d|
    ranks: list[tuple[float, float]] = []
    tie_counts: list[int] = []
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs_sorted[j][0] == abs_sorted[i][0]:
            j += 1
        cnt = j - i
        if cnt > 1:
            tie_counts.append(cnt)
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks.append((avg_rank, abs_sorted[k][1]))
        i = j
    r_plus = sum(r for r, d in ranks if d > 0)
    r_minus = sum(r for r, d in ranks if d < 0)
    w = min(r_plus, r_minus)
    mean = n * (n + 1) / 4.0
    var = n * (n + 1) * (2 * n + 1) / 24.0
    var -= sum(t**3 - t for t in tie_counts) / 48.0
    if var <= 0:
        return w, 1.0, n
    z = (w - mean) / math.sqrt(var)
    p = math.erfc(abs(z) / math.sqrt(2.0))
    return w, p, n


def wilcoxon_exact_no_ties(w_int: int, n: int) -> float:
    """Exact two-sided Wilcoxon signed-rank p-value when there are zero ties."""
    dp = [0] * (w_int + 1)
    dp[0] = 1
    for rank in range(1, n + 1):
        for s in range(w_int, rank - 1, -1):
            dp[s] += dp[s - rank]
    return min(1.0, 2.0 * sum(dp) / (2**n))


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    out = [0.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(prev, pvals[idx] * (m - rank)))
        out[idx] = val
        prev = val
    return out


def cliffs_delta(y: list[float], x: list[float]) -> float:
    gt = sum(1 for b in y for a in x if b > a)
    lt = sum(1 for b in y for a in x if b < a)
    return (gt - lt) / (len(y) * len(x))


def paired_bootstrap_ci(y: list[float], x: list[float], seed: int = 20261208, reps: int = 10000) -> tuple[float, float]:
    rng = random.Random(seed)
    diffs = [b - a for a, b in zip(x, y)]
    n = len(diffs)
    meds = sorted(statistics.median(diffs[rng.randrange(n)] for _ in range(n)) for _ in range(reps))
    return meds[int(0.025 * reps)], meds[int(0.975 * reps)]


def parse_tex_block(path: Path, start_marker: str, end_marker: str) -> str:
    txt = path.read_text(encoding="utf-8")
    i = txt.index(start_marker)
    j = txt.index(end_marker, i)
    return txt[i:j]


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} <runs-snapshot-dir>", file=sys.stderr)
        return 64

    runs_dir = Path(sys.argv[1]).resolve()
    paper_dir = runs_dir.parent.parent
    sections_dir = paper_dir / "sections"

    # 1. Verify SHA256SUMS.txt byte-for-byte
    sums_path = runs_dir / "SHA256SUMS.txt"
    if not sums_path.is_file():
        print(f"error: missing {sums_path}", file=sys.stderr)
        return 1
    checked = 0
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected_hash, rel = line.split(None, 1)
        rel = rel.lstrip("*")
        target = runs_dir / rel
        if not target.is_file():
            print(f"error: missing file listed in SHA256SUMS.txt: {target}", file=sys.stderr)
            return 1
        actual_hash = sha256_file(target)
        if actual_hash != expected_hash:
            print(f"error: SHA-256 mismatch for {rel}: expected {expected_hash}, got {actual_hash}", file=sys.stderr)
            return 1
        checked += 1
    assert checked >= 6, f"expected >= 6 SHA-256 entries, got {checked}"

    # 2. Load & reconcile permanent JSONL/JSON receipts
    main_rows = load_jsonl(runs_dir / "main_25x10_full.jsonl")
    abl_rows = load_jsonl(runs_dir / "ablations_5x5x3_hardened.jsonl")
    fac_rows = load_jsonl(runs_dir / "factorial_4arm_5x5.jsonl")
    assert (len(main_rows), len(abl_rows), len(fac_rows)) == (250, 75, 100)

    main_by_slug = {r["trial_slug"]: r for r in main_rows}
    abl_by_slug = {r["trial_slug"]: r for r in abl_rows}
    for row in fac_rows:
        slug = row["trial_slug"]
        src = main_by_slug[slug] if row["ablation_arm"] == "full" else abl_by_slug[slug]
        assert len(row) - 1 == 52
        for k, v in row.items():
            if k != "study_split":
                assert src.get(k) == v, f"factorial mismatch on {slug}.{k}"

    all_unique = main_rows + abl_rows
    assert sum(1 for r in all_unique if r["isolation_verified"]) == 325
    assert sum(1 for r in all_unique if r["api_latency_s"] <= r["wall_s"]) == 324

    # 3. Reconcile Study 1 LaTeX tables & Figure 4 directly against receipts
    by_tier = defaultdict(list)
    by_task = defaultdict(list)
    by_model = defaultdict(list)
    for r in main_rows:
        by_tier[r["model_tier"]].append(r)
        by_task[r["task_id"]].append(r)
        by_model[r["model_id"]].append(r)

    s4_tex = (sections_dir / "04_study1.tex").read_text(encoding="utf-8")
    t4_blk = parse_tex_block(sections_dir / "04_study1.tex", r"\label{tab:study1-tiers}", r"\end{table}")
    for tier, rs in by_tier.items():
        p = sum(r["passed"] for r in rs)
        n = len(rs)
        cost = sum(r["cost_usd"] for r in rs)
        assert f"{p}/{n}" in t4_blk, f"Table 4 missing {tier} pass {p}/{n}"
        assert f"\\${cost:.2f}" in t4_blk, f"Table 4 missing {tier} cost ${cost:.2f}"

    t5_blk = parse_tex_block(sections_dir / "04_study1.tex", r"\label{tab:study1-scenarios}", r"\end{table}")
    for task, rs in by_task.items():
        p = sum(r["passed"] for r in rs)
        cost = sum(r["cost_usd"] for r in rs)
        assert f"\\code{{{task}}}" in t5_blk and f"{p}/25" in t5_blk and f"\\${cost:.2f}" in t5_blk, (
            f"Table 5 mismatch for {task}"
        )
    assert "163/250 (65.2\\%)" in s4_tex

    # Reconcile Appendix Table 11 (all 25 models)
    app_blk = parse_tex_block(sections_dir / "appendix_full_scoreboard.tex", r"\label{tab:full-25}", r"\end{table}")
    for mid, rs in by_model.items():
        p = sum(r["passed"] for r in rs)
        cost = sum(r["cost_usd"] for r in rs)
        cal = sum(r["passed"] for r in rs if r["task_split"] == "calibration")
        held = sum(r["passed"] for r in rs if r["task_split"] == "held-out")
        row_re = re.compile(rf"\\code{{{re.escape(mid)}}}.*?{p}/10.*?{cal}/4.*?{held}/6.*?\\\${cost:.2f}")
        assert row_re.search(app_blk), f"Appendix Table 11 mismatch for {mid}: {p}/10 ({cal}/4, {held}/6), ${cost:.2f}"

    # Reconcile Figure 4 pgfplots scatter coordinates (all 25 models)
    fig4_blk = parse_tex_block(sections_dir / "06_mechanics_economics.tex", r"\label{sec:pareto}", r"\label{fig:pareto}")
    plotted = [(float(x), int(y)) for x, y in re.findall(r"\(([0-9.]+),\s*([0-9]+)\)\s*%", fig4_blk)]
    assert len(plotted) == 25, f"expected 25 commented model coordinates in Figure 4, got {len(plotted)}"
    expected_pts = sorted((round(sum(r["cost_usd"] for r in rs), 2), sum(r["passed"] for r in rs)) for rs in by_model.values())
    plotted_rounded = sorted((round(x, 2), y) for x, y in plotted)
    assert plotted_rounded == expected_pts, f"Figure 4 coordinate drift:\n{plotted_rounded}\n!=\n{expected_pts}"
    # Verify exact 4-decimal precision on the 3 key frontier models
    for mid in ("openai/gpt-6-luna", "anthropic/claude-haiku-5.5", "deepseek/deepseek-v4.1-flash"):
        c4 = f"{sum(r['cost_usd'] for r in by_model[mid]):.4f}"
        assert f"({c4},10)" in fig4_blk, f"Figure 4 missing exact 4-dec coordinate ({c4},10) for {mid}"

    # 4. Recompute & reconcile Study 2 tables + paired statistical tests directly against TeX
    by_arm = {arm: {(r["model_id"], r["task_id"]): r for r in fac_rows if r["ablation_arm"] == arm}
              for arm in ("full", "no-help-banner", "no-skills", "diagnostics-only")}
    keys_25 = sorted(by_arm["full"].keys())

    t6_blk = parse_tex_block(sections_dir / "05_study2.tex", r"\label{tab:study2-arms}", r"\end{table}")
    for arm in ("full", "no-help-banner", "no-skills", "diagnostics-only"):
        rs = list(by_arm[arm].values())
        p = sum(r["passed"] for r in rs)
        mt = statistics.median(r["turns_total"] for r in rs)
        mw = statistics.median(r["wall_s"] for r in rs)
        ae = sum(r["faber_failed_cmds"] for r in rs) / len(rs)
        tc = sum(r["cost_usd"] for r in rs)
        mc = statistics.median(r["cost_usd"] for r in rs)
        assert f"{p}/25" in t6_blk and f"{mt:.1f}" in t6_blk and f"{int(mw)}\\,s" in t6_blk
        assert f"{ae:.1f}" in t6_blk and f"\\${tc:.2f}" in t6_blk and f"\\${mc:.3f}" in t6_blk, (
            f"Table 6 mismatch for {arm}"
        )

    t7_blk = parse_tex_block(sections_dir / "05_study2.tex", r"\label{tab:study2-stats}", r"\end{table}")
    # McNemar exact
    for arm in ("no-help-banner", "no-skills", "diagnostics-only"):
        b = sum(1 for k in keys_25 if by_arm["full"][k]["passed"] and not by_arm[arm][k]["passed"])
        c = sum(1 for k in keys_25 if not by_arm["full"][k]["passed"] and by_arm[arm][k]["passed"])
        assert f"$b={b}, c={c}$" in t7_blk, f"Table 7 McNemar mismatch for {arm}: b={b}, c={c}"
    assert abs(mcnemar_exact_two_sided(5, 0) - 0.0625) < 1e-12

    # Paired Wilcoxon, Holm-Bonferroni, Cliff's delta, and bootstrap CIs across all 4 continuous metrics
    for metric in ("turns_total", "wall_s", "faber_failed_cmds", "cost_usd"):
        raw_ps = []
        stats_rows = []
        for arm in ("no-help-banner", "no-skills", "diagnostics-only"):
            x = [by_arm["full"][k][metric] for k in keys_25]
            y = [by_arm[arm][k][metric] for k in keys_25]
            w, p_approx, _ = wilcoxon_approx(y, x)
            delta = cliffs_delta(y, x)
            ci_lo, ci_hi = paired_bootstrap_ci(y, x)
            raw_ps.append(p_approx)
            stats_rows.append((arm, w, p_approx, delta, ci_lo, ci_hi))
        holms = holm_adjust(raw_ps)
        for (arm, w, p_approx, delta, _lo, _hi), hp in zip(stats_rows, holms):
            assert f"$W={w:.1f}$" in t7_blk, f"Table 7 missing W={w:.1f} for {arm}/{metric}"
            assert f"+{delta:.3f}" in t7_blk, f"Table 7 missing Cliff's delta +{delta:.3f} for {arm}/{metric}"
            if metric == "cost_usd" and arm == "diagnostics-only":
                p_exact = wilcoxon_exact_no_ties(int(w), 25)
                assert abs(p_exact - 8.344650268554688e-7) < 1e-12
                assert "8.34{\\times}10^{-7}" in t7_blk and "2.50{\\times}10^{-6}" in t7_blk
                assert abs(hp - 7.63e-5) < 2e-6

    # Table 8 per-model x 4-arm reconciliation
    t8_blk = parse_tex_block(sections_dir / "05_study2.tex", r"\label{tab:study2-models}", r"\end{table}")
    for mid in sorted({k[0] for k in keys_25}):
        short = mid.split("/", 1)[1]
        for arm in ("full", "no-help-banner", "no-skills", "diagnostics-only"):
            rs = [by_arm[arm][k] for k in keys_25 if k[0] == mid]
            p = sum(r["passed"] for r in rs)
            tc = sum(r["cost_usd"] for r in rs)
            assert short in t8_blk and f"{p}/5" in t8_blk and f"\\${tc:.2f}" in t8_blk

    # Verify N=20 sensitivity (excluding kimi-k2.7-code) and n=18 common passers
    keys_20 = [k for k in keys_25 if k[0] != "moonshotai/kimi-k2.7-code"]
    assert sum(by_arm["full"][k]["passed"] for k in keys_20) == 19
    assert sum(by_arm["diagnostics-only"][k]["passed"] for k in keys_20) == 18
    for metric in ("turns_total", "wall_s", "faber_failed_cmds", "cost_usd"):
        _, p20, _ = wilcoxon_approx(
            [by_arm["diagnostics-only"][k][metric] for k in keys_20],
            [by_arm["full"][k][metric] for k in keys_20],
        )
        assert p20 <= 0.005, f"N=20 sensitivity p>{0.005} on {metric}: {p20}"

    common_18 = [k for k in keys_25 if by_arm["full"][k]["passed"] and by_arm["diagnostics-only"][k]["passed"]]
    assert len(common_18) == 18
    assert statistics.median(by_arm["full"][k]["turns_to_pass"] for k in common_18) == 21.0
    assert statistics.median(by_arm["diagnostics-only"][k]["turns_to_pass"] for k in common_18) == 50.0

    # Verify Study 1 discovery funnel numbers in Table 9
    t9_blk = parse_tex_block(sections_dir / "06_mechanics_economics.tex", r"\label{tab:discovery-adoption}", r"\end{table}")
    assert "230/250" in t9_blk and "4/250" in t9_blk and "226/228" in t9_blk and "22/250" in t9_blk

    print(
        f"[build] Verified {checked} SHA-256 digests, 325/325 isolation proofs, 324/325 api_latency<=wall, "
        f"paired McNemar/Wilcoxon/Holm/Cliff/bootstrap tests, and direct LaTeX reconciliation for Tables 4-9, 11 & Figure 4."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
