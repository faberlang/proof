#!/usr/bin/env python3
"""Verify Paper 11 permanent receipts AND directly reconcile every published
empirical LaTeX table (Tables 4-11) and figure (Figures 2-4) row-by-row and
cell-by-cell against `runs/2026-12-08-v1.33.0/`.

Recomputes exact two-sided McNemar, Fisher exact, tie-corrected Wilcoxon signed-
rank, Holm-Bonferroni adjustments, Cliff's delta, and deterministic seeded
10,000-resample paired bootstrap 95% CIs using Python stdlib only.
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
from datetime import datetime, timedelta
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def subcmd_count(trial: dict, cmd: str) -> int:
    val = (trial.get("faber_by_subcmd") or {}).get(cmd, 0)
    return int(val["total"]) if isinstance(val, dict) else int(val)


def first_disc_step(trial: dict) -> int | None:
    d = trial["discovery"]
    steps = [d.get(k) for k in ("ran_help", "ran_skill_read", "ran_doc", "ran_explain", "ran_corpus") if d.get(k) is not None]
    return min(steps) if steps else None


def mcnemar_exact_two_sided(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def fisher_exact_two_sided(a: int, b: int, c: int, d: int) -> float:
    n = a + b + c + d
    r1 = a + b
    c1 = a + c

    def prob(x: int) -> float:
        return math.comb(r1, x) * math.comb(n - r1, c1 - x) / math.comb(n, c1)

    p0 = prob(a)
    lo = max(0, r1 + c1 - n)
    hi = min(r1, c1)
    return min(1.0, sum(prob(x) for x in range(lo, hi + 1) if prob(x) <= p0 + 1e-12))


def wilcoxon_approx(y: list[float], x: list[float]) -> tuple[float, float, int]:
    """Two-sided paired Wilcoxon signed-rank test (zero_method='wilcox',
    average-rank tie adjustment, normal approximation without continuity correction).
    """
    diffs = [b - a for a, b in zip(x, y) if b != a]
    n = len(diffs)
    if n == 0:
        return 0.0, 1.0, 0
    abs_sorted = sorted((abs(d), d) for d in diffs)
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


def iqr_bounds(vals: list[float]) -> tuple[float, float]:
    s = sorted(vals)
    n = len(s)
    # Match numpy percentile(25, 75) linear interpolation
    def pct(p: float) -> float:
        idx = (n - 1) * p
        lo = int(math.floor(idx))
        hi = int(math.ceil(idx))
        return s[lo] + (s[hi] - s[lo]) * (idx - lo)

    return pct(0.25), pct(0.75)


def parse_tex_block(path: Path, start_marker: str, end_marker: str) -> str:
    txt = path.read_text(encoding="utf-8")
    i = txt.index(start_marker)
    j = txt.index(end_marker, i)
    return txt[i:j]


def unwrap_cmd(s: str, cmd: str) -> str:
    prefix = f"\\{cmd}{{"
    while prefix in s:
        i = s.index(prefix)
        j = i + len(prefix)
        depth = 1
        while j < len(s) and depth > 0:
            if s[j] == "{":
                depth += 1
            elif s[j] == "}":
                depth -= 1
            j += 1
        s = s[:i] + s[i + len(prefix) : j - 1] + s[j:]
    return s


def strip_tex(cell: str) -> str:
    s = cell.strip()
    for cmd in ("textbf", "emph", "code"):
        s = unwrap_cmd(s, cmd)
    s = s.replace(r"\,", " ")
    s = s.replace(r"\_", "_")
    s = s.replace(r"\%", "%")
    s = s.replace(r"\$", "\x00USD\x00")
    s = s.replace(r"{\times}", "x")
    s = s.replace(r"\times", "x")
    s = s.replace(r"\cdot", "·")
    s = s.replace(r"\infty", "inf")
    s = s.replace("--", "-")
    s = s.replace("{=}", "=")
    s = s.replace("$", "")
    s = s.replace("\x00USD\x00", "$")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def parse_latex_rows(block: str) -> list[list[str]]:
    m = re.search(r"\\midrule\s*(.*?)\\bottomrule", block, flags=re.DOTALL)
    assert m, "could not locate \\midrule ... \\bottomrule in LaTeX table block"
    rows: list[list[str]] = []
    for raw in m.group(1).splitlines():
        line = raw.strip()
        if not line or line.startswith("%") or line == r"\midrule":
            continue
        assert line.endswith(r"\\"), f"unexpected table row without trailing \\\\: {line}"
        line = line[:-2].strip()
        cells = [strip_tex(c) for c in line.split("&")]
        rows.append(cells)
    return rows


def assert_p_exact_precision(token: str, expected: float, label: str) -> None:
    """Compare a published p-value string against `expected` rounded to the exact
    printed decimal/mantissa precision (zero loose relative tolerance).
    """
    t = token.strip().replace(" ", "")
    m_sci = re.match(r"^([0-9]+(?:\.([0-9]+))?)x10\^\{(-?\d+)\}$", t)
    if m_sci:
        mant_dec = len(m_sci.group(2) or "")
        fmt = f"{expected:.{mant_dec}e}"
        m_exp = re.match(r"^([0-9.]+)e([+-]\d+)$", fmt)
        assert m_exp
        exp_str = f"{m_exp.group(1)}x10^{{{int(m_exp.group(2))}}}"
        assert t == exp_str, f"{label}: published {t!r} != exact rounded {exp_str!r} (raw={expected:.6g})"
        return
    m_dec = re.match(r"^([0-9]+)\.([0-9]+)$", t)
    assert m_dec, f"{label}: unrecognized p-value token {t!r}"
    decimals = len(m_dec.group(2))
    exp_str = f"{expected:.{decimals}f}"
    assert t == exp_str, f"{label}: published {t!r} != exact rounded {exp_str!r} (raw={expected:.6g})"


def fmt_signed_usd(val: float) -> str:
    sign = "+" if val >= 0 else "-"
    return f"{sign}${abs(val):.3f}"


def fmt_signed_int(val: float) -> str:
    iv = int(round(val))
    if iv > 0:
        return f"+{iv}"
    if iv < 0:
        return f"-{abs(iv)}"
    return "0"


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} <runs-snapshot-dir>", file=sys.stderr)
        return 64

    runs_dir = Path(sys.argv[1]).resolve()
    paper_dir = runs_dir.parent.parent
    sections_dir = paper_dir / "sections"

    # 1. Verify SHA256SUMS.txt byte-for-byte
    sums_path = runs_dir / "SHA256SUMS.txt"
    assert sums_path.is_file(), f"missing {sums_path}"
    checked = 0
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected_hash, rel = line.split(None, 1)
        rel = rel.lstrip("*")
        target = runs_dir / rel
        assert target.is_file(), f"missing file listed in SHA256SUMS.txt: {target}"
        actual_hash = sha256_file(target)
        assert actual_hash == expected_hash, f"SHA-256 mismatch for {rel}: {actual_hash} != {expected_hash}"
        checked += 1
    assert checked >= 6, f"expected >= 6 SHA-256 entries, got {checked}"

    # 2. Load & reconcile permanent JSON + JSONL receipts
    main_rows = load_jsonl(runs_dir / "main_25x10_full.jsonl")
    abl_rows = load_jsonl(runs_dir / "ablations_5x5x3_hardened.jsonl")
    fac_rows = load_jsonl(runs_dir / "factorial_4arm_5x5.jsonl")
    main_json = json.loads((runs_dir / "main_25x10_full.json").read_text(encoding="utf-8"))["trials"]
    abl_json = json.loads((runs_dir / "ablations_5x5x3_hardened.json").read_text(encoding="utf-8"))["trials"]
    assert (len(main_rows), len(abl_rows), len(fac_rows)) == (250, 75, 100)
    assert (len(main_json), len(abl_json)) == (250, 75)

    main_by_slug = {r["trial_slug"]: r for r in main_rows}
    abl_by_slug = {r["trial_slug"]: r for r in abl_rows}
    main_json_by_slug = {r["trial_slug"]: r for r in main_json}
    abl_json_by_slug = {r["trial_slug"]: r for r in abl_json}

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

    # Restored Study 1 headline & code-writer invariants
    assert sum(r["passed"] for r in main_rows) == 163
    assert sum(r["passed"] for r in main_rows if r["task_split"] == "calibration") == 71
    assert sum(r["passed"] for r in main_rows if r["task_split"] == "held-out") == 92
    assert sum(r["compiles_clean"] for r in main_rows) == 197
    assert sum(r["warnings_clean"] for r in main_rows) == 180
    assert sum(r["format_clean"] for r in main_rows) == 80
    assert abs(sum(r["cost_usd"] for r in main_rows) - 81.9634) < 0.01
    assert abs(sum(r["cost_usd"] for r in abl_rows) - 18.2797) < 0.01
    writers = [t for t in main_json if t.get("first_write_step") is not None]
    non_writers = [t for t in main_json if t.get("first_write_step") is None]
    assert len(writers) == 228 and len(non_writers) == 22
    assert sum(t["passed"] for t in non_writers) == 0

    by_tier = defaultdict(list)
    by_task = defaultdict(list)
    by_model = defaultdict(list)
    for r in main_rows:
        by_tier[r["model_tier"]].append(r)
        by_task[r["task_id"]].append(r)
        by_model[r["model_id"]].append(r)

    # 3. Table 4 (tab:study1-tiers) — row-and-column check across all 11 columns
    t4_rows = parse_latex_rows(parse_tex_block(sections_dir / "04_study1.tex", r"\label{tab:study1-tiers}", r"\end{table}"))
    assert len(t4_rows) == 7, f"expected 7 rows in Table 4, got {len(t4_rows)}"
    t4_map = {r[0]: r for r in t4_rows}
    for tier, rs in by_tier.items():
        row = t4_map[tier]
        n = len(rs)
        nm = len({r["model_id"] for r in rs})
        p = sum(r["passed"] for r in rs)
        cal = [r for r in rs if r["task_split"] == "calibration"]
        held = [r for r in rs if r["task_split"] == "held-out"]
        wf = sum(r["warnings_clean"] for r in rs)
        fc = sum(r["format_clean"] for r in rs)
        mt = statistics.median(r["turns_total"] for r in rs)
        mw = statistics.median(r["wall_s"] for r in rs)
        af = sum(r["faber_failed_cmds"] for r in rs) / n
        tc = sum(r["cost_usd"] for r in rs)
        assert row == [
            tier,
            f"{nm} ({n})",
            f"{p}/{n} ({100*p/n:.1f}%)",
            f"{100*sum(r['passed'] for r in cal)/len(cal):.1f}%",
            f"{100*sum(r['passed'] for r in held)/len(held):.1f}%",
            f"{wf}/{n}",
            f"{fc}/{n}",
            f"{mt:.1f}",
            f"{mw:.1f} s",
            f"{af:.1f}",
            f"${tc:.2f}",
        ], f"Table 4 cell mismatch for {tier}: got {row}"
    tot_row = t4_map["All 25 Models"]
    assert tot_row == [
        "All 25 Models",
        "25 (250)",
        "163/250 (65.2%)",
        "71.0%",
        "61.3%",
        "180/250",
        "80/250",
        f"{statistics.median(r['turns_total'] for r in main_rows):.1f}",
        f"{statistics.median(r['wall_s'] for r in main_rows):.1f} s",
        f"{sum(r['faber_failed_cmds'] for r in main_rows)/250:.1f}",
        f"${sum(r['cost_usd'] for r in main_rows):.2f}",
    ], f"Table 4 total row mismatch: {tot_row}"

    # 4. Figure 2 (fig:study1-tiers) — verify both Calibration and Held-Out bar coordinates
    fig2_blk = parse_tex_block(sections_dir / "04_study1.tex", r"\begin{figure}", r"\label{fig:study1-tiers}")
    fig2_plots = re.findall(r"\\addplot\[[^\]]*\]\s*coordinates\s*\{(.*?)\};", fig2_blk, flags=re.DOTALL)
    assert len(fig2_plots) == 2, f"expected 2 addplot series in Figure 2, got {len(fig2_plots)}"
    cal_coords = dict((k, float(v)) for k, v in re.findall(r"\(([a-z-]+),([0-9.]+)\)", fig2_plots[0]))
    held_coords = dict((k, float(v)) for k, v in re.findall(r"\(([a-z-]+),([0-9.]+)\)", fig2_plots[1]))
    assert len(cal_coords) == 6 and len(held_coords) == 6
    for tier, rs in by_tier.items():
        cal = [r for r in rs if r["task_split"] == "calibration"]
        held = [r for r in rs if r["task_split"] == "held-out"]
        assert cal_coords[tier] == round(100 * sum(r["passed"] for r in cal) / len(cal), 1), f"Fig 2 cal {tier}"
        assert held_coords[tier] == round(100 * sum(r["passed"] for r in held) / len(held), 1), f"Fig 2 held {tier}"

    # 5. Table 5 (tab:study1-scenarios) — row-and-column check across all 11 columns
    t5_rows = parse_latex_rows(parse_tex_block(sections_dir / "04_study1.tex", r"\label{tab:study1-scenarios}", r"\end{table}"))
    assert len(t5_rows) == 10
    t5_map = {r[0]: r for r in t5_rows}
    for task, rs in by_task.items():
        row = t5_map[task]
        p = sum(r["passed"] for r in rs)
        split = "Cal" if rs[0]["task_split"] == "calibration" else "Held"
        comp = sum(r["compiles_clean"] for r in rs)
        wf = sum(r["warnings_clean"] for r in rs)
        fc = sum(r["format_clean"] for r in rs)
        mt_all = statistics.median(r["turns_total"] for r in rs)
        mt_pass = statistics.median(r["turns_total"] for r in rs if r["passed"])
        mtp = statistics.median(r["turns_to_pass"] for r in rs if r["passed"] and r["turns_to_pass"] is not None)
        mw = statistics.median(r["wall_s"] for r in rs)
        tc = sum(r["cost_usd"] for r in rs)
        assert row == [
            task,
            split,
            f"{p}/25",
            f"{100*p/25:.1f}",
            f"{comp}/25",
            f"{wf}/25",
            f"{fc}/25",
            f"{mt_all:.1f} / {mt_pass:.1f}",
            f"{mtp:.1f}",
            f"{mw:.1f} s",
            f"${tc:.2f}",
        ], f"Table 5 cell mismatch for {task}: got {row}"

    # 6. Appendix Table 11 (tab:full-25) — all 25 models row-by-row across ALL columns (incl. providers & status)
    app_rows = parse_latex_rows(
        parse_tex_block(sections_dir / "appendix_full_scoreboard.tex", r"\label{tab:full-25}", r"\end{table}")
    )
    assert len(app_rows) == 25
    app_map = {r[1]: r for r in app_rows}
    by_model_json = defaultdict(list)
    for t in main_json:
        by_model_json[t["model_id"]].append(t)
    for mid, rs in by_model.items():
        row = app_map[mid]
        jrs = by_model_json[mid]
        p = sum(r["passed"] for r in rs)
        cal = sum(r["passed"] for r in rs if r["task_split"] == "calibration")
        held = sum(r["passed"] for r in rs if r["task_split"] == "held-out")
        wf = sum(r["warnings_clean"] for r in rs)
        fc = sum(r["format_clean"] for r in rs)
        mt = statistics.median(r["turns_total"] for r in rs)
        mw = statistics.median(r["wall_s"] for r in rs)
        af = sum(r["faber_failed_cmds"] for r in rs) / len(rs)
        tc = sum(r["cost_usd"] for r in rs)
        assert row[1:12] == [
            mid,
            rs[0]["model_tier"],
            f"{p}/10",
            f"{cal}/4",
            f"{held}/6",
            f"{wf}/10",
            f"{fc}/10",
            f"{mt:.1f}",
            f"{mw:.1f} s",
            f"{af:.1f}",
            f"${tc:.2f}",
        ], f"Appendix Table 11 cell mismatch for {mid}: got {row[1:12]}"

        # Column 12: Providers Used (exact sorted first 3, Amazon Bedrock -> Bedrock, plus +N)
        provs = sorted({prov for t in jrs for prov in (t.get("providers_used") or [])})
        short_provs = ["Bedrock" if pv == "Amazon Bedrock" else pv for pv in provs]
        if len(short_provs) <= 3:
            expected_provs = ", ".join(short_provs)
        else:
            expected_provs = ", ".join(short_provs[:3]) + f", +{len(short_provs) - 3}"
        assert row[12] == expected_provs, f"Appendix Table 11 providers mismatch for {mid}: {row[12]!r} != {expected_provs!r}"

        # Column 13: Status Notes — exact full-cell match generated from receipts (no substring matching)
        status_note = row[13]
        tos = [t for t in jrs if t["status"] == "timeout"]
        to_pass = sum(t["passed"] for t in tos)
        errs = [t for t in jrs if t["status"] == "error"]
        zero_steps = sum(1 for t in jrs if t.get("tool_steps", 0) == 0)
        comp = sum(t["compiles_clean"] for t in jrs)
        max_cost = max(t["cost_usd"] for t in jrs)
        if not tos and not errs and zero_steps == 0:
            expected_status = "all ok"
        elif errs and not tos:
            assert len(errs) == 1 and errs[0]["task_id"] == "03-ledger-cli"
            expected_status = "1 error (Groq 400 on 03)"
        elif zero_steps > 0 and not tos and not errs:
            expected_status = f"{zero_steps}/10 tool_steps=0"
        else:
            word = "timeout" if len(tos) == 1 else "timeouts"
            if to_pass == 0:
                expected_status = f"{len(tos)} {word}"
            elif len(tos) == 1 and to_pass == 1:
                expected_status = "1 timeout (passed)"
            elif max_cost > 2.50:
                expected_status = f"{len(tos)} timeouts ({to_pass} pass); ${max_cost:.4f}"
            elif mid == "google/gemini-3.8-flash":
                expected_status = f"{len(tos)} timeouts ({to_pass} pass; {comp} compile)"
            else:
                expected_status = f"{len(tos)} timeouts ({to_pass} passed)"
        assert status_note == expected_status, (
            f"Appendix Table 11 status mismatch for {mid}: got {status_note!r}, expected {expected_status!r}"
        )

    # 7. Study 2 Tables 6, 7, 8, 10 & Figure 3
    arms = ("full", "no-help-banner", "no-skills", "diagnostics-only")
    by_arm = {arm: {(r["model_id"], r["task_id"]): r for r in fac_rows if r["ablation_arm"] == arm} for arm in arms}
    keys_25 = sorted(by_arm["full"].keys())

    # Table 6 (tab:study2-arms) — row-and-column check across all 10 columns
    t6_rows = parse_latex_rows(parse_tex_block(sections_dir / "05_study2.tex", r"\label{tab:study2-arms}", r"\end{table}"))
    assert len(t6_rows) == 4
    t6_map = {r[0]: r for r in t6_rows}
    arm_metrics = {}
    for arm in arms:
        rs = list(by_arm[arm].values())
        p = sum(r["passed"] for r in rs)
        wf = sum(r["warnings_clean"] for r in rs)
        fc = sum(r["format_clean"] for r in rs)
        tos = [r for r in rs if r["status"] == "timeout"]
        to_pass = sum(r["passed"] for r in tos)
        mt = statistics.median(r["turns_total"] for r in rs)
        tq1, tq3 = iqr_bounds([r["turns_total"] for r in rs])
        mtp = statistics.median(r["turns_to_pass"] for r in rs if r["passed"] and r["turns_to_pass"] is not None)
        mw = statistics.median(r["wall_s"] for r in rs)
        wq1, wq3 = iqr_bounds([r["wall_s"] for r in rs])
        af = sum(r["faber_failed_cmds"] for r in rs) / len(rs)
        mf = statistics.median(r["faber_failed_cmds"] for r in rs)
        tc = sum(r["cost_usd"] for r in rs)
        mc = statistics.median(r["cost_usd"] for r in rs)
        arm_metrics[arm] = (mt, mw, tc, af)
        assert t6_map[arm] == [
            arm,
            f"{p}/25 ({int(round(100*p/25))}%)",
            f"{wf}/25",
            f"{fc}/25",
            f"{len(tos)} ({to_pass} pass)",
            f"{mt:.1f} ({int(round(tq1))}-{int(round(tq3))})",
            f"{mtp:.1f}",
            f"{int(round(mw))} s ({int(round(wq1))}-{int(round(wq3))})",
            f"{af:.1f} ({mf:.1f})",
            f"${tc:.2f} (${mc:.3f})",
        ], f"Table 6 cell mismatch for {arm}: got {t6_map[arm]}"

    # Figure 3 (fig:study2-ablation) — verify all 4 series x 4 arms multipliers
    fig3_blk = parse_tex_block(sections_dir / "05_study2.tex", r"\begin{figure}", r"\label{fig:study2-ablation}")
    fig3_plots = re.findall(r"\\addplot\[[^\]]*\]\s*coordinates\s*\{(.*?)\};", fig3_blk, flags=re.DOTALL)
    assert len(fig3_plots) == 4, f"expected 4 addplot series in Figure 3, got {len(fig3_plots)}"
    full_vals = arm_metrics["full"]
    for series_idx, plot_txt in enumerate(fig3_plots):
        coords = dict((k, float(v)) for k, v in re.findall(r"\(([a-z-]+),([0-9.]+)\)", plot_txt))
        assert set(coords) == set(arms)
        for arm in arms:
            expected_mult = round(arm_metrics[arm][series_idx] / full_vals[series_idx], 2)
            assert coords[arm] == expected_mult, f"Figure 3 series {series_idx} arm {arm}: {coords[arm]} != {expected_mult}"

    # Table 7 (tab:study2-stats) — verify EVERY row and EVERY column (including raw p, Holm p, CI, W, Cliff's delta)
    t7_blk = parse_tex_block(sections_dir / "05_study2.tex", r"\label{tab:study2-stats}", r"\end{table}")
    t7_rows = parse_latex_rows(t7_blk)
    assert len(t7_rows) == 15, f"expected 15 rows in Table 7, got {len(t7_rows)}"
    t7_map = {(r[0], r[1].rstrip("*")): r for r in t7_rows}
    abl_arms = ("no-help-banner", "no-skills", "diagnostics-only")

    # McNemar 3 rows
    mc_raw = []
    mc_bc = []
    for arm in abl_arms:
        b = sum(1 for k in keys_25 if by_arm["full"][k]["passed"] and not by_arm[arm][k]["passed"])
        c = sum(1 for k in keys_25 if not by_arm["full"][k]["passed"] and by_arm[arm][k]["passed"])
        mc_bc.append((arm, b, c))
        mc_raw.append(mcnemar_exact_two_sided(b, c))
    mc_holm = holm_adjust(mc_raw)
    for (arm, b, c), rp, hp in zip(mc_bc, mc_raw, mc_holm):
        row = t7_map[(arm, "passed (McNemar)")]
        delta_pp = int(round(100 * (c - b) / 25))
        assert row[2].startswith(f"{b}-{c}"), f"Table 7 McNemar dir {arm}: {row[2]}"
        assert row[3] == f"{delta_pp} pp", f"Table 7 McNemar pp {arm}: {row[3]}"
        assert row[5] == f"b={b}, c={c}", f"Table 7 McNemar stat {arm}: {row[5]}"
        m_p = re.match(r"^([0-9.]+)\s*\(([0-9.]+)\)$", row[6])
        assert m_p, f"Table 7 McNemar p format {arm}: {row[6]}"
        assert_p_exact_precision(m_p.group(1), rp, f"Table 7 McNemar raw p {arm}")
        assert_p_exact_precision(m_p.group(2), hp, f"Table 7 McNemar Holm p {arm}")

    # 12 continuous rows (4 metrics x 3 arms)
    for metric in ("turns_total", "wall_s", "faber_failed_cmds", "cost_usd"):
        raw_ps = []
        calc_rows = []
        for arm in abl_arms:
            x = [by_arm["full"][k][metric] for k in keys_25]
            y = [by_arm[arm][k][metric] for k in keys_25]
            w, p_approx, _ = wilcoxon_approx(y, x)
            delta = cliffs_delta(y, x)
            ci_lo, ci_hi = paired_bootstrap_ci(y, x)
            pos = sum(1 for a, b in zip(x, y) if b > a)
            neg = sum(1 for a, b in zip(x, y) if b < a)
            tie = sum(1 for a, b in zip(x, y) if b == a)
            med_ratio = statistics.median(y) / statistics.median(x)
            pair_ratios = [b / a for a, b in zip(x, y) if a > 0]
            pair_med_ratio = statistics.median(pair_ratios)
            med_diff = statistics.median(b - a for a, b in zip(x, y))
            raw_ps.append(p_approx)
            calc_rows.append((arm, pos, neg, tie, med_ratio, pair_med_ratio, med_diff, ci_lo, ci_hi, w, p_approx, delta))
        holms = holm_adjust(raw_ps)
        for (arm, pos, neg, tie, mr, pmr, md, lo, hi, w, rp, delta), hp in zip(calc_rows, holms):
            row = t7_map[(arm, metric)]
            assert row[2] == f"{pos}+ / {neg}- / {tie}=", f"Table 7 pairs {arm}/{metric}: {row[2]}"
            assert row[3] == f"{mr:.2f}x ({pmr:.2f}x)", f"Table 7 ratios {arm}/{metric}: {row[3]} vs {mr:.2f}x ({pmr:.2f}x)"
            if metric == "cost_usd":
                expected_ci = f"{fmt_signed_usd(md)} [{fmt_signed_usd(lo)}, {fmt_signed_usd(hi)}]"
            elif metric == "wall_s":
                expected_ci = f"{fmt_signed_int(md)} s [{fmt_signed_int(lo)}, {fmt_signed_int(hi)}]"
            else:
                expected_ci = f"{md:+.1f} [{fmt_signed_int(lo)}, {fmt_signed_int(hi)}]"
            assert row[4] == expected_ci, f"Table 7 Med Delta/CI {arm}/{metric}: got {row[4]!r}, expected {expected_ci!r}"
            assert row[5] == f"W={w:.1f}", f"Table 7 W {arm}/{metric}: {row[5]}"
            m_p = re.match(r"^([^\s(]+)\s*\(([^)]+)\)$", row[6])
            assert m_p, f"Table 7 p format {arm}/{metric}: {row[6]}"
            assert_p_exact_precision(m_p.group(1), rp, f"Table 7 raw p {arm}/{metric}")
            assert_p_exact_precision(m_p.group(2), hp, f"Table 7 Holm p {arm}/{metric}")
            assert row[7] == f"+{delta:.3f}", f"Table 7 Cliff {arm}/{metric}: {row[7]} vs +{delta:.3f}"

        # Verify exact zero-tie permutation footnote for cost_usd
        if metric == "cost_usd":
            exact_ps = [wilcoxon_exact_no_ties(int(r[9]), 25) for r in calc_rows]
            exact_holms = holm_adjust(exact_ps)
            assert abs(exact_ps[0] - 0.071) < 0.001 and "p=0.071" in t7_blk
            assert abs(exact_ps[1] - 0.0025) < 0.0001 and "p=0.0025" in t7_blk
            assert abs(exact_holms[1] - 0.0050) < 0.0002 and "0.0050" in t7_blk
            assert abs(exact_ps[2] - 8.344650268554688e-7) < 1e-12 and "8.34{\\times}10^{-7}" in t7_blk
            assert abs(exact_holms[2] - 2.5033950805664062e-6) < 1e-12 and "2.50{\\times}10^{-6}" in t7_blk

    # Table 8 (tab:study2-models) — all 5 models x 4 arms cell-by-cell
    t8_rows = parse_latex_rows(parse_tex_block(sections_dir / "05_study2.tex", r"\label{tab:study2-models}", r"\end{table}"))
    assert len(t8_rows) == 5
    t8_map = {r[0].rstrip("*"): r for r in t8_rows}
    for mid in sorted({k[0] for k in keys_25}):
        short = mid.split("/", 1)[1]
        row = t8_map[short]
        assert row[1] == by_arm["full"][(mid, keys_25[0][1])]["model_tier"]
        for col_idx, arm in enumerate(arms, start=2):
            rs = [by_arm[arm][k] for k in keys_25 if k[0] == mid]
            p = sum(r["passed"] for r in rs)
            mt = int(round(statistics.median(r["turns_total"] for r in rs)))
            af = sum(r["faber_failed_cmds"] for r in rs) / len(rs)
            tc = sum(r["cost_usd"] for r in rs)
            expected_cell = f"{p}/5 · T={mt} · F={af:.1f} · ${tc:.2f}"
            assert row[col_idx] == expected_cell, f"Table 8 mismatch {short}/{arm}: got {row[col_idx]!r}, expected {expected_cell!r}"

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

    # Verify Study 2 wave UTC finish windows (nearest-minute rounded), matched-cell time gaps,
    # and kimi-k2.7-code slow-turn & timeout counts directly against prose + Table 8 footnote.
    def round_hhmm(dt: datetime) -> str:
        rounded = dt + timedelta(seconds=30)
        return rounded.strftime("%H:%M")

    fac_slugs = {r["trial_slug"] for r in fac_rows}
    fac_json = [t for t in main_json + abl_json if t["trial_slug"] in fac_slugs]
    full_ts = [datetime.fromisoformat(t["finished_at"]) for t in fac_json if t["ablation_arm"] == "full"]
    hard_ts = [datetime.fromisoformat(t["finished_at"]) for t in fac_json if t["ablation_arm"] != "full"]
    full_win = f"{round_hhmm(min(full_ts))}--{round_hhmm(max(full_ts))}"
    hard_win = f"{round_hhmm(min(hard_ts))}--{round_hhmm(max(hard_ts))}"

    full_dt_by_k = {(t["model_id"], t["task_id"]): datetime.fromisoformat(t["finished_at"]) for t in fac_json if t["ablation_arm"] == "full"}
    cell_gaps_h = [
        (datetime.fromisoformat(t["finished_at"]) - full_dt_by_k[(t["model_id"], t["task_id"])]).total_seconds() / 3600.0
        for t in fac_json
        if t["ablation_arm"] != "full"
    ]
    gap_lo, gap_hi = f"{min(cell_gaps_h):.1f}", f"{max(cell_gaps_h):.1f}"
    gap_approx_tex = f"$\\approx {gap_lo}$--${gap_hi}$"

    kimi_full = [t for t in fac_json if t["model_id"] == "moonshotai/kimi-k2.7-code" and t["ablation_arm"] == "full"]
    kimi_hard = [t for t in fac_json if t["model_id"] == "moonshotai/kimi-k2.7-code" and t["ablation_arm"] != "full"]
    kimi_full_win = f"{round_hhmm(min(datetime.fromisoformat(t['finished_at']) for t in kimi_full))}--{round_hhmm(max(datetime.fromisoformat(t['finished_at']) for t in kimi_full))}"
    kimi_hard_win = f"{round_hhmm(min(datetime.fromisoformat(t['finished_at']) for t in kimi_hard))}--{round_hhmm(max(datetime.fromisoformat(t['finished_at']) for t in kimi_hard))}"
    kimi_slow = [t for t in kimi_hard if (t["api_latency_s"] / t["turns_total"]) >= 6.0]
    kimi_slow_to = sum(t["status"] == "timeout" for t in kimi_slow)
    kimi_diag_drops = [
        t for t in kimi_hard
        if t["ablation_arm"] == "diagnostics-only" and not t["passed"] and by_arm["full"][(t["model_id"], t["task_id"])]["passed"]
    ]
    kimi_diag_slow_drops = sum((t["api_latency_s"] / t["turns_total"]) >= 6.0 for t in kimi_diag_drops)

    main_tex = (paper_dir / "main.tex").read_text(encoding="utf-8")
    s1_tex = (sections_dir / "01_intro.tex").read_text(encoding="utf-8")
    s5_tex = (sections_dir / "05_study2.tex").read_text(encoding="utf-8")
    s7_tex = (sections_dir / "07_related_threats_conclusion.tex").read_text(encoding="utf-8")
    t8_full_blk = parse_tex_block(sections_dir / "05_study2.tex", r"\label{tab:study2-models}", r"\end{table}")

    assert f"unshimmed \\code{{full}} cells finishing {gap_approx_tex}\\,h before matched cells across the three hardened arms" in main_tex
    assert f"under the unshimmed image, finishing {gap_approx_tex}\\,h before matched cells across the three hardened arms" in s1_tex
    assert f"finishing {gap_approx_tex} hours before each matched hardened cell" in s7_tex
    assert f"finished {full_win}~UTC under \\code{{linux\\_netns\\_unshare}}" in s5_tex
    assert (
        f"finished {gap_approx_tex} hours later per matched cell ({hard_win}~UTC under \\code{{linux\\_netns\\_unshare+setgid\\_exec\\_only\\_shim}}"
        in s5_tex
    )
    assert (
        f"Study~1's \\code{{full}} wave ({kimi_full_win}~UTC for \\code{{kimi-k2.7-code}}) and the hardened wave ({kimi_hard_win}~UTC)"
        in s5_tex
    )
    assert f"{len(kimi_slow)}/{len(kimi_hard)} hardened trials, {kimi_slow_to} of which timed out, including {kimi_diag_slow_drops} of the {len(kimi_diag_drops)}" in s5_tex
    assert f"{len(kimi_slow)}/{len(kimi_hard)} hardened trials ({kimi_slow_to} timed out)" in t8_full_blk
    assert f"{len(kimi_slow)}/{len(kimi_hard)} hardened trials ({kimi_slow_to} of which timed out, including {kimi_diag_slow_drops} of the {len(kimi_diag_drops)}" in s7_tex

    # 8. Table 9 (tab:discovery-adoption) — all 10 rows cell-by-cell directly from main_25x10_full.json
    t9_rows = parse_latex_rows(
        parse_tex_block(sections_dir / "06_mechanics_economics.tex", r"\label{tab:discovery-adoption}", r"\end{table}")
    )
    assert len(t9_rows) == 10
    funnel_specs = [
        (main_json, lambda r: r["discovery"].get("ran_help") is not None),
        (main_json, lambda r: r["discovery"].get("ran_help") is None and subcmd_count(r, "help") > 0),
        (main_json, lambda r: r["discovery"].get("ran_help") is not None or subcmd_count(r, "help") > 0),
        (main_json, lambda r: r["discovery"].get("ran_skill_read") is not None),
        (main_json, lambda r: r["discovery"].get("ran_doc") is not None),
        (main_json, lambda r: r["discovery"].get("ran_explain") is not None),
        (main_json, lambda r: r["discovery"].get("ran_corpus") is not None),
        (main_json, lambda r: r["discovery"].get("ran_init") is not None),
        (writers, lambda r: (ds := first_disc_step(r)) is not None and ds < r["first_write_step"]),
    ]
    for idx, (subset, pred) in enumerate(funnel_specs):
        row = t9_rows[idx]
        up = sum(1 for r in subset if pred(r) and r["passed"])
        uf = sum(1 for r in subset if pred(r) and not r["passed"])
        np_ = sum(1 for r in subset if not pred(r) and r["passed"])
        nf = sum(1 for r in subset if not pred(r) and not r["passed"])
        u, nu = up + uf, np_ + nf
        tot_p, tot_f = up + np_, uf + nf
        p_val = fisher_exact_two_sided(up, uf, np_, nf)
        odds = (up * nf) / (uf * np_) if (uf * np_) else float("inf")
        assert row[1] == f"{u}/{len(subset)} ({100*u/len(subset):.1f}%)", f"Table 9 row {idx} col 1: {row[1]}"
        assert row[2] == f"{up} ({100*up/tot_p:.1f}%)", f"Table 9 row {idx} col 2: {row[2]}"
        assert row[3] == f"{uf}/{tot_f} ({100*uf/tot_f:.1f}%)", f"Table 9 row {idx} col 3: {row[3]}"
        assert row[4] == f"{100*up/u:.1f}% vs.\\ {100*np_/nu:.1f}%", f"Table 9 row {idx} col 4: {row[4]}"
        m_or = re.match(r"^(inf|[0-9.]+)\s*\(p = ([^)]+)\)$", row[5])
        assert m_or, f"Table 9 row {idx} col 5 format: {row[5]}"
        if math.isinf(odds):
            assert m_or.group(1) == "inf", f"Table 9 row {idx} OR expected inf, got {m_or.group(1)}"
        else:
            assert m_or.group(1) == f"{odds:.2f}", f"Table 9 row {idx} OR {m_or.group(1)} != {odds:.2f}"
        assert_p_exact_precision(m_or.group(2), p_val, f"Table 9 row {idx} Fisher p")
    # Row 9: excluded non-writing trials
    nw_disc = sum(1 for r in non_writers if first_disc_step(r) is not None or subcmd_count(r, "help") > 0)
    assert t9_rows[9][1:5] == [
        "22/250 (8.8%)",
        "0 (0.0%)",
        "22/87 (25.3%)",
        f"{nw_disc} disc / {len(non_writers) - nw_disc} no-disc",
    ], f"Table 9 non-writers row mismatch: {t9_rows[9]}"

    # 9. Table 10 (tab:study2-substitution) — receipt-derived columns across all 4 arms
    fac_slugs = {r["trial_slug"] for r in fac_rows}
    fac_json = [t for t in main_json + abl_json if t["trial_slug"] in fac_slugs]
    t10_rows = parse_latex_rows(
        parse_tex_block(sections_dir / "06_mechanics_economics.tex", r"\label{tab:study2-substitution}", r"\end{table}")
    )
    assert len(t10_rows) == 4
    t10_map = {r[0]: r for r in t10_rows}
    for arm in arms:
        rs = [t for t in fac_json if t["ablation_arm"] == arm]
        row = t10_map[arm]
        assert row[1] == f"{sum(t['discovery'].get('ran_skill_read') is not None for t in rs)}/25"
        assert row[2] == f"{sum(t['discovery'].get('ran_doc') is not None for t in rs)}/25"
        exp_n = 0 if arm == "diagnostics-only" else sum(t["discovery"].get("ran_explain") is not None for t in rs)
        assert row[3].rstrip("*") == f"{exp_n}/25"
        assert row[4] == f"{sum(t['discovery'].get('ran_corpus') is not None for t in rs)}/25"
        assert row[5] == f"{sum(subcmd_count(t, 'doctor') > 0 for t in rs)}/25"
        assert row[6] == f"{sum(subcmd_count(t, 'library') > 0 for t in rs)}/25"
        c_cnt = sum(subcmd_count(t, "corpus") for t in rs)
        e_cnt = 0 if arm == "diagnostics-only" else sum(subcmd_count(t, "explain") for t in rs)
        chk_cnt = sum(subcmd_count(t, "check") for t in rs)
        run_cnt = sum(subcmd_count(t, "run") for t in rs)
        expected_calls = f"{c_cnt} / {e_cnt}{'*' if arm == 'diagnostics-only' else ''} / {chk_cnt} / {run_cnt}"
        assert row[8] == expected_calls, f"Table 10 calls mismatch {arm}: got {row[8]!r}, expected {expected_calls!r}"
        if arm == "diagnostics-only":
            assert sum(t["discovery"].get("ran_explain") is not None for t in rs) == 20
            assert sum(subcmd_count(t, "explain") for t in rs) == 36

    # 10. Figure 4 (fig:pareto) — all 25 points + 3 exact 4-decimal frontier points + Pareto staircase
    fig4_blk = parse_tex_block(sections_dir / "06_mechanics_economics.tex", r"\label{sec:pareto}", r"\label{fig:pareto}")
    plotted = [(float(x), int(y)) for x, y in re.findall(r"\(([0-9.]+),\s*([0-9]+)\)\s*%", fig4_blk)]
    assert len(plotted) == 25, f"expected 25 model coordinates in Figure 4, got {len(plotted)}"
    expected_pts = sorted((round(sum(r["cost_usd"] for r in rs), 2), sum(r["passed"] for r in rs)) for rs in by_model.values())
    assert sorted((round(x, 2), y) for x, y in plotted) == expected_pts, "Figure 4 scatter coordinate drift"
    for mid in ("openai/gpt-6-luna", "anthropic/claude-haiku-5.5", "deepseek/deepseek-v4.1-flash"):
        c4 = f"{sum(r['cost_usd'] for r in by_model[mid]):.4f}"
        assert f"({c4},10)" in fig4_blk, f"Figure 4 missing exact 4-dec coordinate ({c4},10) for {mid}"
    mav_c4 = f"{sum(r['cost_usd'] for r in by_model['meta-llama/llama-4-maverick']):.4f}"
    luna_c4 = f"{sum(r['cost_usd'] for r in by_model['openai/gpt-6-luna']):.4f}"
    assert f"({mav_c4},0) ({luna_c4},0) ({luna_c4},10)" in fig4_blk, "Figure 4 Pareto envelope anchor drift"

    # 11. Reconcile published Abstract headline numbers directly against receipts
    abs_txt = strip_tex(parse_tex_block(paper_dir / "main.tex", r"\begin{abstract}", r"\end{abstract}"))
    total_spend = sum(r["cost_usd"] for r in all_unique)
    luna_cost = sum(r["cost_usd"] for r in by_model["openai/gpt-6-luna"])
    ds_cost = sum(r["cost_usd"] for r in by_model["deepseek/deepseek-v4.1-flash"])
    full_rs = list(by_arm["full"].values())
    diag_rs = list(by_arm["diagnostics-only"].values())
    for expected_frag in (
        f"${total_spend:.2f} spend",
        f"{sum(r['passed'] for r in main_rows)}/250 ({100*sum(r['passed'] for r in main_rows)/250:.1f}%)",
        f"{sum(r['passed'] for r in main_rows if r['task_split'] == 'calibration')}/100 calibration",
        f"{sum(r['passed'] for r in main_rows if r['task_split'] == 'held-out')}/150 held-out",
        f"gpt-6-luna ${luna_cost:.2f}",
        f"deepseek-v4.1-flash ${ds_cost:.2f}",
        f"{sum(r['passed'] for r in main_rows)}/{sum(r['passed'] for r in main_rows)} passing trials",
        f"{sum(r['passed'] for r in writers)}/226 vs.\\ 0/2 code-writers; {len(non_writers)} wrote no files",
        f"full ({sum(r['passed'] for r in full_rs)}/25, {statistics.median(r['turns_total'] for r in full_rs):.1f} turns, {int(round(statistics.median(r['wall_s'] for r in full_rs)))} s, {sum(r['faber_failed_cmds'] for r in full_rs)/25:.1f} failed cmds, ${sum(r['cost_usd'] for r in full_rs):.2f})",
        f"diagnostics-only ({sum(r['passed'] for r in diag_rs)}/25, {statistics.median(r['turns_total'] for r in diag_rs):.1f} turns, {int(round(statistics.median(r['wall_s'] for r in diag_rs)))} s, {sum(r['faber_failed_cmds'] for r in diag_rs)/25:.1f} failed cmds, ${sum(r['cost_usd'] for r in diag_rs):.2f}",
        f"McNemar p = {mcnemar_exact_two_sided(5, 0):.4f}",
    ):
        assert expected_frag in abs_txt, f"Abstract headline mismatch: missing {expected_frag!r} in:\n{abs_txt}"

    print(
        f"[build] Verified {checked} SHA-256 digests, 325/325 isolation proofs, 324/325 api_latency<=wall, "
        f"abstract headlines, exact-precision paired tests, and row-and-column LaTeX reconciliation for Tables 4-11 & Figures 2-4."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
