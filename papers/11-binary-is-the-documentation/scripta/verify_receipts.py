#!/usr/bin/env python3
"""Verify the pinned trial receipts and generate their LaTeX summary."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
# Reuse the archive's own JSON-to-JSONL projection when checking the mirrors.
sys.path.insert(0, str(PAPER))
from harness.package_permanent_run import flatten_row

RUN = PAPER / "runs/2026-12-08-v1.33.0"
MANIFEST_SHA = "4b10a0129a0ba0468cab1a0511217128e38e339be792bbc7e4eb54d694e438c2"
MAIN = "main_25x10_full"
ABLATION = "ablations_5x5x3_hardened"
MATCHED = "factorial_4arm_5x5"
ARMS = ("full", "no-help-banner", "no-skills", "diagnostics-only")
TIERS = ("flagship-frontier", "mid-frontier", "fast-frontier", "heavy-open", "large-open", "small-open")
PROVENANCE = {
    "faber_release": "faber-v1.33.0",
    "faber_commit": "c04070f45723feafa4d14899e768a13057d91272",
    "faber_tarball_sha256": "0cf85f787f305f29cae47db99f79059da0690cbf27f0dd7f95775f16b66fcb7f",
    "faber_binary_sha256": "f92663900a79bc00452a36d4e73a9ca196f7c4e500d410c5324787e4e3d0d111",
    "opencode_version": "1.18.21",
    "container_arch": "x86_64-unknown-linux-gnu",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_hashes(run):
    manifest = (run / "SHA256SUMS.txt").read_bytes()
    require(hashlib.sha256(manifest).hexdigest() == MANIFEST_SHA, "snapshot manifest digest mismatch")
    for line in manifest.decode("ascii").splitlines():
        expected, name = line.split("  ")
        require(hashlib.sha256((run / name).read_bytes()).hexdigest() == expected,
                f"snapshot digest mismatch: {name}")


def read_jsonl(run, name):
    return [json.loads(line) for line in (run / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]


def verify_bundle(run, name):
    bundle = json.loads((run / f"{name}.json").read_text(encoding="utf-8"))
    meta, trials = bundle["metadata"], bundle["trials"]
    require(meta["replicates"] == 1 and meta["trial_count"] == len(trials), f"{name}: trial metadata")
    require(meta["model_count"] == len({t["model_id"] for t in trials}), f"{name}: model metadata")
    scenarios = {t["task_id"] for t in trials}
    require(set(meta["scenarios"]) == scenarios, f"{name}: scenario metadata")
    require(set(meta["arms"]) == {t["ablation_arm"] for t in trials}, f"{name}: arm metadata")
    for doc in [meta, *trials]:
        require(all(doc[key] == value for key, value in PROVENANCE.items()), f"{name}: provenance mismatch")
    for t in trials:
        label = t["trial_slug"]
        require(t["replicate"] == 1 and t["run_id"] == meta["run_id"], f"{label}: run metadata mismatch")
        require(t["isolation_verified"] is True and t["isolation_mode"] == meta["isolation_mode"],
                f"{label}: isolation metadata mismatch")
        checks = t["checks"]
        n_passed = sum(c["passed"] for c in checks)
        require(t["total_checks"] == len(checks) and t["passed_checks"] == n_passed,
                f"{label}: inconsistent verifier counts")
        require(t["passed"] == (len(checks) > 0 and n_passed == len(checks)),
                f"{label}: inconsistent verifier outcome")
    flat = read_jsonl(run, name)
    require([flatten_row(t, name) for t in trials] == flat, f"{name}: JSONL projection mismatch")
    return flat


def verify_grid(rows, arms, models, tasks):
    cells = {(r["ablation_arm"], r["model_id"], r["task_id"]) for r in rows}
    require(len(cells) == len(rows), "duplicate arm/model/task cell")
    require(cells == set(itertools.product(arms, models, tasks)), "incomplete or unexpected trial grid")


def verify_study(run):
    verify_hashes(run)
    main = verify_bundle(run, MAIN)
    ablation = verify_bundle(run, ABLATION)
    models = {r["model_id"] for r in main}
    tasks = {r["task_id"] for r in main}
    require(len(models) == 25 and len(tasks) == 10, "expected 25 main models and 10 scenarios")
    require({r["model_tier"] for r in main} == set(TIERS), "unexpected roster tier")
    require({r["task_id"][:2] for r in main} == {f"{i:02d}" for i in range(10)}, "unexpected scenario IDs")
    for r in main:
        split = "calibration" if r["task_id"][:2] in ("00", "01", "02", "03") else "held-out"
        require(r["task_split"] == split, f"{r['task_id']}: unexpected split")
    verify_grid(main, ARMS[:1], models, tasks)

    amodels = {r["model_id"] for r in ablation}
    atasks = {r["task_id"] for r in ablation}
    require(len(amodels) == len(atasks) == 5 and amodels <= models and atasks <= tasks,
            "ablation must cover five models and five scenarios from the main grid")
    verify_grid(ablation, ARMS[1:], amodels, atasks)
    full = [r for r in main if r["model_id"] in amodels and r["task_id"] in atasks]
    matched = read_jsonl(run, MATCHED)
    require(matched == [dict(r, study_split=MATCHED) for r in full + ablation],
            "matched grid is not the original full-arm subset plus the hardened runs")
    verify_grid(matched, ARMS, amodels, atasks)
    return main, matched


def by(rows, field):
    groups = defaultdict(list)
    for row in rows:
        groups[row[field]].append(row)
    return groups


def passes(rows):
    return sum(r["passed"] for r in rows)


def cost(rows):
    return math.fsum(r["cost_usd"] for r in rows)


def nondominated(points):
    """Return the points not beaten in cost and pass count, treating ties equally."""
    return [p for p in points if not any(
        q[0] <= p[0] and q[1] >= p[1] and (q[0], q[1]) != (p[0], p[1]) for q in points
    )]


def render(main, matched):
    """Derive prose macros, table rows, and plot coordinates from the same rows."""
    lines = ["% Generated by scripta/verify_receipts.py; do not edit."]

    def macro(name, value):
        lines.append(r"\newcommand{\%s}{%s}" % (name, value))

    def coordinates(name, points):
        macro(name, " ".join(f"({x},{y})" for x, y in points))

    def ratio(rows):
        return f"{passes(rows)}/{len(rows)}"

    macro("MainTotal", len(main))
    macro("MainPass", ratio(main))
    macro("MainRate", f"{100 * passes(main) / len(main):.1f}\\%")
    macro("MainWarn", sum(r["warnings_clean"] for r in main))
    macro("MainCost", f"{cost(main):.2f}")
    macro("MainTimeouts", sum(r["status"] == "timeout" for r in main))
    macro("MainTimeoutPass", passes([r for r in main if r["status"] == "timeout"]))
    macro("MainErrors", sum(r["status"] == "error" for r in main))
    splits = by(main, "task_split")
    macro("Calibration", ratio(splits["calibration"]))
    macro("HeldOut", ratio(splits["held-out"]))
    macro("ColdStart", ratio([r for r in main if r["task_id"].startswith("00-")]))
    macro("Bytecode", ratio([r for r in main if r["task_id"].startswith("08-")]))
    macro("SealedLocale", ratio([r for r in main if r["task_id"].startswith("09-")]))
    tiers = by(main, "model_tier")
    for split, name in (("calibration", "CalBars"), ("held-out", "HeldBars")):
        tier_splits = [by(tiers[tier], "task_split")[split] for tier in TIERS]
        coordinates(name, [(f"{100 * passes(rs) / len(rs):.4f}", i) for i, rs in enumerate(tier_splits)])

    groups = by(matched, "ablation_arm")
    full = {(r["model_id"], r["task_id"]): r for r in groups["full"]}
    macro("MatchedFull", ratio(groups["full"]))
    macro("MatchedDiag", ratio(groups["diagnostics-only"]))
    macro("HardenedCost", f"{cost([r for r in matched if r['ablation_arm'] != 'full']):.2f}")
    macro("HardenedTotal", len(matched) - len(full))
    table = []
    flips = []
    ablation_metrics = {"ArmPassPlot": [], "ArmTurnPlot": [], "ArmWallPlot": [], "ArmFailPlot": []}
    for i, arm in enumerate(ARMS):
        rows = groups[arm]
        warn = sum(r["warnings_clean"] for r in rows)
        turns = statistics.median(r["turns_total"] for r in rows)
        wall = statistics.median(r["wall_s"] for r in rows)
        failures = statistics.mean(r["faber_failed_cmds"] for r in rows)
        table.append(rf"\texttt{{{arm}}} & {ratio(rows)} & {warn}/{len(rows)} & "
                     rf"{turns:g} & {wall:g} & {failures:.1f} & {cost(rows):.2f} \\")
        for name, value in zip(ablation_metrics, (100 * passes(rows) / len(rows), turns, wall, failures)):
            ablation_metrics[name].append((i, f"{value:g}"))
        if arm != "full":
            pairs = [(full[r["model_id"], r["task_id"]], r) for r in rows]
            losses = sum(a["passed"] and not b["passed"] for a, b in pairs)
            gains = sum(not a["passed"] and b["passed"] for a, b in pairs)
            changed_provider = sum(a["provider_used"] != b["provider_used"] for a, b in pairs)
            flips.append(rf"\texttt{{{arm}}} & {losses} & {gains} & {changed_provider} \\")
    macro("ArmTable", "\n".join(table))
    macro("FlipTable", "\n".join(flips))
    for name, points in ablation_metrics.items():
        coordinates(name, points)

    points = [(cost(rs) / len(rs), passes(rs), model) for model, rs in by(main, "model_id").items()]
    frontier = sorted(nondominated(points))
    coordinates("RosterCostPlot", [(f"{c:.8f}", p) for c, p, _ in sorted(points)])
    coordinates("FrontierCostPlot", [(f"{c:.8f}", p) for c, p, _ in frontier])

    fields = ("used_help", "used_skill", "used_doc", "passed")
    funnel = [sum(all(r[k] for k in fields[:i]) for r in main) for i in range(len(fields) + 1)]
    coordinates("DiscoveryPlot", list(zip(funnel, range(len(funnel)))))
    macro("DiscoveryAll", funnel[-2])
    macro("DiscoveryPass", funnel[-1])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tex-out", type=Path, help="write generated results data here")
    args = parser.parse_args()
    try:
        main_rows, matched = verify_study(RUN)
        tex = render(main_rows, matched)
        if args.tex_out:
            args.tex_out.write_text(tex, encoding="ascii")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"[receipts] Verified checksums, provenance, and grids ({len(main_rows)} main; "
          f"{len(matched)} matched, including 25 reused full-arm cells).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
