#!/usr/bin/env python3
"""Render a benchmark timing report + delta table for `proof:bench` tracking issues.

Reads a `faber perf bench --json` receipt, compares against the newest earlier receipt
in `--results-dir` (when available), writes markdown to `--out-md`, and writes a compact
JSON summary (`passed`, `failed`, `slower`, `faster`, `stopped_passing`, `has_regression`)
to `--out-meta` so the workflow knows whether to file a regression issue.

Stdlib-only Python 3.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

FLOOR_PCT = 5.0
_WORK_PREFIX_RE = re.compile(r"/[^\s]*/proof/")


def _sanitize_reason(text: str) -> str:
    s = str(text or "").replace("\n", " ").replace("|", "\\|")
    s = _WORK_PREFIX_RE.sub("", s)
    return s[:140]


def load_rows(path: Path) -> dict[str, dict] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    out: dict[str, dict] = {}
    for case, by_target in (data.get("results") or {}).items():
        if not isinstance(by_target, dict):
            continue
        for target, row in by_target.items():
            if isinstance(row, dict):
                out[f"{case} {target}"] = row
    return out


def spread_pct(samples: list, med: float | None) -> float:
    if not samples or not med:
        return 0.0
    return (max(samples) - min(samples)) / med * 100.0


_UNGROUPED_RECEIPT_RE = re.compile(r"^perf-[0-9a-f]{7,40}-[0-9TZ]+\.json$")


def find_previous_receipt(
    results_dir: Path,
    current_path: Path,
    *,
    group: str = "",
    match_keys: set[str] | None = None,
) -> tuple[Path, dict[str, dict]] | None:
    cur_name = current_path.name
    cur_stamp = cur_name.rsplit("-", 1)[-1]
    grp = group.strip()
    if grp:
        pattern = str(results_dir / f"perf-{grp}-*.json")
        candidates = [Path(p) for p in glob.glob(pattern)]
    else:
        candidates = [
            Path(p) for p in glob.glob(str(results_dir / "perf-*.json"))
            if _UNGROUPED_RECEIPT_RE.match(Path(p).name)
        ]
    files = sorted(candidates, key=lambda p: p.name.rsplit("-", 1)[-1])
    want_targets = {k.rsplit(" ", 1)[-1] for k in (match_keys or ()) if " " in k}
    earlier = [p for p in files if p.name != cur_name and p.name.rsplit("-", 1)[-1] < cur_stamp]
    for p in reversed(earlier):
        rows = load_rows(p)
        if not rows:
            continue
        if match_keys:
            row_targets = {k.rsplit(" ", 1)[-1] for k in rows if " " in k}
            if not (want_targets <= row_targets and (match_keys & set(rows))):
                continue
        return p, rows
    return None


def find_passing_timing_fallback(
    results_dir: Path,
    current_path: Path,
    baseline_path: Path,
    *,
    group: str = "",
    keys: set[str] | None = None,
) -> dict[str, dict]:
    """Find the newest passing timing for keys the selected baseline cannot compare.

    A newer receipt with a failed row can still be the baseline for other targets.
    When that receipt has no usable timing for a key, an older passing row supplies
    the comparison so a slowdown on recovery is not silently reported as PASS.
    Status changes still come from the selected baseline, not from this fallback.
    """
    cur_name = current_path.name
    base_stamp = baseline_path.name.rsplit("-", 1)[-1]
    grp = group.strip()
    if grp:
        candidates = [Path(p) for p in glob.glob(str(results_dir / f"perf-{grp}-*.json"))]
    else:
        candidates = [
            Path(p) for p in glob.glob(str(results_dir / "perf-*.json"))
            if _UNGROUPED_RECEIPT_RE.match(Path(p).name)
        ]
    files = sorted(candidates, key=lambda p: p.name.rsplit("-", 1)[-1])
    missing = set(keys or ())
    found: dict[str, dict] = {}
    for p in reversed(files):
        if p.name == cur_name or p.name.rsplit("-", 1)[-1] >= base_stamp:
            continue
        rows = load_rows(p)
        if not rows:
            continue
        for k in tuple(missing):
            row = rows.get(k)
            if row and row.get("status") == "pass" and isinstance(row.get("median_ms"), (int, float)):
                found[k] = row
                missing.discard(k)
        if not missing:
            break
    return found


def _is_load_busy(stderr_text: str) -> bool:
    low = stderr_text.lower()
    return ("max-load" in low or "load" in low) and ("exceed" in low or "refus" in low or "too high" in low or "busy" in low)


def build_report(
    receipt_path: Path,
    results_dir: Path,
    *,
    radix_sha: str,
    proof_sha: str,
    faber_version: str,
    wall_s: int,
    run_url: str,
    cmd_rc: int,
    stderr_file: Path | None = None,
    group: str = "",
    timeout_min: int = 14,
) -> tuple[str, dict]:
    stderr_text = ""
    if stderr_file and stderr_file.is_file():
        stderr_text = stderr_file.read_text(encoding="utf-8", errors="replace").strip()

    loaded = load_rows(receipt_path) if receipt_path.is_file() and receipt_path.stat().st_size > 0 else None
    if not loaded and receipt_path.is_file():
        # Remove empty/truncated receipt so it never poisons subsequent baselines.
        try:
            receipt_path.unlink()
        except OSError:
            pass
    current = loaded or {}
    grp = group.strip()
    prev_found = find_previous_receipt(results_dir, receipt_path, group=grp, match_keys=set(current)) if current else None
    prev_path, previous = prev_found if prev_found else (None, {})
    fallback = (
        find_passing_timing_fallback(results_dir, receipt_path, prev_path, group=grp, keys=set(current))
        if prev_path else {}
    )

    passed = sum(1 for r in current.values() if r.get("status") == "pass")
    failed_rows = [(k, r) for k, r in sorted(current.items()) if r.get("status") != "pass"]

    slower: list[str] = []
    faster: list[str] = []
    stopped: list[str] = []
    all_rows_md: list[str] = []

    for k in sorted(current):
        rc = current[k]
        rb = previous.get(k)
        status = str(rc.get("status") or "unknown")
        mc = rc.get("median_ms")
        sc = spread_pct(rc.get("samples_ms") or [], mc)
        mb = rb.get("median_ms") if rb else None
        sb = spread_pct(rb.get("samples_ms") or [], mb) if rb else 0.0
        cmp_med = mb if rb and rb.get("status") == "pass" else None
        cmp_spread = sb if cmp_med is not None else 0.0
        if cmp_med is None and k in fallback:
            fb = fallback[k]
            cmp_med = fb.get("median_ms")
            cmp_spread = spread_pct(fb.get("samples_ms") or [], cmp_med)

        delta_s = "—"
        flag = ""
        if rb and rb.get("status") == "pass" and status != "pass":
            stopped.append(f"| `{k}` | pass | **{status}** |")
            flag = " [BROKEN]"
        elif cmp_med and mc and status == "pass":
            pct = (mc - cmp_med) / cmp_med * 100.0
            noise = max(sc, cmp_spread)
            delta_s = f"{pct:+.1f}%"
            row_cmp = f"| `{k}` | {cmp_med:.2f} | {mc:.2f} | {pct:+.1f}% | {noise:.1f}% |"
            if pct >= FLOOR_PCT and pct > noise:
                slower.append(row_cmp)
                flag = " [SLOWER]"
            elif -pct >= FLOOR_PCT and -pct > noise:
                faster.append(row_cmp)
                flag = " [FASTER]"

        mc_s = f"{mc:.2f}" if isinstance(mc, (int, float)) else "—"
        mb_s = f"{mb:.2f}" if isinstance(mb, (int, float)) else "—"
        sc_s = f"{sc:.1f}%" if isinstance(mc, (int, float)) else "—"
        all_rows_md.append(f"| `{k}` | **{status}**{flag} | {mc_s} | {mb_s} | {delta_s} | {sc_s} |")

    host_busy = (not current) and (cmd_rc != 0) and _is_load_busy(stderr_text)
    timed_out = cmd_rc == 124
    if host_busy:
        verdict = "HOST BUSY (SKIPPED)"
    elif timed_out:
        verdict = f"TIMEOUT (>{timeout_min}m)"
    elif cmd_rc == 0 and not failed_rows and not stopped and not slower and current:
        verdict = "PASS"
    else:
        verdict = "REGRESSION / FAIL"
    base_note = f"`{prev_path.name}`" if prev_path else "*(first receipt — no baseline)*"
    heading = (
        f"### Proof Benchmark Report: `{grp}` — **{verdict}**"
        if grp
        else f"### Proof Benchmark Report — **{verdict}**"
    )

    lines = [
        f"<!-- proof-bench-report sha:{radix_sha[:10]} proof:{proof_sha[:10]} -->",
        heading,
        "",
        f"- **Faber:** `{faber_version}` (`radix@{radix_sha[:10]}`)",
        f"- **Proof:** `proof@{proof_sha[:10]}`",
        f"- **Results:** `{passed}/{len(current)}` passed, `{len(failed_rows)}` failed, `{len(slower)}` slower, `{len(faster)}` faster, `{len(stopped)}` stopped passing",
        f"- **Baseline:** {base_note} · **Wall time:** `{wall_s}s` · **Exit code:** `{cmd_rc}`",
        f"- **Receipt:** `{receipt_path.name}`" + (f" · [Workflow run]({run_url})" if run_url else ""),
        "",
    ]

    if host_busy:
        lines.append("> **Host busy:** `faber perf bench --max-load 4` skipped due to host load; not filing a regression issue.")
        lines.append("")
        if stderr_text:
            lines.extend(["```", stderr_text[-1200:], "```", ""])
    elif timed_out:
        lines.append(f"> **Timeout:** `faber perf bench` exceeded the {timeout_min}m cap and was terminated.")
        lines.append("")
        if stderr_text:
            lines.extend(["```", stderr_text[-1200:], "```", ""])
    elif not current:
        lines.append("> **Error:** No benchmark rows were emitted into the JSON receipt (check workflow logs).")
        lines.append("")
        if stderr_text:
            lines.extend(["```", stderr_text[-1200:], "```", ""])

    if stopped:
        lines.extend([
            "#### Stopped passing",
            "",
            "| Benchmark | Before | Now |",
            "|---|---|---|",
            *stopped,
            "",
        ])

    if slower:
        lines.extend([
            f"#### Slower (>= {FLOOR_PCT:.0f}% beyond spread)",
            "",
            "| Benchmark | Prev ms | Now ms | Delta | Spread |",
            "|---|---:|---:|---:|---:|",
            *slower,
            "",
        ])

    if faster:
        lines.extend([
            f"#### Faster (>= {FLOOR_PCT:.0f}% beyond spread)",
            "",
            "| Benchmark | Prev ms | Now ms | Delta | Spread |",
            "|---|---:|---:|---:|---:|",
            *faster,
            "",
        ])

    if failed_rows:
        lines.extend([
            "#### Failed benchmarks",
            "",
            "| Benchmark | Status | Reason |",
            "|---|---|---|",
        ])
        for k, r in failed_rows[:40]:
            reason = _sanitize_reason(r.get("reason") or r.get("error") or "")
            lines.append(f"| `{k}` | **{r.get('status')}** | {reason} |")
        if len(failed_rows) > 40:
            lines.append(f"| *(+{len(failed_rows) - 40} more)* | | |")
        lines.append("")

    if all_rows_md:
        lines.extend([
            "<details>",
            f"<summary>Full benchmark timing table ({len(all_rows_md)} rows)</summary>",
            "",
            "| Benchmark | Status | Median ms | Prev ms | Delta | Spread |",
            "|---|---|---:|---:|---:|---:|",
            *all_rows_md,
            "",
            "</details>",
            "",
        ])

    meta = {
        "total": len(current),
        "passed": passed,
        "failed": len(failed_rows),
        "slower": len(slower),
        "faster": len(faster),
        "stopped_passing": len(stopped),
        "cmd_rc": cmd_rc,
        "host_busy": host_busy,
        "timed_out": timed_out,
        "has_regression": bool(not host_busy and (cmd_rc != 0 or not current or failed_rows or stopped or slower)),
        "verdict": verdict,
    }
    return "\n".join(lines).strip() + "\n", meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--receipt", required=True)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--stderr-file", default="")
    ap.add_argument("--radix-sha", required=True)
    ap.add_argument("--proof-sha", required=True)
    ap.add_argument("--faber-version", default="unknown")
    ap.add_argument("--wall-s", type=int, default=0)
    ap.add_argument("--run-url", default="")
    ap.add_argument("--cmd-rc", type=int, default=0)
    ap.add_argument("--group", default="")
    ap.add_argument("--timeout-min", type=int, default=14)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--out-meta", required=True)
    args = ap.parse_args()

    md, meta = build_report(
        Path(args.receipt),
        Path(args.results_dir),
        radix_sha=args.radix_sha,
        proof_sha=args.proof_sha,
        faber_version=args.faber_version,
        wall_s=args.wall_s,
        run_url=args.run_url,
        cmd_rc=args.cmd_rc,
        stderr_file=Path(args.stderr_file) if args.stderr_file else None,
        group=args.group,
        timeout_min=args.timeout_min,
    )
    Path(args.out_md).write_text(md, encoding="utf-8")
    Path(args.out_meta).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
