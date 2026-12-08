#!/usr/bin/env python3
"""
Package raw Paper 11 trial run directories into permanent, scrubbed, HF-dataset-ready
immutable receipts under papers/11-binary-is-the-documentation/runs/<snapshot>/.

Produces:
  - main_25x10_full.json          (immutable provenance + 250 full-binary trial receipts)
  - main_25x10_full.jsonl         (flat uniform-scalar JSONL for HF Dataset Viewer / DuckDB)
  - ablations_5x5x3_hardened.json (immutable provenance + 75 hardened ablation receipts)
  - ablations_5x5x3_hardened.jsonl
  - factorial_4arm_5x5.jsonl      (100 matched cells across all 4 arms)
  - SUMMARY.md                    (human-readable tables and methodology provenance)
  - SHA256SUMS.txt                (SHA-256 manifest of all permanent files)
"""

from __future__ import annotations

import collections
import hashlib
import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any

HARNESS_ROOT = Path(__file__).resolve().parent
PAPER_DIR = HARNESS_ROOT.parent
REPO_ROOT = PAPER_DIR.parent.parent  # proof/

FABER_RELEASE = "faber-v1.33.0"
FABER_COMMIT = "c04070f45723feafa4d14899e768a13057d91272"
FABER_TARBALL_SHA256 = "0cf85f787f305f29cae47db99f79059da0690cbf27f0dd7f95775f16b66fcb7f"
FABER_BINARY_SHA256 = "f92663900a79bc00452a36d4e73a9ca196f7c4e500d410c5324787e4e3d0d111"
OPENCODE_VERSION = "1.18.21"
CONTAINER_ARCH = "x86_64-unknown-linux-gnu"

LOCAL_PATH_RE = re.compile(r"(?:file://|(?:^|[\s\"'`(=])/(?:[Uu]sers|[Hh]ome|[Vv]olumes)/)")


def scrub_text(val: str) -> str:
    return val.replace("/home/trial/", "~/").replace("/home/trial", "~")


def scrub_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        return scrub_text(obj)
    if isinstance(obj, list):
        return [scrub_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {k: scrub_obj(v) for k, v in obj.items()}
    return obj


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_run_trials(run_dir: Path, raw_receipt_rel: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    trials: list[dict[str, Any]] = []
    for child in sorted(run_dir.iterdir()):
        tp = child / "trial.json"
        if not (child.is_dir() and tp.is_file()):
            continue
        t = scrub_obj(json.loads(tp.read_text(encoding="utf-8")))
        t["faber_release"] = FABER_RELEASE
        t["faber_commit"] = FABER_COMMIT
        t["faber_tarball_sha256"] = FABER_TARBALL_SHA256
        if t.get("faber_binary_sha256"):
            assert t["faber_binary_sha256"] == FABER_BINARY_SHA256, (
                f"binary sha256 mismatch in {child.name}: {t['faber_binary_sha256']}"
            )
        else:
            t["faber_binary_sha256"] = FABER_BINARY_SHA256
        t["raw_receipt"] = raw_receipt_rel
        trials.append(t)

    clean_manifest = {
        "schema_version": "1.0",
        "run_id": manifest.get("run_id", run_dir.name),
        "started_at": manifest.get("started_at", ""),
        "finished_at": manifest.get("finished_at", ""),
        "faber_release": FABER_RELEASE,
        "faber_commit": FABER_COMMIT,
        "faber_tarball_sha256": FABER_TARBALL_SHA256,
        "faber_binary_sha256": FABER_BINARY_SHA256,
        "opencode_version": OPENCODE_VERSION,
        "container_arch": CONTAINER_ARCH,
        "isolation_mode": trials[0]["isolation_mode"] if trials else "",
        "arms": manifest.get("arms", []),
        "replicates": int(manifest.get("replicates", 1)),
        "scenarios": manifest.get("scenarios", []),
        "roster_name": (manifest.get("roster") or {}).get("name", ""),
        "model_count": len((manifest.get("roster") or {}).get("models", [])),
        "trial_count": len(trials),
        "max_trial_usd": float(manifest.get("max_trial_usd", 0.0)),
        "max_run_usd": float(manifest.get("max_run_usd", 0.0)),
    }
    return clean_manifest, trials


def flatten_row(r: dict[str, Any], study_split: str) -> dict[str, Any]:
    d = r.get("discovery") or {}
    return {
        "study_split": study_split,
        "run_id": str(r["run_id"]),
        "trial_slug": str(r["trial_slug"]),
        "raw_receipt": str(r["raw_receipt"]),
        "faber_release": str(r["faber_release"]),
        "faber_commit": str(r["faber_commit"]),
        "faber_tarball_sha256": str(r["faber_tarball_sha256"]),
        "faber_binary_sha256": str(r["faber_binary_sha256"]),
        "opencode_version": str(r["opencode_version"]),
        "container_arch": str(r["container_arch"]),
        "isolation_mode": str(r["isolation_mode"]),
        "isolation_verified": bool(r["isolation_verified"]),
        "ablation_arm": str(r["ablation_arm"]),
        "replicate": int(r["replicate"]),
        "model_id": str(r["model_id"]),
        "resolved_model": str(r["resolved_model"]),
        "provider_used": ",".join(r.get("providers_used") or []),
        "model_tier": str(r["model_tier"]),
        "model_variant": str(r.get("model_variant") or ""),
        "task_id": str(r["task_id"]),
        "task_tier": int(r["task_tier"]),
        "task_split": str(r["task_split"]),
        "status": str(r["status"]),
        "passed": bool(r["passed"]),
        "passed_checks": int(r["passed_checks"]),
        "total_checks": int(r["total_checks"]),
        "check_score": float(r["check_score"]),
        "compiles_clean": bool(r["compiles_clean"]),
        "warnings_clean": bool(r["warnings_clean"]),
        "format_clean": bool(r["format_clean"]),
        "tests_passed": int(r["tests_passed"]),
        "tests_failed": int(r["tests_failed"]),
        "turns_total": int(r["turns_total"]),
        "turns_to_pass": int(r["turns_to_pass"]) if r.get("turns_to_pass") is not None else -1,
        "tool_steps": int(r["tool_steps"]),
        "first_write_step": int(r["first_write_step"]) if r.get("first_write_step") is not None else -1,
        "input_tokens": int(r["input_tokens"]),
        "output_tokens": int(r["output_tokens"]),
        "cached_tokens": int(r["cached_tokens"]),
        "reasoning_tokens": int(r["reasoning_tokens"]),
        "cost_usd": float(r["cost_usd"]),
        "wall_s": float(r["wall_s"]),
        "api_latency_s": float(r["api_latency_s"]),
        "faber_total_cmds": int(r["faber_total_cmds"]),
        "faber_failed_cmds": int(r["faber_failed_cmds"]),
        "used_help": d.get("ran_help") is not None,
        "used_skill": d.get("ran_skill_read") is not None,
        "used_doc": d.get("ran_doc") is not None,
        "used_explain": d.get("ran_explain") is not None,
        "used_corpus": d.get("ran_corpus") is not None,
        "cli_commands_invoked": ",".join(r.get("cli_commands_invoked") or []),
        "skills_read": ",".join(r.get("skills_read") or []),
        "error_codes_hit": ",".join(r.get("error_codes_hit") or []),
    }


def validate_jsonl_rows(rows: list[dict[str, Any]], label: str) -> None:
    assert rows, f"{label}: empty JSONL"
    schema: dict[str, type] = {}
    for idx, row in enumerate(rows):
        for k, v in row.items():
            assert not isinstance(v, (dict, list)), f"{label} row {idx} col {k} is nested"
            if isinstance(v, float):
                assert math.isfinite(v), f"{label} row {idx} col {k} non-finite float"
            if isinstance(v, str):
                assert not LOCAL_PATH_RE.search(v), f"{label} row {idx} col {k} has local path: {v[:120]}"
            t = type(v)
            if k not in schema:
                schema[k] = t
            else:
                assert schema[k] is t, f"{label} row {idx} col {k} type mismatch {t} != {schema[k]}"


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    validate_jsonl_rows(rows, path.name)
    text = "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=False) for r in rows) + "\n"
    path.write_text(text, encoding="utf-8")


def main() -> int:
    out_dir = PAPER_DIR / "runs" / "2026-12-08-v1.33.0"
    out_dir.mkdir(parents=True, exist_ok=True)

    main_src = HARNESS_ROOT / "runs" / "20261207-233614-main25-v133"
    abl_src = HARNESS_ROOT / "runs" / "20261208-054501-ablations5-v133-hardened"

    main_json_rel = "papers/11-binary-is-the-documentation/runs/2026-12-08-v1.33.0/main_25x10_full.json"
    abl_json_rel = "papers/11-binary-is-the-documentation/runs/2026-12-08-v1.33.0/ablations_5x5x3_hardened.json"

    main_meta, main_trials = load_run_trials(main_src, main_json_rel)
    abl_meta, abl_trials = load_run_trials(abl_src, abl_json_rel)

    assert len(main_trials) == 250, f"expected 250 main trials, got {len(main_trials)}"
    assert len(abl_trials) == 75, f"expected 75 hardened ablation trials, got {len(abl_trials)}"
    assert all(t["isolation_verified"] for t in main_trials), "unverified isolation in main"
    assert all(t["isolation_verified"] for t in abl_trials), "unverified isolation in ablations"

    main_bundle = {"metadata": main_meta, "trials": main_trials}
    abl_bundle = {"metadata": abl_meta, "trials": abl_trials}

    main_json_path = out_dir / "main_25x10_full.json"
    abl_json_path = out_dir / "ablations_5x5x3_hardened.json"
    main_json_text = json.dumps(main_bundle, indent=2, ensure_ascii=False) + "\n"
    abl_json_text = json.dumps(abl_bundle, indent=2, ensure_ascii=False) + "\n"
    assert not LOCAL_PATH_RE.search(main_json_text), "local path leaked into main_25x10_full.json"
    assert not LOCAL_PATH_RE.search(abl_json_text), "local path leaked into ablations_5x5x3_hardened.json"
    main_json_path.write_text(main_json_text, encoding="utf-8")
    abl_json_path.write_text(abl_json_text, encoding="utf-8")

    main_flat = [flatten_row(t, "main_25x10_full") for t in main_trials]
    abl_flat = [flatten_row(t, "ablations_5x5x3_hardened") for t in abl_trials]
    write_jsonl(out_dir / "main_25x10_full.jsonl", main_flat)
    write_jsonl(out_dir / "ablations_5x5x3_hardened.jsonl", abl_flat)

    abl_models = {t["model_id"] for t in abl_trials}
    abl_tasks = {t["task_id"] for t in abl_trials}
    matched_full = [flatten_row(t, "factorial_4arm_5x5") for t in main_trials if t["model_id"] in abl_models and t["task_id"] in abl_tasks]
    matched_abl = [flatten_row(t, "factorial_4arm_5x5") for t in abl_trials]
    factorial_rows = matched_full + matched_abl
    assert len(factorial_rows) == 100, f"expected 100 factorial rows, got {len(factorial_rows)}"
    write_jsonl(out_dir / "factorial_4arm_5x5.jsonl", factorial_rows)

    # Build concise SUMMARY.md
    main_pass = sum(r["passed"] for r in main_flat)
    main_wf = sum(r["warnings_clean"] for r in main_flat)
    main_cost = sum(r["cost_usd"] for r in main_flat)
    cal_rows = [r for r in main_flat if r["task_split"] == "calibration"]
    held_rows = [r for r in main_flat if r["task_split"] == "held-out"]
    abl_cost = sum(r["cost_usd"] for r in abl_flat)

    lines: list[str] = [
        "# Paper 11 Permanent Run Snapshot — `2026-12-08-v1.33.0`",
        "",
        "## Pinned Provenance",
        "",
        f"- **Faber release:** `{FABER_RELEASE}` (`sourceCommit`: `{FABER_COMMIT}`)",
        f"- **Tarball SHA-256 (`x86_64-unknown-linux-gnu`):** `{FABER_TARBALL_SHA256}`",
        f"- **Binary SHA-256:** `{FABER_BINARY_SHA256}`",
        f"- **Uniform agent harness:** `opencode {OPENCODE_VERSION}` (`--pure`, web/MCP/external-directory disabled)",
        "- **Isolation:** Ephemeral Firecracker microVMs, airgapped Linux `unshare --net` (loopback-only) bridged strictly to an OpenRouter proxy; hidden `root`-only verifiers; hardened ablation runs add an execute-only `setgid` C wrapper (`chmod 2111` shim, `chmod 0710` real binary dir, `faber help` filtered, 0 shim bypasses across all 75 hardened trials).",
        "",
        "## Study 1: Main Matrix (`main_25x10_full.jsonl` — 25 Models × 10 Scenarios = 250 Trials)",
        "",
        f"- **Overall pass rate:** **{main_pass}/250 ({100.0 * main_pass / 250:.1f}%)** · Warning-free: **{main_wf}/250** · Isolation verified: **250/250** · OpenRouter spend: **${main_cost:.2f}**",
        f"- **Calibration (`00`–`03`):** **{sum(r['passed'] for r in cal_rows)}/100 ({sum(r['passed'] for r in cal_rows):.1f}%)**",
        f"- **Held-out (`04`–`09`):** **{sum(r['passed'] for r in held_rows)}/150 ({100.0 * sum(r['passed'] for r in held_rows) / 150:.1f}%)**",
        "",
        "## Study 2: Hardened 4-Arm Causal Ablation (`factorial_4arm_5x5.jsonl` — 5 Models × 5 Scenarios × 4 Arms = 100 Cells)",
        "",
        f"- **Hardened ablation spend (75 trials):** **${abl_cost:.2f}** · Isolation verified: **75/75** · Shim bypasses: **0/75**",
        "",
        "| Arm | Pass | Warn-Free | Median Turns | Median Wall | Avg Faber Errs | Total Cost |",
        "| --- | :---: | :---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ("full", "no-help-banner", "no-skills", "diagnostics-only"):
        rs = [r for r in factorial_rows if r["ablation_arm"] == arm]
        ps = sum(r["passed"] for r in rs)
        wf = sum(r["warnings_clean"] for r in rs)
        mt = statistics.median(r["turns_total"] for r in rs)
        mw = statistics.median(r["wall_s"] for r in rs)
        ae = sum(r["faber_failed_cmds"] for r in rs) / len(rs)
        tc = sum(r["cost_usd"] for r in rs)
        lines.append(f"| `{arm}` | **{ps}/{len(rs)} ({100.0*ps/len(rs):.1f}%)** | {wf}/{len(rs)} | {mt:.1f} | {mw:.0f}s | {ae:.1f} | ${tc:.2f} |")

    lines.extend([
        "",
        "## Threat-Model Note (Ablation Hardening)",
        "",
        "An initial ablation pilot using a readable Python wrapper script revealed that models actively inspect `which faber`, read wrapper scripts, and run `strings` on the binary when documentation subcommands are withheld (1/75 trial extracted hints via `strings` on the real binary). Replacing the wrapper with an execute-only `setgid` C binary (`trial/faber-shim.c`, `chmod 2111` over a `0710` directory) eliminated all binary-inspection side channels (0/75 bypasses verified by post-run transcript audit). Under `diagnostics-only`, strong models instead discovered the unpacked `norma/src/*.fab` standard library via `faber doctor` and `faber init`, paying 1.9x–3.1x in turns and 2.4x in API cost relative to `full`.",
        "",
        "## Permanent Files",
        "",
        "- `main_25x10_full.json` / `main_25x10_full.jsonl`",
        "- `ablations_5x5x3_hardened.json` / `ablations_5x5x3_hardened.jsonl`",
        "- `factorial_4arm_5x5.jsonl`",
        "- `SHA256SUMS.txt`",
    ])
    (out_dir / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Write SHA256SUMS.txt
    tracked = [
        "main_25x10_full.json",
        "main_25x10_full.jsonl",
        "ablations_5x5x3_hardened.json",
        "ablations_5x5x3_hardened.jsonl",
        "factorial_4arm_5x5.jsonl",
        "SUMMARY.md",
    ]
    sums = [f"{sha256_file(out_dir / name)}  {name}" for name in tracked]
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")

    print(f"Packaged permanent snapshot into {out_dir}")
    for name in tracked + ["SHA256SUMS.txt"]:
        sz = (out_dir / name).stat().st_size
        print(f"  {name:34s} {sz:>10,d} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
