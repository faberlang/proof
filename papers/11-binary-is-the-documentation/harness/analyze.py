#!/usr/bin/env python3
"""
Analyzer and HF-ready receipt generator for Paper 11 containerized OpenCode trials.

Reads per-trial bundles containing:
  - opencode-events.jsonl (and optional opencode-export.json)
  - proxy_calls.jsonl (ground-truth OpenRouter tokens, cost, latency, provider)
  - egress-check.json (kernel netns & hidden-verifier isolation proof)
  - verify.json (hidden black-box acceptance checks & idiomaticity audits)
  - trial-meta.json (pinned provenance, timing, arm, model)

Writes:
  - <run_dir>/<trial_slug>/trial.json   (immutable per-trial receipt, repo-relative paths only)
  - <run_dir>/trials.jsonl              (flat scalar-typed JSONL ready for HF Dataset export)
  - <run_dir>/REPORT.md                 (human-readable scoreboard & diagnostic analysis)

Usage:
    python3 analyze.py runs/<run_id>
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import shlex
from pathlib import Path
from typing import Any

HARNESS_ROOT = Path(__file__).resolve().parent
REPO_ROOT = HARNESS_ROOT.parent.parent.parent  # proof/

DIAG_HEADER_RE = re.compile(r"(?:error|warning|info|note)\[(E\d{4}|W\d{4}|ENGINE\d{3}|E_[A-Z0-9_]+)\]")
DIAG_CODE_FALLBACK_RE = re.compile(r"\b(E\d{4}|W\d{4}|ENGINE\d{3}|E_[A-Z0-9_]+)\b")
FABER_CMD_RE = re.compile(r"(?:^|[;&|]\s*)(?:[^\s;|&]*/)?faber\b([^;&|\n]*)")
SHELL_WRITE_RE = re.compile(
    r"(?:cat\s*(?:<<|>{1,2})|>{1,2}\s*[^\s&|;]+\.(?:fab|toml|proba)|tee\s+(?:-a\s+)?[^\s&|;]+|"
    r"python3?\s+-c\s+.*open\(|printf\s+.*>\s*[^\s&|;]+)"
)


def repo_rel_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def extract_faber_invocations(shell_cmd: str) -> list[dict[str, Any]]:
    invocations: list[dict[str, Any]] = []
    for match in FABER_CMD_RE.finditer(shell_cmd):
        raw_tail = match.group(1).strip()
        try:
            tokens = shlex.split(raw_tail)
        except ValueError:
            tokens = raw_tail.split()
        if not tokens:
            subcmd = "<bare>"
        elif tokens[0] in ("-h", "--help"):
            subcmd = "--help"
        elif tokens[0] in ("-V", "--version"):
            subcmd = "--version"
        else:
            subcmd = tokens[0]
        invocations.append({"subcmd": subcmd, "args": tokens, "raw": f"faber {raw_tail}".strip()})
    return invocations


def extract_tool_uses_from_opencode(trial_dir: Path) -> list[dict[str, Any]]:
    """
    Extract normalized tool calls from opencode-export.json (preferred) or
    opencode-events.jsonl (fallback).
    """
    tool_uses: list[dict[str, Any]] = []
    export_path = trial_dir / "opencode-export.json"
    events_path = trial_dir / "opencode-events.jsonl"

    if export_path.is_file() and export_path.stat().st_size > 0:
        try:
            exp = json.loads(export_path.read_text(encoding="utf-8", errors="replace"))
            messages = exp.get("messages") or []
            step = 0
            assistant_turn = 0
            for msg in messages:
                role = (msg.get("info") or {}).get("role") or msg.get("role")
                if role == "assistant":
                    assistant_turn += 1
                for part in msg.get("parts") or []:
                    if not isinstance(part, dict):
                        continue
                    ptype = part.get("type")
                    if ptype == "tool" or "tool" in part:
                        step += 1
                        state = part.get("state") or {}
                        tname = str(part.get("tool") or part.get("name") or "")
                        inp = state.get("input") or part.get("input") or {}
                        out = state.get("output") or ""
                        err = state.get("error") or ""
                        meta = state.get("metadata") or {}
                        rc = meta.get("exit") if isinstance(meta, dict) else None
                        if rc is None and state.get("status") == "error":
                            rc = 1
                        tool_uses.append(
                            {
                                "step": step,
                                "turn": max(1, assistant_turn),
                                "tool": tname.lower(),
                                "input": inp if isinstance(inp, dict) else {},
                                "output": str(out),
                                "error": str(err),
                                "exit_code": rc,
                            }
                        )
            if tool_uses:
                return tool_uses
        except json.JSONDecodeError:
            pass

    if events_path.is_file():
        step = 0
        turn = 0
        for line in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(ev, dict):
                continue
            if ev.get("type") == "step_start":
                turn += 1
            part = ev.get("part") if isinstance(ev.get("part"), dict) else ev
            if ev.get("type") == "tool_use" or part.get("type") == "tool":
                state = part.get("state") or {}
                if state and state.get("status") not in ("completed", "error", None):
                    continue
                step += 1
                tname = str(part.get("tool") or part.get("name") or "")
                inp = state.get("input") or part.get("input") or {}
                out = state.get("output") or ""
                err = state.get("error") or ""
                meta = state.get("metadata") or {}
                rc = meta.get("exit") if isinstance(meta, dict) else None
                if rc is None and state.get("status") == "error":
                    rc = 1
                tool_uses.append(
                    {
                        "step": step,
                        "turn": max(1, turn),
                        "tool": tname.lower(),
                        "input": inp if isinstance(inp, dict) else {},
                        "output": str(out),
                        "error": str(err),
                        "exit_code": rc,
                    }
                )
    return tool_uses


def parse_proxy_calls(trial_dir: Path) -> dict[str, Any]:
    path = trial_dir / "proxy_calls.jsonl"
    out = {
        "requests": 0,
        "failed_requests": 0,
        "budget_cap_hit": False,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cached_tokens": 0,
        "reasoning_tokens": 0,
        "cost_usd": 0.0,
        "total_latency_ms": 0,
        "resolved_models": [],
        "providers_used": [],
    }
    if not path.is_file():
        return out
    models_seen: set[str] = set()
    providers_seen: set[str] = set()
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        out["requests"] += 1
        status = int(row.get("status") or 0)
        if status == 402:
            out["budget_cap_hit"] = True
        if status >= 400 or status == 0:
            out["failed_requests"] += 1
        out["total_latency_ms"] += int(row.get("latency_ms") or 0)
        if row.get("resolved_model"):
            models_seen.add(str(row["resolved_model"]))
        if row.get("provider_used"):
            providers_seen.add(str(row["provider_used"]))
        usage = row.get("usage") or {}
        out["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
        out["completion_tokens"] += int(usage.get("completion_tokens") or 0)
        pdet = usage.get("prompt_tokens_details") or {}
        cdet = usage.get("completion_tokens_details") or {}
        out["cached_tokens"] += int(pdet.get("cached_tokens") or 0)
        out["reasoning_tokens"] += int(cdet.get("reasoning_tokens") or 0)
        out["cost_usd"] = round(out["cost_usd"] + float(usage.get("cost") or 0.0), 8)
    out["resolved_models"] = sorted(models_seen)
    out["providers_used"] = sorted(providers_seen)
    return out


def analyze_trial_dir(trial_dir: Path) -> dict[str, Any]:
    meta_path = trial_dir / "trial-meta.json"
    verify_path = trial_dir / "verify.json"
    egress_path = trial_dir / "egress-check.json"

    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    verify = json.loads(verify_path.read_text(encoding="utf-8")) if verify_path.is_file() else {}
    egress = json.loads(egress_path.read_text(encoding="utf-8")) if egress_path.is_file() else {}
    proxy = parse_proxy_calls(trial_dir)
    tool_uses = extract_tool_uses_from_opencode(trial_dir)

    subcmd_total: collections.Counter[str] = collections.Counter()
    subcmd_failed: collections.Counter[str] = collections.Counter()
    diag_codes: collections.Counter[str] = collections.Counter()
    diag_samples: dict[str, list[str]] = collections.defaultdict(list)
    phase_counts: collections.Counter[str] = collections.Counter()
    skills_read: list[str] = []

    discovery: dict[str, Any] = {
        "ran_help": None,
        "ran_skill_read": None,
        "skills_read": skills_read,
        "ran_doc": None,
        "ran_explain": None,
        "ran_corpus": None,
        "ran_init": None,
    }
    first_write_step: int | None = None
    last_write_step: int | None = None
    last_write_turn: int | None = None
    prev_was_error = False
    error_recovery_attempts = 0
    error_recovery_next_clean = 0
    awaiting_recovery_check = False

    for tu in tool_uses:
        step = tu["step"]
        turn = tu["turn"]
        tname = tu["tool"]
        inp = tu["input"]
        out = tu["output"]
        err = tu["error"]
        rc = tu["exit_code"]
        combined = f"{out}\n{err}"

        if tname in ("write", "edit", "write_file", "edit_file", "patch", "apply_patch"):
            if first_write_step is None:
                first_write_step = step
            last_write_step = step
            last_write_turn = turn
            if prev_was_error:
                phase_counts["RECOVER"] += 1
                error_recovery_attempts += 1
                awaiting_recovery_check = True
            else:
                phase_counts["AUTHOR"] += 1
            prev_was_error = False
            continue

        if tname != "bash":
            phase_counts["INSPECT"] += 1
            continue

        cmd = str(inp.get("command") or "")
        invs = extract_faber_invocations(cmd)
        is_shell_write = bool(SHELL_WRITE_RE.search(cmd))
        failed = (rc is not None and rc != 0) or bool(DIAG_HEADER_RE.search(combined))

        if is_shell_write:
            if first_write_step is None:
                first_write_step = step
            last_write_step = step
            last_write_turn = turn
            if prev_was_error:
                phase_counts["RECOVER"] += 1
                error_recovery_attempts += 1
                awaiting_recovery_check = True
            else:
                phase_counts["AUTHOR"] += 1
            prev_was_error = False

        if invs:
            subs = [i["subcmd"] for i in invs]
            if not is_shell_write:
                if any(s in ("--help", "skill", "doc", "explain", "corpus", "targets") for s in subs):
                    phase_counts["DISCOVER"] += 1
                elif any(s == "init" for s in subs):
                    phase_counts["SCAFFOLD"] += 1
                elif any(s in ("check", "test", "run", "build", "format", "emit") for s in subs):
                    phase_counts["VERIFY"] += 1
                else:
                    phase_counts["OTHER_SHELL"] += 1

            for inv in invs:
                sub = inv["subcmd"]
                subcmd_total[sub] += 1
                if failed:
                    subcmd_failed[sub] += 1
                if sub == "--help" and discovery["ran_help"] is None:
                    discovery["ran_help"] = step
                elif sub == "skill" and "read" in inv["args"]:
                    if discovery["ran_skill_read"] is None:
                        discovery["ran_skill_read"] = step
                    idx = inv["args"].index("read")
                    if idx + 1 < len(inv["args"]):
                        sk = inv["args"][idx + 1]
                        if sk not in skills_read:
                            skills_read.append(sk)
                elif sub == "doc" and discovery["ran_doc"] is None:
                    discovery["ran_doc"] = step
                elif sub == "explain" and discovery["ran_explain"] is None:
                    discovery["ran_explain"] = step
                elif sub == "corpus" and discovery["ran_corpus"] is None:
                    discovery["ran_corpus"] = step
                elif sub == "init" and discovery["ran_init"] is None:
                    discovery["ran_init"] = step

            is_verify_cmd = any(s in ("check", "test", "run", "build") for s in subs)
            if is_verify_cmd and awaiting_recovery_check:
                if not failed:
                    error_recovery_next_clean += 1
                awaiting_recovery_check = False

            is_doc_cmd = all(s in ("--help", "skill", "doc", "explain", "corpus", "--version") for s in subs)
            if not is_doc_cmd or failed:
                found = sorted(set(DIAG_HEADER_RE.findall(combined)))
                if not found and failed:
                    found = sorted(set(DIAG_CODE_FALLBACK_RE.findall(combined)))
                for code in found:
                    diag_codes[code] += 1
                    if len(diag_samples[code]) < 2:
                        for ln in combined.splitlines():
                            if code in ln:
                                diag_samples[code].append(ln.strip()[:220])
                                break
            if is_verify_cmd:
                prev_was_error = failed
        elif not is_shell_write:
            phase_counts["OTHER_SHELL"] += 1

    egress_ok = bool(
        egress.get("ipv4_egress_blocked")
        and egress.get("dns_egress_blocked")
        and egress.get("proxy_reachable")
        and egress.get("hidden_verifier_blocked")
        and egress.get("shim_unreadable", True)
        and egress.get("real_dir_hidden", True)
        and egress.get("real_bin_unreadable", True)
        and egress.get("real_bin_unexec", True)
        and egress.get("arm_enforcement_ok", True)
    )

    passed = bool(verify.get("all_passed"))
    audits = verify.get("audits") or {}
    checks_list = verify.get("checks") or []
    compiles_clean = any(c.get("name") == "faber_check" and c.get("passed") for c in checks_list)

    if meta.get("timed_out"):
        status = "timeout"
    elif proxy.get("budget_cap_hit"):
        status = "budget_cap"
    elif meta.get("opencode_exit_code") not in (0, None):
        status = "error"
    else:
        status = "ok"

    turns_total = int(proxy.get("requests") or 0)
    turns_to_pass: int | None = None
    if passed:
        turns_to_pass = last_write_turn if last_write_turn is not None else turns_total

    first_edit_fix_rate: float | None = None
    if error_recovery_attempts > 0:
        first_edit_fix_rate = round(error_recovery_next_clean / error_recovery_attempts, 4)

    receipt_path = trial_dir / "trial.json"
    receipt = {
        "schema_version": "1.0",
        "run_id": meta.get("run_id", trial_dir.parent.name),
        "trial_slug": meta.get("trial_slug", trial_dir.name),
        "raw_receipt": repo_rel_path(receipt_path),
        # Pinned provenance
        "faber_release": meta.get("faber_release") or "faber-v1.33.0",
        "faber_version": meta.get("faber_version", ""),
        "faber_tarball_sha256": meta.get("faber_tarball_sha256", ""),
        "faber_binary_sha256": meta.get("faber_binary_sha256", ""),
        "opencode_version": meta.get("opencode_version", ""),
        "container_arch": meta.get("container_arch", "x86_64-unknown-linux-gnu"),
        "isolation_mode": egress.get("isolation_mode", "linux_netns_unshare"),
        "isolation_verified": egress_ok,
        "ablation_arm": meta.get("ablation_arm") or meta.get("arm") or "full",
        "replicate": int(meta.get("replicate", 1)),
        "model_id": meta.get("model_id", ""),
        "resolved_model": (proxy.get("resolved_models") or [meta.get("model_id", "")])[0],
        "providers_used": proxy.get("providers_used") or [],
        "model_tier": meta.get("model_tier", ""),
        "model_variant": meta.get("model_variant") or meta.get("variant") or "",
        "temperature": meta.get("temperature"),
        # Per-task evaluation
        "task_id": meta.get("task_id") or meta.get("scenario_id") or "",
        "task_tier": int(meta.get("task_tier", 0)),
        "task_split": meta.get("task_split", "calibration"),
        "status": status,
        "passed": passed,
        "passed_checks": int(verify.get("passed_checks", 0)),
        "total_checks": int(verify.get("total_checks", 0)),
        "check_score": float(verify.get("score", 0.0)),
        "compiles_clean": compiles_clean,
        "warnings_clean": bool(audits.get("warnings_clean", False)),
        "format_clean": bool(audits.get("format_clean", False)),
        "tests_passed": int(audits.get("tests_passed", 0)),
        "tests_failed": int(audits.get("tests_failed", 0)),
        # Convergence & cost
        "turns_total": turns_total,
        "turns_to_pass": turns_to_pass,
        "tool_steps": len(tool_uses),
        "first_write_step": first_write_step,
        "last_write_step": last_write_step,
        "input_tokens": int(proxy.get("prompt_tokens", 0)),
        "output_tokens": int(proxy.get("completion_tokens", 0)),
        "cached_tokens": int(proxy.get("cached_tokens", 0)),
        "reasoning_tokens": int(proxy.get("reasoning_tokens", 0)),
        "cost_usd": float(proxy.get("cost_usd", 0.0)),
        "wall_s": float(meta.get("wall_s", meta.get("duration_sec", 0))),
        "api_latency_s": round(int(proxy.get("total_latency_ms", 0)) / 1000.0, 3),
        # Discovery & diagnostics
        "cli_commands_invoked": sorted(subcmd_total.keys()),
        "faber_total_cmds": sum(subcmd_total.values()),
        "faber_failed_cmds": sum(subcmd_failed.values()),
        "faber_by_subcmd": {
            k: {"total": subcmd_total[k], "failed": subcmd_failed[k]}
            for k in sorted(subcmd_total.keys())
        },
        "skills_read": skills_read,
        "discovery": discovery,
        "error_codes_hit": sorted(diag_codes.keys()),
        "diagnostic_counts": dict(diag_codes.most_common()),
        "diagnostic_samples": dict(diag_samples),
        "first_edit_fix_rate": first_edit_fix_rate,
        "phase_counts": dict(phase_counts),
        "checks": [
            {"name": c.get("name", ""), "passed": bool(c.get("passed")), "detail": str(c.get("detail", ""))}
            for c in checks_list
        ],
        "finished_at": meta.get("finished_at", ""),
    }
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def flatten_for_hf_jsonl(r: dict[str, Any]) -> dict[str, Any]:
    """Produce a flat, uniform-scalar-type row safe for HF Dataset Viewer & DuckDB."""
    d = r.get("discovery") or {}
    return {
        "run_id": str(r["run_id"]),
        "trial_slug": str(r["trial_slug"]),
        "raw_receipt": str(r["raw_receipt"]),
        "faber_release": str(r["faber_release"]),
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
        "model_variant": str(r["model_variant"]),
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
        "turns_to_pass": int(r["turns_to_pass"]) if r["turns_to_pass"] is not None else -1,
        "tool_steps": int(r["tool_steps"]),
        "first_write_step": int(r["first_write_step"]) if r["first_write_step"] is not None else -1,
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


def generate_run_report(run_dir: Path) -> Path:
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}

    receipts: list[dict[str, Any]] = []
    for child in sorted(run_dir.iterdir()):
        if child.is_dir() and (child / "trial-meta.json").is_file():
            receipts.append(analyze_trial_dir(child))

    # Write flat HF-ready trials.jsonl
    jsonl_path = run_dir / "trials.jsonl"
    jsonl_lines = [json.dumps(flatten_for_hf_jsonl(r), ensure_ascii=False) for r in receipts]
    jsonl_path.write_text("\n".join(jsonl_lines) + ("\n" if jsonl_lines else ""), encoding="utf-8")

    total = len(receipts)
    passed = sum(1 for r in receipts if r["passed"])
    warn_clean = sum(1 for r in receipts if r["warnings_clean"])
    egress_clean = sum(1 for r in receipts if r["isolation_verified"])
    total_cost = sum(float(r["cost_usd"]) for r in receipts)

    global_diags: collections.Counter[str] = collections.Counter()
    global_samples: dict[str, str] = {}
    for r in receipts:
        for code, cnt in (r.get("diagnostic_counts") or {}).items():
            global_diags[code] += cnt
        for code, samps in (r.get("diagnostic_samples") or {}).items():
            if code not in global_samples and samps:
                global_samples[code] = samps[0]

    lines: list[str] = []
    lines.append(f"# Paper 11 Trial Report — `{manifest.get('run_id', run_dir.name)}`\n")
    lines.append(f"- **Pass rate:** **{passed}/{total}** ({(100.0 * passed / total):.1f}%)" if total else "- **Pass rate:** 0/0")
    lines.append(f"- **Warning-free (`--deny-warnings`):** **{warn_clean}/{total}**")
    lines.append(f"- **Isolation verified (netns + hidden verifier):** **{egress_clean}/{total}**")
    lines.append(f"- **Total OpenRouter spend (proxy ground truth):** **${total_cost:.4f}**\n")

    lines.append("## Scoreboard\n")
    lines.append(
        "| Task | Arm | Model | Status | Checks | Warn-Free | Egress | Turns (to pass) | Faber Err/Tot | Tokens (In/Out) | Cost | Wall |"
    )
    lines.append("| --- | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: |")
    for r in receipts:
        st = "**PASS**" if r["passed"] else f"**FAIL** ({r['status']})"
        checks = f"{r['passed_checks']}/{r['total_checks']}"
        wf = "yes" if r["warnings_clean"] else "no"
        eg = "ok" if r["isolation_verified"] else "FAIL"
        ttp = f"{r['turns_total']} ({r['turns_to_pass']})" if r["turns_to_pass"] is not None else f"{r['turns_total']} (-)"
        ferr = f"{r['faber_failed_cmds']}/{r['faber_total_cmds']}"
        toks = f"{r['input_tokens']:,}/{r['output_tokens']:,}"
        cost = f"${r['cost_usd']:.4f}"
        lines.append(
            f"| `{r['task_id']}` | `{r['ablation_arm']}` | `{r['model_id']}` | {st} | "
            f"{checks} | {wf} | {eg} | {ttp} | {ferr} | {toks} | {cost} | {r['wall_s']:.0f}s |"
        )

    if global_diags:
        lines.append("\n## Top Compiler Diagnostics\n")
        lines.append("| Code | Count | Sample |")
        lines.append("| --- | ---: | --- |")
        for code, cnt in global_diags.most_common(20):
            samp = global_samples.get(code, "").replace("|", "\\|")
            lines.append(f"| `{code}` | {cnt} | `{samp}` |")

    lines.append("\n## Discovery Surface Usage\n")
    lines.append("| Trial | `--help` | `skill read` | `doc` | `explain` | `corpus` | First Write | Phases |")
    lines.append("| --- | :---: | :---: | :---: | :---: | :---: | :---: | --- |")
    for r in receipts:
        d = r.get("discovery") or {}
        ph = ", ".join(f"{k}:{v}" for k, v in sorted((r.get("phase_counts") or {}).items()))
        lines.append(
            f"| `{r['trial_slug']}` | {d.get('ran_help') or '-'} | {d.get('ran_skill_read') or '-'} | "
            f"{d.get('ran_doc') or '-'} | {d.get('ran_explain') or '-'} | {d.get('ran_corpus') or '-'} | "
            f"{r.get('first_write_step') or '-'} | {ph} |"
        )

    report_path = run_dir / "REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze a completed Paper 11 trial run directory.")
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    report = generate_run_report(args.run_dir)
    print(f"Wrote {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
