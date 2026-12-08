#!/usr/bin/env python3
"""Shared black-box verification + idiomaticity audit helpers for Paper 11 trials."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str = ""
    stdout: str = ""
    stderr: str = ""
    returncode: int | None = None


@dataclass
class Verifier:
    workspace: str
    sandbox_exec_cmd: list[str]
    env: dict[str, str]
    checks: list[CheckResult] = field(default_factory=list)
    audits: dict[str, Any] = field(default_factory=dict)

    def run_cmd(
        self,
        argv: list[str],
        *,
        timeout: int = 30,
        cwd: str | None = None,
        stdin_text: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        full = self.sandbox_exec_cmd + argv
        try:
            return subprocess.run(
                full,
                cwd=cwd or self.workspace,
                env=self.env,
                input=stdin_text,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            return subprocess.CompletedProcess(
                args=argv,
                returncode=124,
                stdout=(exc.stdout or "") if isinstance(exc.stdout, str) else "",
                stderr=f"TIMEOUT after {timeout}s",
            )

    def record(
        self,
        name: str,
        passed: bool,
        detail: str = "",
        proc: subprocess.CompletedProcess[str] | None = None,
    ) -> bool:
        self.checks.append(
            CheckResult(
                name=name,
                passed=passed,
                detail=detail,
                stdout=(proc.stdout[:1000] if proc else ""),
                stderr=(proc.stderr[:1000] if proc else ""),
                returncode=(proc.returncode if proc else None),
            )
        )
        return passed

    def check_manifest(self) -> bool:
        path = os.path.join(self.workspace, "faber.toml")
        ok = os.path.isfile(path)
        return self.record("manifest_exists", ok, "" if ok else "faber.toml not found in workspace root")

    def check_faber_check(self) -> bool:
        p = self.run_cmd(["faber", "check"])
        ok = p.returncode == 0
        # Also collect non-blocking idiomaticity audits
        pw = self.run_cmd(["faber", "check", "--deny-warnings"])
        self.audits["warnings_clean"] = pw.returncode == 0
        self.audits["warnings_stderr"] = pw.stderr[:1000] if pw.returncode != 0 else ""

        fab_files = sorted(str(f.relative_to(self.workspace)) for f in Path(self.workspace).rglob("*.fab"))
        self.audits["fab_file_count"] = len(fab_files)
        self.audits["fab_files"] = fab_files[:50]
        if fab_files:
            fmt_clean = True
            for rel in fab_files:
                pf = self.run_cmd(["faber", "format", rel])
                if pf.returncode != 0:
                    fmt_clean = False
                    break
            self.audits["format_clean"] = fmt_clean
        else:
            self.audits["format_clean"] = False

        return self.record(
            "faber_check",
            ok,
            "" if ok else f"exit {p.returncode}: {p.stderr.strip()[:300]}",
            p,
        )

    def check_faber_test(self, min_passed: int = 2) -> bool:
        p = self.run_cmd(["faber", "test", "--json"], timeout=45)
        if p.returncode != 0:
            return self.record(
                "faber_test",
                False,
                f"exit {p.returncode}: {(p.stderr or p.stdout).strip()[:300]}",
                p,
            )
        try:
            data = json.loads(p.stdout)
        except json.JSONDecodeError as exc:
            return self.record("faber_test", False, f"invalid JSON from faber test: {exc}", p)
        passed = int(data.get("passed", 0))
        failed = int(data.get("failed", 0))
        blocked = int(data.get("blocked", 0))
        success = bool(data.get("success", False))
        self.audits["tests_passed"] = passed
        self.audits["tests_failed"] = failed
        self.audits["tests_blocked"] = blocked
        ok = success and failed == 0 and blocked == 0 and passed >= min_passed
        detail = f"passed={passed} failed={failed} blocked={blocked} (need >= {min_passed})"
        return self.record("faber_test", ok, detail, p)

    def check_run_exact(
        self,
        name: str,
        args: list[str],
        expected_stdout: str,
        *,
        binary: str | None = None,
    ) -> bool:
        argv = [binary] + args if binary else (["faber", "run", "--"] + args if args else ["faber", "run"])
        p = self.run_cmd(argv)
        actual = p.stdout.strip()
        exp = expected_stdout.strip()
        ok = p.returncode == 0 and actual == exp
        detail = "" if ok else f"rc={p.returncode}; expected={exp!r}, actual={actual!r}"
        return self.record(name, ok, detail, p)

    def check_run_nonzero(
        self,
        name: str,
        args: list[str],
        *,
        binary: str | None = None,
    ) -> bool:
        argv = [binary] + args if binary else (["faber", "run", "--"] + args if args else ["faber", "run"])
        p = self.run_cmd(argv)
        ok = p.returncode != 0
        detail = "" if ok else f"expected non-zero exit, got rc=0 stdout={p.stdout.strip()!r}"
        return self.record(name, ok, detail, p)

    def summary(self) -> dict[str, Any]:
        total = len(self.checks)
        passed = sum(1 for c in self.checks if c.passed)
        return {
            "all_passed": total > 0 and passed == total,
            "passed_checks": passed,
            "total_checks": total,
            "score": round(passed / total, 4) if total else 0.0,
            "audits": self.audits,
            "checks": [
                {
                    "name": c.name,
                    "passed": c.passed,
                    "detail": c.detail,
                    "returncode": c.returncode,
                    "stdout": c.stdout,
                    "stderr": c.stderr,
                }
                for c in self.checks
            ],
        }


def make_verifier_from_args() -> Verifier:
    """Create a Verifier from JSON config passed via argv[1]."""
    cfg = json.loads(sys.argv[1])
    return Verifier(
        workspace=cfg["workspace"],
        sandbox_exec_cmd=cfg.get("sandbox_exec_cmd", []),
        env=cfg["env"],
    )
