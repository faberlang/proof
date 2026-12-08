#!/usr/bin/env python3
"""
Scenario-at-a-time Fly Machines wave orchestrator for Paper 11.

Execution model:
  - 1 private controller Fly Machine holds OPENROUTER_API_KEY and serves as
    OpenRouter proxy + result collector over Fly 6PN (*.internal:8080).
  - For each (scenario, arm, replicate) wave, spawns M ephemeral Fly Machines in
    parallel (1 Firecracker microVM per model in the roster, auto_destroy=true).
  - Waits for the entire wave to finish, downloads collected bundles + proxy logs
    over an authenticated `fly proxy` tunnel, and updates REPORT.md immediately.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import os
import re
import socket
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

HARNESS_ROOT = Path(__file__).resolve().parent
SCENARIOS_DIR = HARNESS_ROOT / "scenarios"
RUNS_DIR = HARNESS_ROOT / "runs"
FLY_MACHINES_API = "https://api.machines.dev/v1"


def slugify(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", text).strip("_")


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class FlyTokenManager:
    """Auto-refreshing Fly API token so multi-hour sweeps never hit 15m token expiry."""

    def __init__(self, refresh_sec: int = 300) -> None:
        self.refresh_sec = refresh_sec
        self._env_tok = os.environ.get("FLY_API_TOKEN", "").strip()
        self._tok = ""
        self._fetched_at = 0.0

    def get(self, *, force_refresh: bool = False) -> str:
        if self._env_tok:
            return self._env_tok
        now = time.monotonic()
        if force_refresh or not self._tok or (now - self._fetched_at) >= self.refresh_sec:
            env = dict(os.environ, FLY_NO_UPDATE_CHECK="1")
            proc = subprocess.run(["fly", "auth", "token"], capture_output=True, text=True, env=env, check=True)
            tok = proc.stdout.strip()
            if not tok:
                raise RuntimeError("`fly auth token` returned empty token; run `fly auth login` first")
            self._tok = tok
            self._fetched_at = now
        return self._tok


def fly_api_json(
    token_mgr: FlyTokenManager,
    method: str,
    url: str,
    *,
    body: dict[str, Any] | None = None,
    timeout: int = 30,
) -> Any:
    last_exc: Exception | None = None
    for attempt in range(3):
        tok = token_mgr.get(force_refresh=(attempt > 0))
        try:
            return http_json(method, url, headers={"Authorization": f"Bearer {tok}"}, body=body, timeout=timeout)
        except (TimeoutError, urllib.error.URLError, OSError) as exc:
            last_exc = exc
            time.sleep(2 * (attempt + 1))
            continue
        except RuntimeError as exc:
            last_exc = exc
            msg = str(exc)
            if attempt < 2 and ("HTTP 401" in msg or "HTTP 403" in msg or "HTTP 5" in msg or "token expired" in msg.lower()):
                time.sleep(1.5)
                continue
            raise
    raise RuntimeError(f"fly_api_json failed after retries: {method} {url}: {last_exc}")


def fetch_openrouter_catalog() -> dict[str, dict[str, Any]]:
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/models",
        headers={"User-Agent": "faber-paper-11-harness/0.1"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))["data"]
    return {m["id"]: m for m in data if isinstance(m, dict) and m.get("id")}


def build_model_meta(or_entry: dict[str, Any], model_id: str) -> dict[str, Any]:
    ctx = int(or_entry.get("context_length") or 128000)
    top_prov = or_entry.get("top_provider") or {}
    out_lim = int(top_prov.get("max_completion_tokens") or min(16384, ctx // 4))
    sp = set(or_entry.get("supported_parameters") or [])
    return {
        "name": str(or_entry.get("name") or model_id),
        "tool_call": "tools" in sp,
        "reasoning": ("reasoning" in sp) or ("include_reasoning" in sp),
        "limit": {"context": ctx, "output": out_lim},
    }


def http_json(
    method: str,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    body: dict[str, Any] | None = None,
    timeout: int = 30,
) -> dict[str, Any]:
    raw = json.dumps(body).encode("utf-8") if body is not None else None
    req_headers = {"Accept": "application/json"}
    if raw is not None:
        req_headers["Content-Type"] = "application/json"
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=raw, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            text = resp.read().decode("utf-8", errors="replace")
            return json.loads(text) if text.strip() else {}
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"HTTP {exc.code} {method} {url}: {err_body}") from exc


def http_bytes(url: str, *, headers: dict[str, str] | None = None, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers=headers or {}, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


class ControllerTunnel:
    def __init__(self, controller_app: str, admin_token: str) -> None:
        self.controller_app = controller_app
        self.admin_token = admin_token
        self.port = find_free_port()
        self.proc: subprocess.Popen[str] | None = None
        self.base_url = f"http://127.0.0.1:{self.port}"

    def admin_headers(self) -> dict[str, str]:
        return {"X-Admin-Token": self.admin_token} if self.admin_token else {}

    def __enter__(self) -> "ControllerTunnel":
        env = dict(os.environ, FLY_NO_UPDATE_CHECK="1")
        self.proc = subprocess.Popen(
            ["fly", "proxy", f"{self.port}:8080", "-a", self.controller_app],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        deadline = time.monotonic() + 25
        last_err = ""
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                err = self.proc.stderr.read() if self.proc.stderr else ""
                raise RuntimeError(f"fly proxy exited early ({self.proc.returncode}): {err}")
            try:
                health = http_json("GET", f"{self.base_url}/health", timeout=3)
                if health.get("ok"):
                    if not health.get("has_openrouter_key"):
                        raise RuntimeError(
                            f"controller {self.controller_app} is reachable, but OPENROUTER_API_KEY secret is not set!"
                        )
                    return self
            except Exception as exc:
                last_err = str(exc)
            time.sleep(0.75)
        raise RuntimeError(f"timed out waiting for fly proxy to {self.controller_app}: {last_err}")

    def __exit__(self, *_: Any) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def fly_create_machine(
    token_mgr: FlyTokenManager,
    trial_app: str,
    *,
    name: str,
    region: str,
    image: str,
    env: dict[str, str],
    cpus: int,
    memory_mb: int,
) -> dict[str, Any]:
    payload = {
        "name": name,
        "region": region,
        "config": {
            "image": image,
            "auto_destroy": True,
            "restart": {"policy": "no"},
            "guest": {"cpu_kind": "shared", "cpus": cpus, "memory_mb": memory_mb},
            "env": env,
        },
    }
    return fly_api_json(
        token_mgr,
        "POST",
        f"{FLY_MACHINES_API}/apps/{trial_app}/machines",
        body=payload,
        timeout=45,
    )


def fly_list_machines(token_mgr: FlyTokenManager, trial_app: str) -> list[dict[str, Any]]:
    res = fly_api_json(token_mgr, "GET", f"{FLY_MACHINES_API}/apps/{trial_app}/machines", timeout=20)
    return res if isinstance(res, list) else []


def fly_get_machine(token_mgr: FlyTokenManager, trial_app: str, machine_id: str) -> dict[str, Any] | None:
    try:
        return fly_api_json(
            token_mgr,
            "GET",
            f"{FLY_MACHINES_API}/apps/{trial_app}/machines/{machine_id}",
            timeout=15,
        )
    except RuntimeError as exc:
        if "HTTP 404" in str(exc):
            return None
        raise


def fly_force_destroy(token_mgr: FlyTokenManager, trial_app: str, machine_id: str) -> None:
    try:
        fly_api_json(
            token_mgr,
            "DELETE",
            f"{FLY_MACHINES_API}/apps/{trial_app}/machines/{machine_id}?force=true",
            timeout=20,
        )
    except Exception:
        pass


def discover_scenarios(selected: list[str] | None) -> list[Path]:
    all_dirs = sorted(p for p in SCENARIOS_DIR.iterdir() if p.is_dir() and (p / "scenario.json").is_file())
    if not selected:
        return all_dirs
    picked: list[Path] = []
    for name in selected:
        matches = [d for d in all_dirs if d.name == name or d.name.startswith(name)]
        if not matches:
            raise SystemExit(f"Unknown scenario: {name}. Available: {[d.name for d in all_dirs]}")
        for m in matches:
            if m not in picked:
                picked.append(m)
    return picked


def download_and_extract_trial(
    tunnel: ControllerTunnel,
    run_id: str,
    trial_slug: str,
    dest_dir: Path,
) -> bool:
    dest_dir.mkdir(parents=True, exist_ok=True)
    # Proxy log (always fetch if available)
    try:
        plog = http_bytes(
            f"{tunnel.base_url}/admin/proxy-log/{run_id}/{trial_slug}",
            headers=tunnel.admin_headers(),
        )
        (dest_dir / "proxy_calls.jsonl").write_bytes(plog)
    except Exception:
        pass

    # Trial bundle
    try:
        raw = http_bytes(
            f"{tunnel.base_url}/admin/bundle/{run_id}/{trial_slug}",
            headers=tunnel.admin_headers(),
        )
    except Exception:
        return False

    bundle_path = dest_dir / "bundle.tar.gz"
    bundle_path.write_bytes(raw)
    with tarfile.open(bundle_path, "r:gz") as tf:
        tf.extractall(dest_dir, filter="data")
    bundle_path.unlink(missing_ok=True)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Orchestrate Paper 11 Fly Machines trial waves.")
    parser.add_argument("--controller-app", required=True, help="Fly app name of the private controller/proxy.")
    parser.add_argument("--trial-app", required=True, help="Fly app name for ephemeral trial microVMs.")
    parser.add_argument("--trial-image", required=True, help="Full Fly registry image ref (e.g. registry.fly.io/faber-p11-trial:pilot).")
    parser.add_argument("--roster", type=Path, required=True, help="JSON roster of OpenRouter models.")
    parser.add_argument("--scenarios", nargs="+", default=None, help="Scenario IDs (default: all).")
    parser.add_argument("--arms", nargs="+", default=["full"], choices=["full", "no-help-banner", "no-skills", "diagnostics-only"])
    parser.add_argument("--replicates", type=int, default=1, help="Independent replicates per cell (default: 1).")
    parser.add_argument("--region", default="iad", help="Fly region for trial VMs (default: iad).")
    parser.add_argument("--cpus", type=int, default=2, help="Shared vCPUs per trial VM (default: 2).")
    parser.add_argument("--memory-mb", type=int, default=2048, help="RAM MB per trial VM (default: 2048).")
    parser.add_argument("--timeout-sec", type=int, default=None, help="Override OpenCode timeout per trial.")
    parser.add_argument("--max-trial-usd", type=float, default=2.00, help="Hard USD spend cap per trial.")
    parser.add_argument("--max-run-usd", type=float, default=25.00, help="Hard USD spend cap for entire run.")
    parser.add_argument("--admin-token", default=os.environ.get("P11_ADMIN_TOKEN", ""), help="Controller ADMIN_TOKEN.")
    parser.add_argument("--resume", default="", help="Resume an existing run_id directory.")
    parser.add_argument("--tag", default="", help="Optional run ID suffix.")
    args = parser.parse_args()

    roster_data = json.loads(args.roster.read_text(encoding="utf-8"))
    models: list[dict[str, Any]] = roster_data["models"]
    scenarios = discover_scenarios(args.scenarios)

    print(f"Fetching OpenRouter model catalog to validate {len(models)} roster entries...", flush=True)
    catalog = fetch_openrouter_catalog()
    model_metas: dict[str, dict[str, Any]] = {}
    for m in models:
        mid = m["model_id"]
        if mid not in catalog:
            raise SystemExit(f"ERROR: model_id {mid!r} not found in OpenRouter /api/v1/models")
        meta = build_model_meta(catalog[mid], mid)
        if not meta["tool_call"]:
            raise SystemExit(f"ERROR: model_id {mid!r} does not advertise OpenRouter tool calling support")
        model_metas[mid] = meta

    token_mgr = FlyTokenManager(refresh_sec=300)
    token_mgr.get()

    if args.resume:
        run_id = args.resume
    else:
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        tag_part = f"-{slugify(args.tag)}" if args.tag else f"-{slugify(roster_data.get('name', 'run'))}"
        run_id = f"{stamp}{tag_part}"

    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "run_id": run_id,
        "started_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "controller_app": args.controller_app,
        "trial_app": args.trial_app,
        "trial_image": args.trial_image,
        "region": args.region,
        "arms": args.arms,
        "replicates": args.replicates,
        "scenarios": [s.name for s in scenarios],
        "roster": roster_data,
        "max_trial_usd": args.max_trial_usd,
        "max_run_usd": args.max_run_usd,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    from analyze import generate_run_report

    with ControllerTunnel(args.controller_app, args.admin_token) as tunnel:
        print(f"Connected to controller {args.controller_app} via local tunnel {tunnel.base_url}", flush=True)

        for arm in args.arms:
            for sc_dir in scenarios:
                sc = json.loads((sc_dir / "scenario.json").read_text(encoding="utf-8"))
                sc_id = sc["id"]
                trial_timeout = args.timeout_sec or int(sc.get("timeout_sec", 300))

                for rep in range(1, args.replicates + 1):
                    # Sync any bundles already collected on controller and adopt any live Fly Machines
                    controller_trials: dict[str, Any] = {}
                    try:
                        st0 = http_json(
                            "GET",
                            f"{tunnel.base_url}/admin/status/{run_id}",
                            headers=tunnel.admin_headers(),
                        )
                        controller_trials = st0.get("trials") or {}
                    except Exception:
                        pass

                    active_machines: dict[str, str] = {}
                    for m_obj in fly_list_machines(token_mgr, args.trial_app):
                        if m_obj.get("state") in ("created", "starting", "started"):
                            menv = (m_obj.get("config") or {}).get("env") or {}
                            if menv.get("TRIAL_RUN_ID") == run_id and menv.get("TRIAL_SLUG"):
                                active_machines[str(menv["TRIAL_SLUG"])] = str(m_obj["id"])

                    wave_trials: list[dict[str, Any]] = []
                    launched: dict[str, str] = {}
                    for m in models:
                        mslug = slugify(m.get("slug") or m["model_id"])
                        tslug = f"{sc_id}__{arm}__r{rep}__{mslug}"
                        if (run_dir / tslug / "verify.json").is_file():
                            print(f"  [SKIP] {tslug} (already collected)", flush=True)
                            continue
                        if (controller_trials.get(tslug) or {}).get("bundle_collected"):
                            if download_and_extract_trial(tunnel, run_id, tslug, run_dir / tslug):
                                print(f"  [SYNCED] {tslug} (downloaded from controller)", flush=True)
                                continue
                        if tslug in active_machines:
                            launched[tslug] = active_machines[tslug]
                            print(f"  [ADOPTED] {tslug} -> running machine {launched[tslug]}", flush=True)
                            continue
                        wave_trials.append(
                            {
                                "trial_slug": tslug,
                                "scenario_id": sc_id,
                                "task_tier": int(sc.get("tier", 0)),
                                "task_split": str(sc.get("split", "calibration")),
                                "arm": arm,
                                "replicate": rep,
                                "model_id": m["model_id"],
                                "model_tier": str(m.get("tier", "")),
                                "variant": m.get("variant", ""),
                                "provider": m.get("provider"),
                                "max_cost_usd": float(m.get("max_cost_usd", args.max_trial_usd)),
                            }
                        )

                    if not wave_trials and not launched:
                        continue

                    print(
                        f"\n=== Wave: scenario={sc_id} arm={arm} rep={rep}/{args.replicates} "
                        f"({len(wave_trials)} launching + {len(launched)} adopted) ===",
                        flush=True,
                    )

                    if wave_trials:
                        reg = http_json(
                            "POST",
                            f"{tunnel.base_url}/admin/register",
                            headers=tunnel.admin_headers(),
                            body={
                                "run_id": run_id,
                                "max_run_usd": args.max_run_usd,
                                "trials": wave_trials,
                            },
                        )
                        tokens: dict[str, str] = reg["tokens"]

                        # Launch all M Fly Machines in parallel for this scenario wave
                        with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, len(wave_trials))) as pool:
                            futs = {}
                            for t in wave_trials:
                                tslug = t["trial_slug"]
                                mname = f"p11-{slugify(tslug)[-40:]}-{int(time.time()) % 10000}".lower().replace("_", "-")
                                mname = re.sub(r"[^a-z0-9-]+", "-", mname).strip("-")[:60]
                                env_map = {
                                    "TRIAL_RUN_ID": run_id,
                                    "TRIAL_SLUG": tslug,
                                    "SCENARIO_ID": sc_id,
                                    "TASK_TIER": str(t["task_tier"]),
                                    "TASK_SPLIT": t["task_split"],
                                    "FABER_ARM": arm,
                                    "REPLICATE": str(rep),
                                    "MODEL_ID": t["model_id"],
                                    "MODEL_TIER": t["model_tier"],
                                    "MODEL_VARIANT": t["variant"],
                                    "MODEL_META_JSON": json.dumps(model_metas[t["model_id"]]),
                                    "CONTROLLER_HOST": f"{args.controller_app}.internal",
                                    "CONTROLLER_PORT": "8080",
                                    "TRIAL_TOKEN": tokens[tslug],
                                    "TRIAL_TIMEOUT_SEC": str(trial_timeout),
                                }
                                futs[
                                    pool.submit(
                                        fly_create_machine,
                                        token_mgr,
                                        args.trial_app,
                                        name=mname,
                                        region=args.region,
                                        image=args.trial_image,
                                        env=env_map,
                                        cpus=args.cpus,
                                        memory_mb=args.memory_mb,
                                    )
                                ] = tslug

                            for fut in concurrent.futures.as_completed(futs):
                                tslug = futs[fut]
                                try:
                                    mresp = fut.result()
                                    mid = mresp["id"]
                                    launched[tslug] = mid
                                    print(f"  [LAUNCHED] {tslug} -> machine {mid}", flush=True)
                                except Exception as exc:
                                    print(f"  [LAUNCH_ERR] {tslug}: {exc}", flush=True)

                    # Wave barrier: wait until every launched machine has uploaded its bundle or terminated
                    wave_deadline = time.monotonic() + trial_timeout + 150
                    pending = set(launched.keys())
                    downloaded: set[str] = set()

                    while pending and time.monotonic() < wave_deadline:
                        st = http_json(
                            "GET",
                            f"{tunnel.base_url}/admin/status/{run_id}",
                            headers=tunnel.admin_headers(),
                        )
                        trials_st = st.get("trials") or {}
                        still_waiting: set[str] = set()

                        for tslug in sorted(pending):
                            tst = trials_st.get(tslug) or {}
                            if tst.get("bundle_collected"):
                                ok = download_and_extract_trial(tunnel, run_id, tslug, run_dir / tslug)
                                if ok:
                                    downloaded.add(tslug)
                                    vpath = run_dir / tslug / "verify.json"
                                    v = json.loads(vpath.read_text(encoding="utf-8")) if vpath.is_file() else {}
                                    tag = "PASS" if v.get("all_passed") else "FAIL"
                                    print(
                                        f"  [{tag}] {tslug} | checks={v.get('passed_checks',0)}/{v.get('total_checks',0)} "
                                        f"reqs={tst.get('requests',0)} cost=${float(tst.get('cost_usd') or 0.0):.4f}",
                                        flush=True,
                                    )
                                    continue

                            m_info = fly_get_machine(token_mgr, args.trial_app, launched[tslug])
                            m_state = (m_info or {}).get("state", "destroyed")
                            if m_state in ("stopped", "destroyed"):
                                # Brief grace wait in case the final /collect POST just committed
                                time.sleep(1.5)
                                ok = download_and_extract_trial(tunnel, run_id, tslug, run_dir / tslug)
                                if ok:
                                    downloaded.add(tslug)
                                    vpath = run_dir / tslug / "verify.json"
                                    v = json.loads(vpath.read_text(encoding="utf-8")) if vpath.is_file() else {}
                                    tag = "PASS" if v.get("all_passed") else "FAIL"
                                    print(
                                        f"  [{tag}] {tslug} | checks={v.get('passed_checks',0)}/{v.get('total_checks',0)} "
                                        f"reqs={tst.get('requests',0)} cost=${float(tst.get('cost_usd') or 0.0):.4f}",
                                        flush=True,
                                    )
                                else:
                                    print(
                                        f"  [EXITED_NO_BUNDLE] {tslug} (machine={launched[tslug]} state={m_state} "
                                        f"reqs={tst.get('requests',0)} cost=${float(tst.get('cost_usd') or 0.0):.4f})",
                                        flush=True,
                                    )
                                continue

                            still_waiting.add(tslug)

                        pending = still_waiting
                        if pending:
                            total_cost = float(st.get("cost_usd") or 0.0)
                            print(
                                f"  ... waiting on {len(pending)}/{len(launched)} machines "
                                f"(run spend=${total_cost:.4f})",
                                flush=True,
                            )
                            time.sleep(5)

                    # Clean up any timed-out straggler machines
                    for tslug in sorted(pending):
                        print(f"  [WAVE_TIMEOUT] force-destroying {tslug} ({launched[tslug]})", flush=True)
                        fly_force_destroy(token_mgr, args.trial_app, launched[tslug])
                        download_and_extract_trial(tunnel, run_id, tslug, run_dir / tslug)

                    report_path = generate_run_report(run_dir)
                    print(f"Wave complete. Updated report: {report_path}", flush=True)

    manifest["finished_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nRun {run_id} finished. Report: {run_dir / 'REPORT.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
