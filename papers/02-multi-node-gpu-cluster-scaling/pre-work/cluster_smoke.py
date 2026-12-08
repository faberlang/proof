#!/usr/bin/env python3
"""Generalized N-pod x G-GPU cloud cluster smoke launcher for faber-edge.

Supports:
  - Homogeneous multi-pod clusters (--pods N --gpus-per-pod G)
  - Heterogeneous worldwide clusters (--heterogeneous-only --one-per-sku-dc)
  - Asymmetric mixed-width bags of pods (--pod-gpu-counts 3,2,1,1,1)

Features:
  - Installs the published faber-edge Linux release binary with SHA-256 verification
    (zero on-pod Rust compilation).
  - Runs a 2-second M x M overlay TCP mesh probe and automatically prunes any
    isolated or same-host hairpin-colliding pods down to a 100% full-mesh clique.
  - Elects the lowest-median-RTT pod as NODE_RANK=0 (coordinator).
  - Distributes an ephemeral 256-bit bootstrap token (mode 0600, never logged).
  - Persists JSON summaries incrementally after every workload and guarantees
    teardown of all created pods in a finally block.

Configuration (CLI flags or environment variables):
  CLUSTER_API_BASE / --api-base        Cloud pod v2 REST API base URL (required)
  CLUSTER_API_KEY  / --api-key-file    Bearer API key or path to key file (required)
  CLUSTER_IMAGE    / --image           CUDA container image with Python 3 & git (required)
  CLUSTER_DNS_SUFFIX / --dns-suffix    Optional internal DNS suffix fallback
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import os
import pathlib
import secrets
import sys
import time
import urllib.error
import urllib.request

DEFAULT_FABER_URL = (
    "https://github.com/faberlang/releases/releases/download/"
    "faber-edge/faber-v1.34.0-x86_64-unknown-linux-gnu.tar.gz"
)


def load_key(api_key: str, api_key_file: str) -> str:
    if api_key:
        return api_key.strip()
    env_key = os.environ.get("CLUSTER_API_KEY", "").strip()
    if env_key:
        return env_key
    if api_key_file:
        return pathlib.Path(api_key_file).expanduser().read_text(encoding="utf-8").strip()
    raise SystemExit("ERROR: provide --api-key-file or set CLUSTER_API_KEY")


def api_req(
    api_base: str,
    key: str,
    method: str,
    path: str,
    body: dict | None = None,
    timeout: int = 45,
) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {
        "Authorization": f"Bearer {key}",
        "User-Agent": "faber-cluster-smoke/0.1",
    }
    if data is not None:
        headers["Content-Type"] = "application/json"
    last_exc: Exception | None = None
    max_attempts = 1 if (method == "POST" and path == "/v2/pods") else 4
    url = api_base.rstrip("/") + path
    for attempt in range(max_attempts):
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:600]
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < max_attempts:
                time.sleep(1.5 * (attempt + 1))
                last_exc = RuntimeError(f"HTTP {exc.code} {method} {path}: {err_body}")
                continue
            raise RuntimeError(f"HTTP {exc.code} {method} {path}: {err_body}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if attempt + 1 < max_attempts:
                time.sleep(1.5 * (attempt + 1))
                last_exc = exc
                continue
            raise
    assert last_exc is not None
    raise last_exc


def list_pods(api_base: str, key: str) -> list[dict]:
    return api_req(api_base, key, "GET", "/v2/pods").get("pods", [])


def delete_pod(api_base: str, key: str, pod_id: str) -> None:
    try:
        api_req(api_base, key, "DELETE", f"/v2/pods/{pod_id}")
    except RuntimeError as exc:
        if "HTTP 404" in str(exc):
            return
        print(f"[teardown] DELETE /v2/pods/{pod_id}: {exc}", flush=True)


def teardown_all(api_base: str, key: str, pod_ids: list[str]) -> bool:
    if not pod_ids:
        return True
    print(f"[teardown] deleting {len(pod_ids)} pod(s)...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, len(pod_ids))) as pool:
        list(pool.map(lambda pid: delete_pod(api_base, key, pid), pod_ids))
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        remaining = list_pods(api_base, key)
        rem_ids = [p["id"] for p in remaining if p["id"] in pod_ids]
        if not rem_ids:
            print("[teardown] CONFIRMED: all created pods deleted", flush=True)
            return True
        for pid in rem_ids:
            delete_pod(api_base, key, pid)
        time.sleep(3)
    print(f"[teardown] WARNING: pods still present: {len(list_pods(api_base, key))}", flush=True)
    return False


def wait_running(api_base: str, key: str, pod_id: str, deadline: float) -> dict:
    while time.monotonic() < deadline:
        pod = api_req(api_base, key, "GET", f"/v2/pods/{pod_id}")
        status = pod.get("status")
        if status == "RUNNING":
            return pod
        if status in ("EXITED", "TERMINATED", "ERROR"):
            raise RuntimeError(f"pod {pod_id} entered terminal status {status}")
        time.sleep(3)
    raise RuntimeError(f"timed out waiting for pod {pod_id} RUNNING")


def exec_short(api_base: str, key: str, pod_id: str, cmd: list[str], timeout_s: int = 20) -> dict:
    return api_req(
        api_base,
        key,
        "POST",
        f"/v2/pods/{pod_id}/exec",
        {"command": cmd, "timeoutSeconds": min(timeout_s, 25)},
        timeout=35,
    )


def wait_exec_ready(api_base: str, key: str, pod_id: str, deadline: float) -> None:
    while time.monotonic() < deadline:
        try:
            res = exec_short(api_base, key, pod_id, ["sh", "-c", "echo ready"], timeout_s=10)
            if res.get("exitCode") == 0 and "ready" in (res.get("stdout") or ""):
                return
        except Exception:
            pass
        time.sleep(3)
    raise RuntimeError(f"exec never became ready on pod {pod_id}")


def start_bg(api_base: str, key: str, pod_id: str, job_name: str, script: str) -> None:
    b64 = base64.b64encode(script.encode("utf-8")).decode("ascii")
    launcher = (
        f"rm -f /tmp/{job_name}.rc /tmp/{job_name}.out /tmp/{job_name}.err /tmp/{job_name}.sh && "
        f"printf '%s' '{b64}' | base64 -d > /tmp/{job_name}.sh && "
        f"chmod +x /tmp/{job_name}.sh && "
        f"nohup sh -c '/tmp/{job_name}.sh > /tmp/{job_name}.out 2> /tmp/{job_name}.err; echo $? > /tmp/{job_name}.rc' "
        f"</dev/null >/dev/null 2>&1 &"
    )
    res = exec_short(api_base, key, pod_id, ["sh", "-c", launcher], timeout_s=15)
    if res.get("exitCode") != 0:
        raise RuntimeError(f"failed to start bg job {job_name} on {pod_id}: {res}")


def poll_bg(api_base: str, key: str, pod_id: str, job_name: str, deadline: float) -> tuple[int, str, str]:
    while time.monotonic() < deadline:
        res = exec_short(
            api_base,
            key,
            pod_id,
            ["sh", "-c", f"if [ -f /tmp/{job_name}.rc ]; then cat /tmp/{job_name}.rc; else echo RUNNING; fi"],
            timeout_s=10,
        )
        out = (res.get("stdout") or "").strip()
        if out and out != "RUNNING":
            rc = int(out.splitlines()[0])
            o = exec_short(api_base, key, pod_id, ["sh", "-c", f"cat /tmp/{job_name}.out 2>/dev/null || true"], timeout_s=15)
            e = exec_short(api_base, key, pod_id, ["sh", "-c", f"cat /tmp/{job_name}.err 2>/dev/null || true"], timeout_s=15)
            return rc, o.get("stdout") or "", e.get("stdout") or ""
        time.sleep(3)
    raise RuntimeError(f"timed out waiting for bg job {job_name} on {pod_id}")


def write_secret_file(api_base: str, key: str, pod_id: str, path: str, content: str) -> None:
    b64 = base64.b64encode(content.encode("utf-8")).decode("ascii")
    res = exec_short(
        api_base,
        key,
        pod_id,
        ["sh", "-c", f"umask 077 && printf '%s' '{b64}' | base64 -d > {path} && chmod 600 {path}"],
        timeout_s=10,
    )
    if res.get("exitCode") != 0:
        raise RuntimeError(f"failed to write secret file on {pod_id}: exit={res.get('exitCode')}")


def discover_live_candidates(
    api_base: str,
    key: str,
    pod_count: int,
    gpus_per_pod_list: list[int],
    max_cost_hr: float,
    preferred_skus: list[str] | None,
    allow_b200_b300: bool = False,
) -> list[tuple[str, int, list[str], float]]:
    dcs_gn = {
        d["id"]: d["globalNetwork"]
        for d in api_req(api_base, key, "GET", "/v2/catalog/datacenters")["dataCenters"]
    }
    out: list[tuple[str, int, list[str], float]] = []
    for gpu_count in gpus_per_pod_list:
        res = api_req(
            api_base,
            key,
            "GET",
            f"/v2/catalog/gpus?include=AVAILABILITY&product=POD&cloud=SECURE&count={gpu_count}",
        )
        gpus = [
            g
            for g in res["gpus"]
            if g.get("manufacturer") == "NVIDIA" and g.get("availability") not in (None, "NONE")
        ]
        gpus.sort(key=lambda x: (x.get("price") or {}).get("secure") or 999)
        for g in gpus:
            if not allow_b200_b300 and ("B200" in g["id"] or "B300" in g["id"]):
                continue
            if preferred_skus and g["id"] not in preferred_skus:
                continue
            price = (g.get("price") or {}).get("secure")
            if not price or price * gpu_count * pod_count > max_cost_hr:
                continue
            gn_dcs = [d["id"] for d in (g.get("dataCenters") or []) if dcs_gn.get(d["id"])]
            if gn_dcs:
                out.append((g["id"], gpu_count, gn_dcs, float(price)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--api-base", type=str, default=os.environ.get("CLUSTER_API_BASE", ""), help="Cloud pod v2 REST API base URL (or CLUSTER_API_BASE)")
    ap.add_argument("--api-key", type=str, default="", help="Bearer API key (prefer CLUSTER_API_KEY env var or --api-key-file)")
    ap.add_argument("--api-key-file", type=str, default="", help="Path to file containing the Bearer API key")
    ap.add_argument("--image", type=str, default=os.environ.get("CLUSTER_IMAGE", ""), help="Container image with CUDA, Python 3, curl, and git (or CLUSTER_IMAGE)")
    ap.add_argument("--dns-suffix", type=str, default=os.environ.get("CLUSTER_DNS_SUFFIX", ""), help="Optional internal DNS suffix if overlay IP is omitted in pod metadata")
    ap.add_argument("--faber-url", type=str, default=DEFAULT_FABER_URL, help="Release tarball URL for Linux faber binary (expects matching .sha256 sidecar)")
    ap.add_argument("--out-dir", type=str, default="./cluster-smoke-out", help="Directory to write JSON run summaries")
    ap.add_argument("--pods", type=int, default=2)
    ap.add_argument("--spare", type=int, default=0, help="Extra spare pods to allocate and prune down to an exact full-mesh N-pod clique")
    ap.add_argument("--gpus-per-pod", type=str, default="1", help="Comma-separated GPU-per-pod preference list, e.g. '2,1' or '1'")
    ap.add_argument("--pod-gpu-counts", type=str, default="", help="Comma-separated asymmetric per-pod GPU counts, e.g. '3,2,1,1,1'")
    ap.add_argument("--max-cost-hr", type=float, default=20.0)
    ap.add_argument("--deadline-min", type=float, default=8.0)
    ap.add_argument("--sku", action="append", default=None, help="Restrict to specific GPU SKU id(s)")
    ap.add_argument("--same-dc", action="store_true", help="Require all pods in the same datacenter")
    ap.add_argument("--exclude-dc", action="append", default=[], help="Exclude specific datacenter IDs")
    ap.add_argument("--allow-heterogeneous", action="store_true", help="Fill remaining pods from other cheap overlay-capable SKUs if one SKU runs out")
    ap.add_argument("--heterogeneous-only", action="store_true", help="Skip homogeneous attempt and greedily allocate cheapest overlay-capable pods worldwide")
    ap.add_argument("--one-per-sku-dc", action="store_true", help="Prefer at most 1 pod per (dc, gpu_sku) on Pass 1 so pods land on distinct physical hosts")
    ap.add_argument("--allow-b200-b300", action="store_true", help="Include B200/B300 SKUs (excluded by default to keep smoke costs low)")
    args = ap.parse_args()

    if not args.api_base:
        raise SystemExit("ERROR: provide --api-base or set CLUSTER_API_BASE")
    if not args.image:
        raise SystemExit("ERROR: provide --image or set CLUSTER_IMAGE")

    api_base = args.api_base.rstrip("/")
    faber_url = args.faber_url
    faber_sha_url = faber_url + ".sha256"
    out_dir = pathlib.Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    key = load_key(args.api_key, args.api_key_file)
    t0 = time.monotonic()
    hard_deadline = t0 + args.deadline_min * 60.0

    existing = list_pods(api_base, key)
    if existing:
        print(f"ERROR: refusing to start with {len(existing)} existing pod(s)", file=sys.stderr)
        return 2

    pod_gpu_counts = [int(x) for x in args.pod_gpu_counts.split(",") if x.strip()] if args.pod_gpu_counts else []
    if pod_gpu_counts:
        args.pods = len(pod_gpu_counts)
        target_alloc = len(pod_gpu_counts)
    else:
        target_alloc = args.pods + args.spare
    gpu_counts = [int(x) for x in args.gpus_per_pod.split(",") if x.strip()]
    candidates = (
        []
        if pod_gpu_counts
        else discover_live_candidates(api_base, key, target_alloc, gpu_counts, args.max_cost_hr, args.sku, args.allow_b200_b300)
    )
    if pod_gpu_counts:
        print(
            f"[preflight] asymmetric bag request: pod_gpu_counts={pod_gpu_counts} "
            f"(total={sum(pod_gpu_counts)} GPUs across {len(pod_gpu_counts)} pods, <= ${args.max_cost_hr:.2f}/hr)",
            flush=True,
        )
    else:
        print(
            f"[preflight] live overlay-capable candidates for {args.pods} pods "
            f"(+{args.spare} spare = {target_alloc}, <= ${args.max_cost_hr:.2f}/hr):",
            flush=True,
        )
        for sku, cnt, dcs, p in candidates:
            print(f"  {target_alloc}x ({cnt}x {sku}) in {dcs} -> ${p * cnt * target_alloc:.2f}/hr", flush=True)

    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + secrets.token_hex(3)
    all_created_ids: list[str] = []
    created_ids: list[str] = []
    created_meta: list[dict] = []
    chosen_gpu_count = 0

    try:
        excluded = set(args.exclude_dc or [])

        # 0. Asymmetric bag allocation (--pod-gpu-counts 3,2,1,1,1)
        if pod_gpu_counts:
            running_cost_hr = 0.0
            used_sku_dc: set[tuple[str, str]] = set()
            used_mig_dcs: set[str] = set()
            cand_cache: dict[int, list[tuple[float, str, str, int]]] = {}
            for req_g in sorted(pod_gpu_counts, reverse=True):
                if req_g not in cand_cache:
                    raw = discover_live_candidates(api_base, key, 1, [req_g], args.max_cost_hr, args.sku, args.allow_b200_b300)
                    slots = [
                        (unit_price * gpu_count, dc, gpu_id, gpu_count)
                        for gpu_id, gpu_count, gn_dcs, unit_price in raw
                        for dc in gn_dcs
                        if dc not in excluded
                    ]
                    slots.sort(key=lambda s: (s[0], s[1], s[2]))
                    cand_cache[req_g] = slots
                allocated = False
                for slot_cost, dc, gpu_id, gpu_count in cand_cache[req_g]:
                    if (dc, gpu_id) in used_sku_dc or running_cost_hr + slot_cost > args.max_cost_hr:
                        continue
                    is_mig = "MIG" in gpu_id
                    if is_mig and dc in used_mig_dcs:
                        continue
                    rank = len(created_ids)
                    body = {
                        "name": f"faber-cluster-asym-{run_id}-n{rank}-g{gpu_count}",
                        "cloud": "SECURE",
                        "image": args.image,
                        "disk": 20,
                        "globalNetworking": True,
                        "dataCenterIds": [dc],
                        "gpu": {"id": gpu_id, "count": gpu_count},
                    }
                    try:
                        pod = api_req(api_base, key, "POST", "/v2/pods", body, timeout=45)
                        pid = pod["id"]
                        created_ids.append(pid)
                        all_created_ids.append(pid)
                        c = float(pod.get("cost") or slot_cost)
                        running_cost_hr += c
                        used_sku_dc.add((dc, gpu_id))
                        if is_mig:
                            used_mig_dcs.add(dc)
                        created_meta.append({"id": pid, "sku": gpu_id, "gpus": gpu_count, "dc": pod.get("dataCenterId"), "cost": c})
                        print(f"[provision-asym] created rank={rank} gpus={gpu_count} sku={gpu_id} dc={pod.get('dataCenterId')} cost={c}/hr (total=${running_cost_hr:.2f}/hr)", flush=True)
                        allocated = True
                        break
                    except Exception as exc:
                        used_sku_dc.add((dc, gpu_id))
                        print(f"[provision-asym] skip {gpu_count}x {gpu_id} dc={dc}: {str(exc)[:140]}", flush=True)
                        continue
                if not allocated:
                    raise RuntimeError(f"unable to allocate {req_g}-GPU pod under ${args.max_cost_hr:.2f}/hr")
            chosen_gpu_count = sum(m["gpus"] for m in created_meta)

        # 1. Homogeneous allocation
        expanded: list[tuple[str, int, list[str], float]] = []
        if not args.heterogeneous_only and not pod_gpu_counts:
            for gpu_id, gpu_count, gn_dcs, unit_price in candidates:
                filtered_dcs = [dc for dc in gn_dcs if dc not in excluded]
                if not filtered_dcs:
                    continue
                if args.same_dc:
                    for dc in filtered_dcs:
                        expanded.append((gpu_id, gpu_count, [dc], unit_price))
                else:
                    expanded.append((gpu_id, gpu_count, filtered_dcs, unit_price))

        for gpu_id, gpu_count, gn_dcs, unit_price in expanded:
            total_hr = unit_price * gpu_count * args.pods
            print(f"[provision] trying {args.pods}x ({gpu_count}x {gpu_id}) in {gn_dcs} (~${total_hr:.2f}/hr)...", flush=True)
            attempt_ids: list[str] = []
            attempt_meta: list[dict] = []
            ok = True
            for rank in range(args.pods):
                body = {
                    "name": f"faber-cluster-{args.pods}x{gpu_count}-{run_id}-n{rank}",
                    "cloud": "SECURE",
                    "image": args.image,
                    "disk": 20,
                    "globalNetworking": True,
                    "dataCenterIds": gn_dcs,
                    "gpu": {"id": gpu_id, "count": gpu_count},
                }
                try:
                    pod = api_req(api_base, key, "POST", "/v2/pods", body, timeout=45)
                    pid = pod["id"]
                    attempt_ids.append(pid)
                    attempt_meta.append({"id": pid, "sku": gpu_id, "gpus": gpu_count, "dc": pod.get("dataCenterId"), "cost": pod.get("cost")})
                    created_ids.append(pid)
                    all_created_ids.append(pid)
                    print(f"[provision] created rank={rank} dc={pod.get('dataCenterId')} cost={pod.get('cost')}/hr", flush=True)
                except Exception as exc:
                    print(f"[provision] rank={rank} failed ({gpu_count}x {gpu_id}): {str(exc)[:220]}", flush=True)
                    ok = False
                    break
            if ok and len(attempt_ids) == args.pods:
                created_meta = attempt_meta
                chosen_gpu_count = gpu_count
                break
            if attempt_ids:
                teardown_all(api_base, key, attempt_ids)
                created_ids = [p for p in created_ids if p not in attempt_ids]

        # 1b. Heterogeneous greedy cheapest-first worldwide allocation
        if len(created_ids) < target_alloc and (args.allow_heterogeneous or args.heterogeneous_only):
            target_g = gpu_counts[-1]
            het_cands = discover_live_candidates(api_base, key, 1, [target_g], args.max_cost_hr, args.sku, args.allow_b200_b300)
            running_cost_hr = 0.0
            used_mig_dcs = set()
            if args.one_per_sku_dc:
                base_slots = [
                    (unit_price * gpu_count, dc, gpu_id, gpu_count)
                    for gpu_id, gpu_count, gn_dcs, unit_price in het_cands
                    for dc in gn_dcs
                    if dc not in excluded
                ]
                base_slots.sort(key=lambda s: (s[0], s[1], s[2]))
                exhausted_slots: set[tuple[str, str]] = set()
                for pass_idx in range(1, 4):
                    if len(created_ids) >= target_alloc:
                        break
                    for slot_cost, dc, gpu_id, gpu_count in base_slots:
                        if len(created_ids) >= target_alloc:
                            break
                        if (dc, gpu_id) in exhausted_slots or running_cost_hr + slot_cost > args.max_cost_hr:
                            continue
                        is_mig = "MIG" in gpu_id
                        if is_mig and (pass_idx > 1 or dc in used_mig_dcs):
                            continue
                        rank = len(created_ids)
                        body = {
                            "name": f"faber-cluster-het-{run_id}-n{rank}",
                            "cloud": "SECURE",
                            "image": args.image,
                            "disk": 20,
                            "globalNetworking": True,
                            "dataCenterIds": [dc],
                            "gpu": {"id": gpu_id, "count": gpu_count},
                        }
                        try:
                            pod = api_req(api_base, key, "POST", "/v2/pods", body, timeout=45)
                            pid = pod["id"]
                            created_ids.append(pid)
                            all_created_ids.append(pid)
                            c = float(pod.get("cost") or slot_cost)
                            running_cost_hr += c
                            if is_mig:
                                used_mig_dcs.add(dc)
                            created_meta.append({"id": pid, "sku": gpu_id, "gpus": gpu_count, "dc": pod.get("dataCenterId"), "cost": c})
                            print(f"[provision-het] p{pass_idx} created rank={rank} sku={gpu_id} dc={pod.get('dataCenterId')} cost={c}/hr (total=${running_cost_hr:.2f}/hr)", flush=True)
                        except Exception as exc:
                            exhausted_slots.add((dc, gpu_id))
                            print(f"[provision-het] p{pass_idx} skip sku={gpu_id} dc={dc}: {str(exc)[:140]}", flush=True)
                            continue
            else:
                for gpu_id, gpu_count, gn_dcs, unit_price in het_cands:
                    filtered_dcs = [dc for dc in gn_dcs if dc not in excluded]
                    if not filtered_dcs:
                        continue
                    while len(created_ids) < target_alloc and (running_cost_hr + unit_price * gpu_count) <= args.max_cost_hr:
                        rank = len(created_ids)
                        body = {
                            "name": f"faber-cluster-het-{run_id}-n{rank}",
                            "cloud": "SECURE",
                            "image": args.image,
                            "disk": 20,
                            "globalNetworking": True,
                            "dataCenterIds": filtered_dcs,
                            "gpu": {"id": gpu_id, "count": gpu_count},
                        }
                        try:
                            pod = api_req(api_base, key, "POST", "/v2/pods", body, timeout=45)
                            pid = pod["id"]
                            created_ids.append(pid)
                            all_created_ids.append(pid)
                            c = float(pod.get("cost") or unit_price * gpu_count)
                            running_cost_hr += c
                            created_meta.append({"id": pid, "sku": gpu_id, "gpus": gpu_count, "dc": pod.get("dataCenterId"), "cost": c})
                            print(f"[provision-het] created rank={rank} sku={gpu_id} dc={pod.get('dataCenterId')} cost={c}/hr (total=${running_cost_hr:.2f}/hr)", flush=True)
                        except Exception:
                            break
                    if len(created_ids) >= target_alloc:
                        break
            if len(created_ids) >= args.pods:
                chosen_gpu_count = target_g

        if len(created_ids) < args.pods:
            raise RuntimeError(f"unable to allocate {args.pods} pods under ${args.max_cost_hr:.2f}/hr (got {len(created_ids)})")

        # 2. Boot all pods in parallel
        print(f"[boot] waiting for {len(created_ids)} pods RUNNING + exec ready...", flush=True)
        boot_deadline = min(hard_deadline, time.monotonic() + 150.0)

        def boot_one(rank_pid: tuple[int, str]) -> tuple[int, dict | None]:
            rank, pid = rank_pid
            try:
                info = wait_running(api_base, key, pid, boot_deadline)
                wait_exec_ready(api_base, key, pid, boot_deadline)
                print(f"[boot] rank={rank} dc={info.get('dataCenterId')} cost={info.get('cost')} READY ({time.monotonic() - t0:.1f}s)", flush=True)
                return rank, info
            except Exception as exc:
                print(f"[boot] rank={rank} FAILED ({exc}); dropping pod", flush=True)
                delete_pod(api_base, key, pid)
                return rank, None

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, len(created_ids))) as pool:
            boot_results = list(pool.map(boot_one, enumerate(created_ids)))

        ok_boot_idxs = [rank for rank, info in boot_results if info is not None]
        if len(ok_boot_idxs) < args.pods:
            raise RuntimeError(f"only {len(ok_boot_idxs)}/{args.pods} pods booted in time")
        created_ids = [created_ids[i] for i in ok_boot_idxs]
        pods_info = [info for _, info in boot_results if info is not None]
        if created_meta:
            created_meta = [created_meta[i] for i in ok_boot_idxs]

        # Probe GPUs across all pods
        def probe_one(rank_pid: tuple[int, str]) -> str:
            rank, pid = rank_pid
            res = exec_short(api_base, key, pid, ["sh", "-c", "nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader"], timeout_s=15)
            out = (res.get("stdout") or "").strip()
            print(f"[gpu rank={rank}] {out.replace(chr(10), ' | ')}", flush=True)
            return out

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, len(created_ids))) as pool:
            list(pool.map(probe_one, enumerate(created_ids)))

        # 2b. 2-second all-pairs overlay TCP mesh probe & clique pruner
        pod_ips = [((p.get("globalNetworking") or {}).get("ip")) or "" for p in pods_info]
        if any(not ip for ip in pod_ips) and args.dns_suffix:
            for idx, pid in enumerate(created_ids):
                if not pod_ips[idx]:
                    probe_peer = created_ids[(idx + 1) % len(created_ids)]
                    dns_res = exec_short(
                        api_base,
                        key,
                        probe_peer,
                        ["python3", "-c", f"import socket; print(socket.gethostbyname('{pid}.{args.dns_suffix}'))"],
                        timeout_s=15,
                    )
                    pod_ips[idx] = (dns_res.get("stdout") or "").strip().splitlines()[0]

        mesh_listen = (
            "#!/bin/sh\n"
            "python3 -c \"import socket,time\n"
            "s=socket.socket(); s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1); s.bind(('0.0.0.0',29599)); s.listen(128); s.settimeout(20)\n"
            "end=time.time()+20\n"
            "while time.time()<end:\n"
            "  try:\n"
            "    c,_=s.accept(); c.sendall(b'OK'); c.close()\n"
            "  except Exception: pass\n"
            "s.close()\"\n"
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, len(created_ids))) as pool:
            list(pool.map(lambda pid: start_bg(api_base, key, pid, "mesh_srv", mesh_listen), created_ids))
        time.sleep(1.2)
        targets_json = json.dumps(pod_ips)

        def probe_mesh_from(rank_pid: tuple[int, str]) -> tuple[int, list[str]]:
            rank, pid = rank_pid
            code = (
                f"import concurrent.futures,json,socket,time; ips=json.loads('{targets_json}')\n"
                "def one(j):\n"
                f"  if j=={rank}: return 'self'\n"
                "  t=time.monotonic()\n"
                "  try:\n"
                "    s=socket.create_connection((ips[j],29599),timeout=4.0); b=s.recv(4); s.close()\n"
                "    return f'{(time.monotonic()-t)*1000:.1f}ms' if b==b'OK' else f'BAD({b!r})'\n"
                "  except Exception as e:\n"
                "    return f'FAIL({type(e).__name__})'\n"
                "with concurrent.futures.ThreadPoolExecutor(max_workers=len(ips)) as ex:\n"
                "  print(json.dumps(list(ex.map(one, range(len(ips))))))"
            )
            res = exec_short(api_base, key, pid, ["python3", "-c", code], timeout_s=20)
            try:
                return rank, json.loads((res.get("stdout") or "[]").strip())
            except Exception:
                return rank, [f"ERR({res})"]

        mesh_rows: dict[int, list[str]] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, len(created_ids))) as pool:
            for rank, row in sorted(pool.map(probe_mesh_from, enumerate(created_ids))):
                mesh_rows[rank] = row
                print(f"[mesh] from rank={rank} ({pods_info[rank].get('dataCenterId')}): {row}", flush=True)

        active_idxs = list(range(len(created_ids)))

        def pair_ok(i: int, j: int) -> bool:
            if i == j:
                return True
            ri = mesh_rows.get(i, [])
            rj = mesh_rows.get(j, [])
            ci = ri[j] if j < len(ri) else "ERR"
            cj = rj[i] if i < len(rj) else "ERR"
            return not ci.startswith(("FAIL", "BAD", "ERR")) and not cj.startswith(("FAIL", "BAD", "ERR"))

        while True:
            bad_counts = {i: sum(1 for j in active_idxs if j != i and not pair_ok(i, j)) for i in active_idxs}
            if max(bad_counts.values(), default=0) == 0:
                break
            victim = max(active_idxs, key=lambda i: (bad_counts[i], float(pods_info[i].get("cost") or 0.0)))
            print(f"[mesh] pruning pod idx={victim} (dc={pods_info[victim].get('dataCenterId')}, bad_links={bad_counts[victim]})", flush=True)
            active_idxs.remove(victim)

        if len(active_idxs) > args.pods:
            active_idxs.sort(key=lambda i: (float(pods_info[i].get("cost") or 0.0), i))
            active_idxs = sorted(active_idxs[: args.pods])

        def median_rtt(idx: int) -> float:
            vals = [
                float(mesh_rows[idx][j][:-2])
                for j in active_idxs
                if j != idx and j < len(mesh_rows.get(idx, [])) and mesh_rows[idx][j].endswith("ms")
            ]
            vals.sort()
            return vals[len(vals) // 2] if vals else 9999.0

        active_idxs.sort(key=lambda i: (median_rtt(i), i))
        dropped_ids = [created_ids[i] for i in range(len(created_ids)) if i not in active_idxs]
        if dropped_ids:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(dropped_ids)) as pool:
                list(pool.map(lambda pid: delete_pod(api_base, key, pid), dropped_ids))
        created_ids = [created_ids[i] for i in active_idxs]
        pods_info = [pods_info[i] for i in active_idxs]
        pod_ips = [pod_ips[i] for i in active_idxs]
        if created_meta:
            created_meta = [created_meta[i] for i in active_idxs]

        if len(created_ids) < args.pods:
            raise RuntimeError(f"full-mesh clique only has {len(created_ids)}/{args.pods} pods")
        pod0_id = created_ids[0]
        pod0_gn_ip = pod_ips[0]
        print(
            f"[mesh] VERIFIED 100% FULL MESH across {len(created_ids)} pods "
            f"(coordinator dc={pods_info[0].get('dataCenterId')}, rate=${sum(float(p.get('cost') or 0) for p in pods_info):.2f}/hr)",
            flush=True,
        )

        # 3. Install faber-edge on all pods in parallel (+ proof & gradus on Pod 0)
        tarball_name = faber_url.rsplit("/", 1)[-1]
        install_common = f"""#!/bin/sh
set -eu
mkdir -p /tmp/faber-bin /tmp/work
cd /tmp/faber-bin
curl -fsSL "{faber_url}" -o "{tarball_name}"
curl -fsSL "{faber_sha_url}" -o "{tarball_name}.sha256"
sha256sum -c "{tarball_name}.sha256"
tar -xzf "{tarball_name}"
FABER_BIN=$(find /tmp/faber-bin -maxdepth 3 -type f -name faber | head -n 1)
ln -sf "$FABER_BIN" /usr/local/bin/faber
faber --version
"""
        install_pod0 = install_common + """
cd /tmp/work
git clone --depth 1 https://github.com/faberlang/proof.git
git clone --depth 1 https://github.com/faberlang/gradus.git
git -C /tmp/work/proof rev-parse --short HEAD
"""
        print(f"[setup] installing faber binary on all {len(created_ids)} pods...", flush=True)

        def setup_one(rank_pid: tuple[int, str]) -> None:
            rank, pid = rank_pid
            start_bg(api_base, key, pid, "setup", install_pod0 if rank == 0 else install_common)
            rc, out, err = poll_bg(api_base, key, pid, "setup", hard_deadline)
            print(f"[setup rank={rank}] rc={rc} | {' ; '.join(out.strip().splitlines())}", flush=True)
            if rc != 0:
                raise RuntimeError(f"setup failed on rank={rank}:\n{err}")

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, len(created_ids))) as pool:
            list(pool.map(setup_one, enumerate(created_ids)))

        # 4. Distribute ephemeral 256-bit bootstrap token (mode 0600, never logged)
        token = secrets.token_hex(32)
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, len(created_ids))) as pool:
            list(pool.map(lambda pid: write_secret_file(api_base, key, pid, "/tmp/cluster.token", token + "\n"), created_ids))
        del token

        # 5. Execute unchanged proof multi-GPU workloads
        num_nodes = len(created_ids)
        topo_label = (
            "+".join(str(m["gpus"]) for m in created_meta) + f"={sum(m['gpus'] for m in created_meta)}gpu"
            if pod_gpu_counts
            else f"{num_nodes}x{chosen_gpu_count}"
        )
        workloads = [
            (
                "nvlink-stencil-smoke",
                "faber run --device cuda --cluster env --token-file /tmp/cluster.token "
                "--join-timeout-ms 120000 --stats-file /tmp/stats_nvlink.json "
                "/tmp/work/proof/simulations/nvlink-stencil/smoke",
                "/tmp/stats_nvlink.json",
                "nvlink-stencil,seam-checks,21,mismatches,0,max-err,0.0",
            ),
            (
                "exl3-trellis-slab",
                "faber run --device cuda --cluster env --token-file /tmp/cluster.token "
                "--join-timeout-ms 120000 --library-home /tmp/work --stats-file /tmp/stats_exl3.json "
                "/tmp/work/proof/inference/exl3-trellis-slab/main.fab -- 1 1024 1",
                "/tmp/stats_exl3.json",
                "mismatches 0",
            ),
            (
                "fusion-containment-smoke",
                "faber run --device cuda --cluster env --token-file /tmp/cluster.token "
                "--join-timeout-ms 120000 --stats-file /tmp/stats_fusion_smoke.json "
                "/tmp/work/proof/simulations/fusion-containment/smoke",
                "/tmp/stats_fusion_smoke.json",
                "fusion_smoke,pop,256,census,252,2,1,1,0,steps,8183,e_ok,1",
            ),
            (
                "fusion-containment-4096",
                "faber run --device cuda --cluster env --token-file /tmp/cluster.token "
                "--join-timeout-ms 120000 --stats-file /tmp/stats_fusion_4096.json "
                "/tmp/work/proof/simulations/fusion-containment -- 4096 16 2 1 150 0",
                "/tmp/stats_fusion_4096.json",
                "seam_checks,16,mismatches,0",
            ),
        ]

        results = {}
        for idx, (name, run_cmd, stats_path, expected_substr) in enumerate(workloads):
            port = 29510 + idx
            print(f"\n[run] === Workload {idx + 1}/{len(workloads)}: {name} ({topo_label}, port {port}) ===", flush=True)
            worker_script = (
                "#!/bin/sh\nset -eu\n"
                f"exec faber worker --join {pod0_gn_ip}:{port} --device cuda --bind 0.0.0.0:0 "
                "--token-file /tmp/cluster.token --join-timeout-ms 120000\n"
            )
            coord_script = (
                "#!/bin/sh\nset -eu\n"
                f"export MASTER_ADDR={pod0_gn_ip}\n"
                f"export MASTER_PORT={port}\n"
                "export NODE_RANK=0\n"
                f"export NUM_NODES={num_nodes}\n"
                f"exec {run_cmd}\n"
            )
            w_t0 = time.monotonic()
            start_bg(api_base, key, pod0_id, f"coord_{idx}", coord_script)
            time.sleep(1.5)
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, max(1, num_nodes - 1))) as pool:
                list(pool.map(lambda pid: start_bg(api_base, key, pid, f"worker_{idx}", worker_script), created_ids[1:]))

            c_rc, c_out, c_err = poll_bg(api_base, key, pod0_id, f"coord_{idx}", hard_deadline)
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, max(1, num_nodes - 1))) as pool:
                w_results = list(pool.map(lambda pid: poll_bg(api_base, key, pid, f"worker_{idx}", hard_deadline), created_ids[1:]))
            elapsed = time.monotonic() - w_t0

            w_rcs = [r[0] for r in w_results]
            stats_res = exec_short(api_base, key, pod0_id, ["sh", "-c", f"cat {stats_path} 2>/dev/null || true"], timeout_s=15)
            stats_raw = stats_res.get("stdout") or ""
            stats_json = json.loads(stats_raw) if stats_raw.strip() else None

            parity_ok = expected_substr in c_out
            eof_noise = sum(
                1 for text in ([c_err] + [r[2] for r in w_results]) if "UnexpectedEof" in text or "worker channel ended" in text
            )
            print(f"[run] {name}: coord_rc={c_rc} worker_rcs={w_rcs} parity_ok={parity_ok} eof_noise={eof_noise} elapsed={elapsed:.1f}s", flush=True)
            if stats_json:
                (out_dir / f"stats_{name}.json").write_text(json.dumps(stats_json, indent=2) + "\n", encoding="utf-8")

            results[name] = {
                "coord_rc": c_rc,
                "worker_rcs": w_rcs,
                "parity_ok": parity_ok,
                "eof_noise": eof_noise,
                "elapsed_s": round(elapsed, 2),
                "stdout": c_out,
                "coord_stderr": c_err,
                "stats": stats_json,
            }
            total_elapsed_so_far = time.monotonic() - t0
            total_rate_hr_so_far = sum(float(p.get("cost") or 0.0) for p in pods_info)
            nodes_public = [
                {
                    "node": f"pod-{i}",
                    "sku": m["sku"],
                    "gpus": m["gpus"],
                    "region": m["dc"],
                    "rate_usd_per_hr": m["cost"],
                }
                for i, m in enumerate(created_meta)
            ]
            (out_dir / "summary.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "run_id": run_id,
                        "topology": topo_label,
                        "nodes": nodes_public,
                        "total_rate_usd_per_hr": round(total_rate_hr_so_far, 4),
                        "total_elapsed_s": round(total_elapsed_so_far, 2),
                        "estimated_cost_usd": round(total_rate_hr_so_far * (total_elapsed_so_far / 3600.0), 4),
                        "results": results,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

        all_ok = all(r["coord_rc"] == 0 and all(rc == 0 for rc in r["worker_rcs"]) and r["parity_ok"] for r in results.values())
        print(f"\n[summary] topology={topo_label} all_ok={all_ok} out_dir={out_dir}", flush=True)
        return 0 if all_ok else 1

    finally:
        if all_created_ids:
            teardown_all(api_base, key, all_created_ids)


if __name__ == "__main__":
    raise SystemExit(main())
