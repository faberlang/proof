#!/usr/bin/env python3
"""Generalized N-pod x G-GPU cloud cluster smoke launcher for faber-edge.

Supports:
  - Homogeneous multi-pod clusters (--pods N --gpus-per-pod G [--spare S] [--same-dc])
  - Heterogeneous worldwide clusters (--heterogeneous-only --one-per-sku-dc [--spare S])
  - Asymmetric mixed-width bags of pods (--pod-gpu-counts 3,2,1,1,1)

Safety & verification features:
  - Requires finite positive --max-cost-hr and --deadline-min limits.
  - Uses an explicit HTTPS-only transport (http.client.HTTPSConnection) that enforces
    the absolute wall-clock deadline across connects, redirects, and single-recv body reads,
    and rejects cross-origin or non-HTTPS redirects before following them.
  - Enforces a single live-pod hourly spend ledger using provider-confirmed finite rates
    (rechecked on boot metadata) and treats unresolved creates, missing/over-cap rates, or
    cleanup failures as fatal across all allocation branches.
  - Always attempts direct DELETE on all known pod IDs even when inventory queries fail,
    validates every inventory row inside guarded teardown, and returns exit code 3 whenever
    deletion or a lost-create outcome cannot be confirmed.
  - Verifies the exact archive SHA-256 digest fetched once from the .sha256 sidecar and
    uses HTTPS-only curl downloads on pods before extraction.
  - Runs a 2-second M x M overlay TCP mesh probe and finds an exact N-pod full-mesh clique
    (cheapest valid clique) before electing the lowest-median-RTT pod as NODE_RANK=0.

Configuration (CLI flags or environment variables):
  CLUSTER_API_BASE / --api-base        HTTPS cloud pod v2 REST API base URL (required)
  CLUSTER_API_KEY  / --api-key-file    Bearer API key or path to key file (required)
  CLUSTER_IMAGE    / --image           CUDA container image with Python 3 & git (required)
  CLUSTER_DNS_SUFFIX / --dns-suffix    Optional internal DNS suffix fallback
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import http.client
import ipaddress
import json
import math
import os
import pathlib
import re
import secrets
import shlex
import socket
import ssl
import statistics
import sys
import threading
import time
import urllib.parse

DEFAULT_FABER_URL = (
    "https://github.com/faberlang/releases/releases/download/"
    "faber-edge/faber-v1.34.0-x86_64-unknown-linux-gnu.tar.gz"
)
POD_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
DNS_SUFFIX_RE = re.compile(r"^[A-Za-z0-9.-]+$")
JOB_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")
SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
TARBALL_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
DEFINITE_REJECT_STATUSES = frozenset({400, 401, 403, 404, 409, 422})
RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})
REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})


class FatalProvisioningError(RuntimeError):
    """Unrecoverable provisioning/spend/cleanup failure that must never be swallowed by candidate loops."""


class APIHTTPError(RuntimeError):
    """Structured HTTP error preserving the exact numeric status code."""

    def __init__(self, status: int, method: str, path: str, body: str) -> None:
        self.status = status
        self.method = method
        self.path = path
        self.body = body
        super().__init__(f"HTTP {status} {method} {path}: {body}")


def validate_https_url(raw_url: str, label: str = "URL") -> tuple[str, tuple[str, str, int]]:
    parsed = urllib.parse.urlsplit(raw_url.strip())
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        raise ValueError(f"{label} must use https:// with a valid hostname")
    port = parsed.port or 443
    origin = ("https", parsed.hostname.lower(), port)
    return raw_url.strip().rstrip("/"), origin


def validate_ip_address(raw_ip: str) -> str:
    cleaned = raw_ip.strip()
    if not cleaned:
        raise ValueError("empty IP address")
    ipaddress.ip_address(cleaned)
    return cleaned


def validate_pod_id(pod_id: object) -> str:
    if not isinstance(pod_id, str) or not POD_ID_RE.fullmatch(pod_id):
        raise ValueError(f"invalid pod id: {pod_id!r}")
    return pod_id


def validate_dns_suffix(dns_suffix: str) -> str:
    cleaned = dns_suffix.strip().lstrip(".")
    if cleaned and not DNS_SUFFIX_RE.fullmatch(cleaned):
        raise ValueError(f"invalid dns suffix: {dns_suffix!r}")
    return cleaned


def parse_confirmed_rate(raw_cost: object, label: str = "pod cost") -> float:
    if raw_cost is None or isinstance(raw_cost, bool):
        raise ValueError(f"missing provider-confirmed {label}")
    try:
        val = float(raw_cost)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid provider-confirmed {label}: {raw_cost!r}") from exc
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"non-finite or negative provider-confirmed {label}: {raw_cost!r}")
    return val


def validate_cli_args(args: argparse.Namespace) -> list[int]:
    if args.pods < 2 and not args.pod_gpu_counts:
        raise ValueError("--pods must be >= 2")
    if args.spare < 0:
        raise ValueError("--spare must be >= 0")
    if not math.isfinite(args.max_cost_hr) or args.max_cost_hr <= 0:
        raise ValueError("--max-cost-hr must be a finite number > 0")
    if not math.isfinite(args.deadline_min) or args.deadline_min <= 0:
        raise ValueError("--deadline-min must be a finite number > 0")
    pod_gpu_counts = [int(x) for x in args.pod_gpu_counts.split(",") if x.strip()] if args.pod_gpu_counts else []
    if pod_gpu_counts:
        if len(pod_gpu_counts) < 2 or any(g <= 0 for g in pod_gpu_counts):
            raise ValueError("--pod-gpu-counts must list at least two positive integers")
        if args.spare > 0:
            raise ValueError("--spare cannot be combined with --pod-gpu-counts")
        if args.same_dc:
            raise ValueError("--same-dc cannot be combined with --pod-gpu-counts")
        if args.heterogeneous_only or args.allow_heterogeneous:
            raise ValueError("--heterogeneous-only/--allow-heterogeneous cannot be combined with --pod-gpu-counts")
    if args.same_dc and (args.heterogeneous_only or args.allow_heterogeneous):
        raise ValueError("--same-dc cannot be combined with --heterogeneous-only or --allow-heterogeneous")
    return pod_gpu_counts


def remaining_time(deadline: float | None) -> float:
    if deadline is None:
        return 3600.0
    rem = deadline - time.monotonic()
    if rem <= 0:
        raise TimeoutError("hard deadline reached")
    return rem


def bounded_sleep(seconds: float, deadline: float | None) -> None:
    if deadline is None:
        time.sleep(seconds)
        return
    rem = remaining_time(deadline)
    if rem <= seconds:
        raise TimeoutError("hard deadline reached")
    time.sleep(seconds)


def _set_conn_timeout(conn, timeout_s: float) -> None:
    sock = getattr(conn, "sock", None)
    if sock is not None and hasattr(sock, "settimeout"):
        sock.settimeout(max(0.05, timeout_s))


def read_http_body_bounded(resp, conn, deadline: float | None, max_bytes: int = 8 * 1024 * 1024) -> bytes:
    """Read an HTTPResponse body using single-recv read1() calls bounded by an absolute wall deadline."""
    chunks: list[bytes] = []
    total = 0
    while True:
        rem = remaining_time(deadline)
        _set_conn_timeout(conn, min(rem, 1.0))
        try:
            chunk = resp.read1(16384) if hasattr(resp, "read1") else resp.read(16384)
        except TimeoutError:
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("hard deadline reached during HTTP body read")
            continue
        except OSError as exc:
            if "timed out" in str(exc).lower():
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError("hard deadline reached during HTTP body read") from exc
                continue
            raise
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
        if total > max_bytes:
            raise RuntimeError(f"HTTP response exceeded {max_bytes} bytes")
    return b"".join(chunks)


def _execute_https_hop(
    parsed: urllib.parse.SplitResult,
    port: int,
    method: str,
    target: str,
    body: bytes | None,
    headers: dict[str, str],
    req_deadline: float,
    max_bytes: int,
    connection_cls,
) -> tuple[int, str | None, bytes]:
    """Execute one HTTPS hop in a bounded worker thread so DNS, TLS, headers, and body obey req_deadline."""
    rem = remaining_time(req_deadline)
    ssl_ctx = ssl.create_default_context()
    cancelled = threading.Event()
    conn_holder: list[object] = []
    result: dict[str, object] = {}

    def _run() -> None:
        conn = None
        try:
            conn = connection_cls(parsed.hostname, port, timeout=min(rem, 15.0), context=ssl_ctx)
            conn_holder.append(conn)
            if hasattr(conn, "connect"):
                conn.connect()
            # Never transmit the request if cancelled or past deadline while resolving DNS / connecting / TLS.
            if cancelled.is_set():
                return
            remaining_time(req_deadline)
            conn.request(method, target, body=body, headers=headers)
            if cancelled.is_set():
                return
            _set_conn_timeout(conn, remaining_time(req_deadline))
            resp = conn.getresponse()
            if cancelled.is_set():
                return
            status = resp.status
            if status in REDIRECT_STATUSES:
                result["value"] = (status, resp.getheader("Location"), b"")
                return
            raw = read_http_body_bounded(resp, conn, req_deadline, max_bytes=max_bytes)
            result["value"] = (status, None, raw)
        except Exception as exc:
            result["error"] = exc
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    worker = threading.Thread(target=_run, daemon=True)
    worker.start()
    worker.join(timeout=remaining_time(req_deadline))
    if worker.is_alive():
        cancelled.set()
        # Wake any blocked socket read via non-blocking shutdown() without calling conn.close()
        # (which could block on Python's BufferedReader lock held by the worker thread).
        for conn in conn_holder:
            try:
                sock = getattr(conn, "sock", None)
                if sock is not None and hasattr(sock, "shutdown"):
                    sock.shutdown(socket.SHUT_RDWR)
            except Exception:
                pass
        raise TimeoutError("hard deadline reached during HTTPS request")
    if "error" in result:
        raise result["error"]  # type: ignore[misc]
    return result["value"]  # type: ignore[return-value]


def https_request_bounded(
    url: str,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
    expected_origin: tuple[str, str, int] | None = None,
    timeout: float = 45.0,
    deadline: float | None = None,
    max_redirects: int = 5,
    max_bytes: int = 8 * 1024 * 1024,
    connection_cls=http.client.HTTPSConnection,
) -> tuple[int, bytes]:
    """Execute an HTTPS request enforcing wall-clock deadline across DNS, connects, redirects, headers, and body reads."""
    req_deadline = time.monotonic() + timeout
    if deadline is not None:
        req_deadline = min(req_deadline, deadline)

    current_url = url
    current_method = method.upper()
    current_body = body
    current_headers = dict(headers or {})

    for _hop in range(max_redirects + 1):
        remaining_time(req_deadline)
        parsed = urllib.parse.urlsplit(current_url)
        if parsed.scheme.lower() != "https" or not parsed.hostname:
            raise RuntimeError(f"blocked non-HTTPS request URL: {current_url}")
        port = parsed.port or 443
        origin = ("https", parsed.hostname.lower(), port)
        if expected_origin is not None and origin != expected_origin:
            raise RuntimeError(f"blocked cross-origin HTTPS request to {parsed.scheme}://{parsed.netloc}")

        target = parsed.path or "/"
        if parsed.query:
            target += "?" + parsed.query

        status, location, raw = _execute_https_hop(
            parsed, port, current_method, target, current_body, current_headers, req_deadline, max_bytes, connection_cls
        )
        if status in REDIRECT_STATUSES:
            if current_method not in ("GET", "HEAD"):
                raise RuntimeError(f"refusing automatic HTTP {status} redirect for {current_method} {current_url}")
            if not location:
                raise RuntimeError(f"HTTP {status} redirect without Location header")
            next_url = urllib.parse.urljoin(current_url, location)
            next_parsed = urllib.parse.urlsplit(next_url)
            next_port = next_parsed.port or (443 if next_parsed.scheme.lower() == "https" else 80)
            if next_parsed.scheme.lower() != "https" or not next_parsed.hostname:
                raise RuntimeError(f"blocked non-HTTPS redirect hop to {next_parsed.scheme}://{next_parsed.netloc}")
            next_origin = ("https", next_parsed.hostname.lower(), next_port)
            if expected_origin is not None and next_origin != expected_origin:
                raise RuntimeError(f"blocked cross-origin redirect to {next_parsed.scheme}://{next_parsed.netloc}")
            current_url = next_url
            continue

        return status, raw

    raise RuntimeError(f"too many redirects (> {max_redirects}) for {url}")


def load_key(api_key: str, api_key_file: str) -> str:
    if api_key:
        return api_key.strip()
    env_key = os.environ.get("CLUSTER_API_KEY", "").strip()
    if env_key:
        return env_key
    if api_key_file:
        return pathlib.Path(api_key_file).expanduser().read_text(encoding="utf-8").strip()
    raise SystemExit("ERROR: provide --api-key-file or set CLUSTER_API_KEY")


def fetch_expected_sha256(sha_url: str, tarball_name: str, deadline: float | None = None) -> str:
    if not TARBALL_NAME_RE.fullmatch(tarball_name):
        raise ValueError(f"invalid tarball name: {tarball_name!r}")
    validated_url, _ = validate_https_url(sha_url, label="faber sha256 URL")
    status, raw_bytes = https_request_bounded(
        validated_url,
        method="GET",
        headers={"User-Agent": "faber-cluster-smoke/0.4"},
        expected_origin=None,  # Public unauthenticated asset; HTTPS-only enforced on every hop.
        timeout=30.0,
        deadline=deadline,
        max_bytes=256 * 1024,
    )
    if status != 200:
        raise APIHTTPError(status, "GET", validated_url, raw_bytes.decode("utf-8", errors="replace")[:300])
    raw = raw_bytes.decode("utf-8")
    matches: list[str] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if not parts or not SHA256_RE.fullmatch(parts[0]):
            continue
        if len(parts) == 1:
            matches.append(parts[0].lower())
        else:
            fname = parts[-1].lstrip("*")
            if fname == tarball_name or fname.endswith("/" + tarball_name):
                matches.append(parts[0].lower())
    if len(matches) != 1:
        raise RuntimeError(f"expected exactly 1 SHA-256 entry for {tarball_name!r}, found {len(matches)}")
    return matches[0]


def api_req(
    api_base: str,
    api_origin: tuple[str, str, int],
    key: str,
    method: str,
    path: str,
    body: dict | None = None,
    timeout: float = 45.0,
    deadline: float | None = None,
    retry: bool | None = None,
) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {
        "Authorization": f"Bearer {key}",
        "User-Agent": "faber-cluster-smoke/0.4",
    }
    if data is not None:
        headers["Content-Type"] = "application/json"
    if retry is None:
        retry = method in ("GET", "DELETE")
    max_attempts = 4 if retry else 1
    url = api_base.rstrip("/") + path
    last_exc: Exception | None = None
    for attempt in range(max_attempts):
        try:
            status, raw_bytes = https_request_bounded(
                url,
                method=method,
                headers=headers,
                body=data,
                expected_origin=api_origin,
                timeout=timeout,
                deadline=deadline,
            )
        except TimeoutError:
            raise
        except OSError as exc:
            if attempt + 1 < max_attempts:
                bounded_sleep(1.5 * (attempt + 1), deadline)
                last_exc = exc
                continue
            raise

        raw_text = raw_bytes.decode("utf-8", errors="replace")
        if 200 <= status < 300:
            return json.loads(raw_text) if raw_text.strip() else {}
        err = APIHTTPError(status, method, path, raw_text[:600])
        if status in RETRYABLE_STATUSES and attempt + 1 < max_attempts:
            bounded_sleep(1.5 * (attempt + 1), deadline)
            last_exc = err
            continue
        raise err
    assert last_exc is not None
    raise last_exc


def list_pods(api_base: str, api_origin: tuple[str, str, int], key: str, deadline: float | None = None) -> list[dict]:
    resp = api_req(api_base, api_origin, key, "GET", "/v2/pods", deadline=deadline)
    pods = resp.get("pods")
    if not isinstance(pods, list):
        raise RuntimeError(f"unexpected /v2/pods response (missing 'pods' list): {resp!r}")
    validated: list[dict] = []
    for row in pods:
        if not isinstance(row, dict):
            raise RuntimeError(f"malformed /v2/pods row (expected dict): {row!r}")
        validate_pod_id(row.get("id"))
        name = row.get("name")
        if name is not None and not isinstance(name, str):
            raise ValueError(f"malformed /v2/pods row name (expected str or None): {name!r}")
        validated.append(row)
    return validated


def reconcile_run_pods(
    api_base: str,
    api_origin: tuple[str, str, int],
    key: str,
    run_id: str,
    all_created_ids: list[str],
    live_pod_rates: dict[str, float],
    deadline: float | None = None,
) -> list[dict]:
    """Discover any pods belonging to run_id (including after a lost create response)."""
    found: list[dict] = []
    for pod in list_pods(api_base, api_origin, key, deadline=deadline):
        if run_id in (pod.get("name") or ""):
            pid = validate_pod_id(pod["id"])
            found.append(pod)
            if pid not in all_created_ids:
                all_created_ids.append(pid)
            if pid not in live_pod_rates:
                try:
                    live_pod_rates[pid] = parse_confirmed_rate(pod.get("cost"))
                except ValueError:
                    live_pod_rates[pid] = 0.0
    return found


def delete_pod(api_base: str, api_origin: tuple[str, str, int], key: str, pod_id: str, deadline: float | None = None) -> bool:
    try:
        api_req(api_base, api_origin, key, "DELETE", f"/v2/pods/{validate_pod_id(pod_id)}", deadline=deadline)
        return True
    except APIHTTPError as exc:
        if exc.status == 404:
            return True
        print(f"[teardown] DELETE /v2/pods/{pod_id}: {exc}", flush=True)
        return False
    except Exception as exc:
        print(f"[teardown] DELETE /v2/pods/{pod_id}: {exc}", flush=True)
        return False


def teardown_all(
    api_base: str,
    api_origin: tuple[str, str, int],
    key: str,
    pod_ids: list[str],
    live_pod_rates: dict[str, float] | None = None,
    run_id: str | None = None,
    uncertain_create_names: set[str] | None = None,
    cleanup_budget_s: float = 120.0,
) -> tuple[bool, list[str]]:
    cleanup_deadline = time.monotonic() + cleanup_budget_s
    target_set = set(pod_ids)
    unresolved = set(uncertain_create_names or ())

    if not target_set and not unresolved:
        return True, []

    # Always attempt direct DELETE on known IDs immediately, even if inventory queries fail.
    if target_set:
        print(f"[teardown] deleting {len(target_set)} known pod(s)...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, len(target_set))) as pool:
            list(pool.map(lambda pid: delete_pod(api_base, api_origin, key, pid, deadline=cleanup_deadline), sorted(target_set)))

    inventory_confirmed = False
    observed_unresolved: set[str] = set()

    while time.monotonic() < cleanup_deadline:
        try:
            remaining = list_pods(api_base, api_origin, key, deadline=cleanup_deadline)
            inventory_confirmed = True
        except Exception as exc:
            print(f"[teardown] inventory query failed: {exc}", flush=True)
            if target_set:
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, len(target_set))) as pool:
                    list(pool.map(lambda pid: delete_pod(api_base, api_origin, key, pid, deadline=cleanup_deadline), sorted(target_set)))
            time.sleep(min(3.0, max(0.05, cleanup_deadline - time.monotonic())))
            continue

        for p in remaining:
            pname = p.get("name") or ""
            if (run_id is not None and run_id in pname) or pname in unresolved:
                target_set.add(p["id"])
                if pname in unresolved:
                    observed_unresolved.add(pname)

        rem_ids = sorted(
            p["id"]
            for p in remaining
            if p["id"] in target_set
            or (run_id is not None and run_id in (p.get("name") or ""))
            or (p.get("name") or "") in unresolved
        )
        if live_pod_rates is not None:
            for gone in list(live_pod_rates):
                if gone in target_set and gone not in rem_ids:
                    live_pod_rates.pop(gone, None)

        if not rem_ids:
            # Any unresolved pod that was actually observed and is now absent is confirmed deleted.
            unresolved -= observed_unresolved
            if uncertain_create_names is not None:
                uncertain_create_names.difference_update(observed_unresolved)
            if not unresolved:
                print("[teardown] CONFIRMED: all target pods deleted", flush=True)
                return True, []
            # Unobserved lost create: keep polling across the full cleanup budget so any
            # late-materializing pod is caught and deleted; fail closed if still unobserved at deadline.
            time.sleep(min(3.0, max(0.05, cleanup_deadline - time.monotonic())))
            continue

        print(f"[teardown] deleting {len(rem_ids)} remaining pod(s)...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, len(rem_ids))) as pool:
            list(pool.map(lambda pid: delete_pod(api_base, api_origin, key, pid, deadline=cleanup_deadline), rem_ids))
        time.sleep(min(3.0, max(0.05, cleanup_deadline - time.monotonic())))

    if not inventory_confirmed:
        unknown = sorted(target_set | {f"unresolved:{n}" for n in unresolved})
        print(f"[teardown] ERROR: inventory unconfirmed after cleanup budget: {unknown}", file=sys.stderr, flush=True)
        return False, unknown

    try:
        remaining = list_pods(api_base, api_origin, key, deadline=time.monotonic() + 15.0)
        final_rem = sorted(
            p["id"]
            for p in remaining
            if p["id"] in target_set
            or (run_id is not None and run_id in (p.get("name") or ""))
            or (p.get("name") or "") in unresolved
        )
    except Exception:
        final_rem = sorted(target_set)
    final_unconfirmed = sorted(set(final_rem) | {f"unresolved:{n}" for n in unresolved})
    print(f"[teardown] ERROR: pods still present or unconfirmed after cleanup budget: {final_unconfirmed}", file=sys.stderr, flush=True)
    return False, final_unconfirmed


def wait_running(api_base: str, api_origin: tuple[str, str, int], key: str, pod_id: str, deadline: float) -> dict:
    pid = validate_pod_id(pod_id)
    while True:
        remaining_time(deadline)
        pod = api_req(api_base, api_origin, key, "GET", f"/v2/pods/{pid}", deadline=deadline)
        status = pod.get("status")
        if status == "RUNNING":
            return pod
        if status in ("EXITED", "TERMINATED", "ERROR"):
            raise RuntimeError(f"pod {pid} entered terminal status {status}")
        bounded_sleep(3.0, deadline)


def exec_short(
    api_base: str,
    api_origin: tuple[str, str, int],
    key: str,
    pod_id: str,
    cmd: list[str],
    timeout_s: int = 20,
    deadline: float | None = None,
    retry: bool = False,
) -> dict:
    rem = remaining_time(deadline)
    eff_exec_s = max(1, min(int(timeout_s), 25, int(rem)))
    return api_req(
        api_base,
        api_origin,
        key,
        "POST",
        f"/v2/pods/{validate_pod_id(pod_id)}/exec",
        {"command": cmd, "timeoutSeconds": eff_exec_s},
        timeout=min(35.0, rem),
        deadline=deadline,
        retry=retry,
    )


def wait_exec_ready(api_base: str, api_origin: tuple[str, str, int], key: str, pod_id: str, deadline: float) -> None:
    while True:
        remaining_time(deadline)
        try:
            res = exec_short(api_base, api_origin, key, pod_id, ["sh", "-c", "echo ready"], timeout_s=10, deadline=deadline)
            if res.get("exitCode") == 0 and "ready" in (res.get("stdout") or ""):
                return
        except TimeoutError:
            raise
        except Exception:
            pass
        bounded_sleep(3.0, deadline)


def start_bg(
    api_base: str,
    api_origin: tuple[str, str, int],
    key: str,
    pod_id: str,
    job_name: str,
    script: str,
    deadline: float | None = None,
) -> None:
    """Idempotently start a background job once per (pod_id, job_name)."""
    if not JOB_NAME_RE.fullmatch(job_name):
        raise ValueError(f"invalid job name: {job_name!r}")
    b64 = base64.b64encode(script.encode("utf-8")).decode("ascii")
    claimed = f"/tmp/{job_name}.claimed"
    launched = f"/tmp/{job_name}.launched"
    prep_err = f"/tmp/{job_name}.prep_err"
    rc_file = f"/tmp/{job_name}.rc"
    launcher = (
        f"if (set -C; > {claimed}) 2>/dev/null; then "
        f"rm -f {rc_file} /tmp/{job_name}.out /tmp/{job_name}.err /tmp/{job_name}.sh {launched} {prep_err} "
        f"|| {{ echo rm_failed > {prep_err}; exit 1; }}; "
        f"printf '%s' {shlex.quote(b64)} | base64 -d > /tmp/{job_name}.sh "
        f"|| {{ echo decode_failed > {prep_err}; exit 1; }}; "
        f"chmod +x /tmp/{job_name}.sh "
        f"|| {{ echo chmod_failed > {prep_err}; exit 1; }}; "
        f"command -v nohup >/dev/null 2>&1 "
        f"|| {{ echo nohup_missing > {prep_err}; exit 1; }}; "
        f"nohup sh -c 'set -u; (: > {launched}) || exit 1; /tmp/{job_name}.sh > /tmp/{job_name}.out 2> /tmp/{job_name}.err; echo $? > {rc_file}' "
        f"</dev/null >/dev/null 2>&1 & "
        f"bg_pid=$!; i=0; "
        f"while [ \"$i\" -lt 40 ] && [ ! -f {launched} ] && [ ! -f {rc_file} ]; do "
        f"if ! kill -0 \"$bg_pid\" 2>/dev/null; then break; fi; "
        f"sleep 0.05; i=$((i+1)); "
        f"done; "
        f"if [ ! -f {launched} ] && [ ! -f {rc_file} ]; then echo launch_failed > {prep_err}; exit 1; fi; "
        f"elif [ -f {launched} ] || [ -f {rc_file} ]; then "
        f"exit 0; "
        f"else "
        f"exit 1; "
        f"fi"
    )
    try:
        res = exec_short(api_base, api_origin, key, pod_id, ["sh", "-c", launcher], timeout_s=15, deadline=deadline, retry=False)
    except TimeoutError:
        raise
    except Exception as exc:
        probe_cmd = (
            f"if [ -f {launched} ] || [ -f {rc_file} ]; then echo LAUNCHED; "
            f"elif [ -f {prep_err} ]; then printf 'PREP_ERR:%s\\n' \"$(cat {prep_err} 2>/dev/null || true)\"; "
            f"elif [ -f {claimed} ]; then echo CLAIMED_UNLAUNCHED; "
            f"else echo MISSING; fi"
        )
        check = exec_short(
            api_base,
            api_origin,
            key,
            pod_id,
            ["sh", "-c", probe_cmd],
            timeout_s=10,
            deadline=deadline,
            retry=True,
        )
        status = (check.get("stdout") or "").strip()
        if status == "LAUNCHED":
            return
        raise RuntimeError(f"failed to start bg job {job_name} on {pod_id} (state={status or 'UNKNOWN'}): {exc}") from exc
    if res.get("exitCode") != 0:
        raise RuntimeError(f"failed to start bg job {job_name} on {pod_id}: {res}")


def poll_bg(api_base: str, api_origin: tuple[str, str, int], key: str, pod_id: str, job_name: str, deadline: float) -> tuple[int, str, str]:
    if not JOB_NAME_RE.fullmatch(job_name):
        raise ValueError(f"invalid job name: {job_name!r}")
    while True:
        remaining_time(deadline)
        res = exec_short(
            api_base,
            api_origin,
            key,
            pod_id,
            ["sh", "-c", f"if [ -f /tmp/{job_name}.rc ]; then cat /tmp/{job_name}.rc; else echo RUNNING; fi"],
            timeout_s=10,
            deadline=deadline,
            retry=True,
        )
        out = (res.get("stdout") or "").strip()
        if out and out != "RUNNING":
            rc = int(out.splitlines()[0])
            o = exec_short(api_base, api_origin, key, pod_id, ["sh", "-c", f"cat /tmp/{job_name}.out 2>/dev/null || true"], timeout_s=15, deadline=deadline, retry=True)
            e = exec_short(api_base, api_origin, key, pod_id, ["sh", "-c", f"cat /tmp/{job_name}.err 2>/dev/null || true"], timeout_s=15, deadline=deadline, retry=True)
            return rc, o.get("stdout") or "", e.get("stdout") or ""
        bounded_sleep(3.0, deadline)


def write_secret_file(
    api_base: str,
    api_origin: tuple[str, str, int],
    key: str,
    pod_id: str,
    path: str,
    content: str,
    deadline: float | None = None,
) -> None:
    b64 = base64.b64encode(content.encode("utf-8")).decode("ascii")
    q_path = shlex.quote(path)
    cmd = f"umask 077 && rm -f {q_path} && printf '%s' {shlex.quote(b64)} | base64 -d > {q_path} && chmod 600 {q_path}"
    res = exec_short(api_base, api_origin, key, pod_id, ["sh", "-c", cmd], timeout_s=10, deadline=deadline, retry=True)
    if res.get("exitCode") != 0:
        raise RuntimeError(f"failed to write secret file on {pod_id}: exit={res.get('exitCode')}")


def select_full_mesh_clique(
    indices: list[int],
    pair_ok_fn,
    costs: dict[int, float],
    required_size: int,
    deadline: float | None = None,
) -> list[int]:
    """Find the lowest-cost exact full-mesh clique of size required_size within deadline."""
    ordered = sorted(indices, key=lambda i: (costs.get(i, 0.0), i))
    adj: dict[int, set[int]] = {
        i: {j for j in ordered if j != i and pair_ok_fn(i, j)}
        for i in ordered
    }

    best_exact: list[int] | None = None
    best_exact_cost = float("inf")
    best_any: list[int] = []
    steps = 0

    def search(chosen: list[int], chosen_cost: float, candidates: list[int]) -> None:
        nonlocal best_exact, best_exact_cost, best_any, steps
        steps += 1
        if (steps & 255) == 0:
            remaining_time(deadline)
        if len(chosen) > len(best_any):
            best_any = list(chosen)
        if len(chosen) == required_size:
            if chosen_cost < best_exact_cost:
                best_exact = list(chosen)
                best_exact_cost = chosen_cost
            return
        if len(chosen) + len(candidates) < required_size:
            if best_exact is not None or len(chosen) + len(candidates) <= len(best_any):
                return
        if chosen_cost >= best_exact_cost:
            return
        for pos, node in enumerate(candidates):
            next_cost = chosen_cost + costs.get(node, 0.0)
            if next_cost >= best_exact_cost:
                continue
            rem = [c for c in candidates[pos + 1 :] if c in adj[node]]
            chosen.append(node)
            search(chosen, next_cost, rem)
            chosen.pop()

    remaining_time(deadline)
    search([], 0.0, ordered)
    return sorted(best_exact) if best_exact is not None else sorted(best_any)


def median_rtt(idx: int, active_idxs: list[int], rtt_matrix) -> float:
    """Compute true median peer RTT (ms) for node idx across active_idxs using statistics.median."""
    row = rtt_matrix.get(idx, []) if isinstance(rtt_matrix, dict) else (rtt_matrix[idx] if idx < len(rtt_matrix) else [])
    vals: list[float] = []
    for j in active_idxs:
        if j == idx or j >= len(row):
            continue
        cell = row[j]
        if isinstance(cell, (int, float)) and not isinstance(cell, bool):
            val = float(cell)
            if math.isfinite(val):
                vals.append(val)
        elif isinstance(cell, str) and cell.endswith("ms"):
            try:
                val = float(cell[:-2])
            except ValueError:
                continue
            if math.isfinite(val):
                vals.append(val)
    return float(statistics.median(vals)) if vals else 9999.0


def rank_active_by_median_rtt(active_idxs: list[int], rtt_matrix) -> list[int]:
    """Order active_idxs by ascending true median peer RTT (breaking ties by node index)."""
    return sorted(active_idxs, key=lambda i: (median_rtt(i, active_idxs, rtt_matrix), i))


def elect_coordinator_index(active_idxs: list[int], rtt_matrix) -> int:
    """Elect the active node with the lowest true median peer RTT."""
    if not active_idxs:
        raise ValueError("active_idxs must be non-empty")
    return rank_active_by_median_rtt(active_idxs, rtt_matrix)[0]


def derive_topology_label(created_meta: list[dict]) -> str:
    counts = [int(m["gpus"]) for m in created_meta]
    if not counts:
        return "0x0"
    if len(set(counts)) == 1:
        return f"{len(counts)}x{counts[0]}"
    return "+".join(str(c) for c in counts) + f"={sum(counts)}gpu"


def discover_live_candidates(
    api_base: str,
    api_origin: tuple[str, str, int],
    key: str,
    pod_count: int,
    gpus_per_pod_list: list[int],
    max_cost_hr: float,
    preferred_skus: list[str] | None,
    allow_b200_b300: bool = False,
    deadline: float | None = None,
) -> list[tuple[str, int, list[str], float]]:
    dcs_gn = {
        d["id"]: d["globalNetwork"]
        for d in api_req(api_base, api_origin, key, "GET", "/v2/catalog/datacenters", deadline=deadline)["dataCenters"]
    }
    out: list[tuple[str, int, list[str], float]] = []
    for gpu_count in gpus_per_pod_list:
        res = api_req(
            api_base,
            api_origin,
            key,
            "GET",
            f"/v2/catalog/gpus?include=AVAILABILITY&product=POD&cloud=SECURE&count={gpu_count}",
            deadline=deadline,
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
            if price is None:
                continue
            try:
                fprice = parse_confirmed_rate(price, label="catalog price")
            except ValueError:
                continue
            if fprice <= 0 or fprice * gpu_count * pod_count > max_cost_hr:
                continue
            gn_dcs = [d["id"] for d in (g.get("dataCenters") or []) if dcs_gn.get(d["id"])]
            if gn_dcs:
                out.append((g["id"], gpu_count, gn_dcs, fprice))
    return out


def create_pod_checked(
    api_base: str,
    api_origin: tuple[str, str, int],
    key: str,
    body: dict,
    est_cost_hr: float,
    max_cost_hr: float,
    run_id: str,
    all_created_ids: list[str],
    live_pod_rates: dict[str, float],
    uncertain_create_names: set[str],
    deadline: float,
) -> tuple[dict, float]:
    """Create one pod while strictly enforcing deadline, confirmed finite rates, and orphan cleanup."""
    remaining_time(deadline)
    if sum(live_pod_rates.values()) + est_cost_hr > max_cost_hr + 1e-6:
        raise RuntimeError(f"hourly spend cap ${max_cost_hr:.2f}/hr would be exceeded")

    pod_name = body["name"]
    uncertain_create_names.add(pod_name)

    def handle_uncertain_create(cause: Exception) -> None:
        try:
            reconciled = reconcile_run_pods(api_base, api_origin, key, run_id, all_created_ids, live_pod_rates, deadline=deadline)
            orphan_ids = [p["id"] for p in reconciled if p.get("name") == pod_name]
            if orphan_ids:
                ok, rem = teardown_all(api_base, api_origin, key, orphan_ids, live_pod_rates=live_pod_rates)
                if not ok:
                    raise FatalProvisioningError(f"failed to delete reconciled orphan pod(s): {rem}") from cause
                uncertain_create_names.discard(pod_name)
                raise FatalProvisioningError(f"reconciled and deleted orphan pod {pod_name}; stopping allocation: {cause}") from cause
        except FatalProvisioningError:
            raise
        except Exception as rec_exc:
            raise FatalProvisioningError(f"unable to reconcile uncertain pod create {pod_name}: {rec_exc}") from cause
        raise FatalProvisioningError(f"uncertain create {pod_name} remains unresolved: {cause}") from cause

    try:
        pod = api_req(api_base, api_origin, key, "POST", "/v2/pods", body, timeout=45.0, deadline=deadline, retry=False)
        if not isinstance(pod, dict):
            raise ValueError(f"non-dict pod create response: {pod!r}")
        pid = validate_pod_id(pod.get("id"))
    except APIHTTPError as exc:
        if exc.status in DEFINITE_REJECT_STATUSES:
            uncertain_create_names.discard(pod_name)
            raise
        handle_uncertain_create(exc)
    except Exception as exc:
        handle_uncertain_create(exc)

    # Record created ID before parsing rate so cleanup always sees it.
    all_created_ids.append(pid)
    uncertain_create_names.discard(pod_name)

    try:
        actual_cost = parse_confirmed_rate(pod.get("cost"))
    except ValueError:
        try:
            refreshed = api_req(api_base, api_origin, key, "GET", f"/v2/pods/{pid}", deadline=deadline)
            actual_cost = parse_confirmed_rate(refreshed.get("cost"))
            pod = refreshed
        except Exception as rate_exc:
            ok, rem = teardown_all(api_base, api_origin, key, [pid], live_pod_rates=live_pod_rates)
            if not ok:
                raise FatalProvisioningError(f"pod {pid} lacked confirmed rate and cleanup failed: {rem}") from rate_exc
            raise FatalProvisioningError(f"pod {pid} lacked provider-confirmed finite rate: {rate_exc}") from rate_exc

    live_pod_rates[pid] = actual_cost
    if sum(live_pod_rates.values()) > max_cost_hr + 1e-6:
        ok, rem = teardown_all(api_base, api_origin, key, [pid], live_pod_rates=live_pod_rates)
        if not ok:
            raise FatalProvisioningError(f"pod {pid} exceeded spend cap and cleanup failed: {rem}")
        raise FatalProvisioningError(
            f"provider-confirmed rate ${actual_cost:.2f}/hr pushed live total above ${max_cost_hr:.2f}/hr"
        )
    return pod, actual_cost


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--api-base", type=str, default=os.environ.get("CLUSTER_API_BASE", ""), help="HTTPS cloud pod v2 REST API base URL (or CLUSTER_API_BASE)")
    ap.add_argument("--api-key", type=str, default="", help="Bearer API key (prefer CLUSTER_API_KEY env var or --api-key-file)")
    ap.add_argument("--api-key-file", type=str, default="", help="Path to file containing the Bearer API key")
    ap.add_argument("--image", type=str, default=os.environ.get("CLUSTER_IMAGE", ""), help="Container image with CUDA, Python 3, curl, and git (or CLUSTER_IMAGE)")
    ap.add_argument("--dns-suffix", type=str, default=os.environ.get("CLUSTER_DNS_SUFFIX", ""), help="Optional internal DNS suffix if overlay IP is omitted in pod metadata")
    ap.add_argument("--faber-url", type=str, default=DEFAULT_FABER_URL, help="HTTPS release tarball URL for Linux faber binary (expects matching .sha256 sidecar)")
    ap.add_argument("--out-dir", type=str, default="./cluster-smoke-out", help="Directory to write JSON run summaries")
    ap.add_argument("--pods", type=int, default=2)
    ap.add_argument("--spare", type=int, default=0, help="Extra spare pods to allocate and prune down to an exact full-mesh N-pod clique")
    ap.add_argument("--gpus-per-pod", type=str, default="1", help="Comma-separated GPU-per-pod preference list, e.g. '2,1' or '1'")
    ap.add_argument("--pod-gpu-counts", type=str, default="", help="Comma-separated asymmetric per-pod GPU counts, e.g. '3,2,1,1,1'")
    ap.add_argument("--max-cost-hr", type=float, default=20.0)
    ap.add_argument("--deadline-min", type=float, default=8.0)
    ap.add_argument("--sku", action="append", default=None, help="Restrict to specific GPU SKU id(s)")
    ap.add_argument("--same-dc", action="store_true", help="Require all pods in the same datacenter (homogeneous mode only)")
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

    try:
        api_base, api_origin = validate_https_url(args.api_base, label="--api-base")
        faber_url, _ = validate_https_url(args.faber_url, label="--faber-url")
        dns_suffix = validate_dns_suffix(args.dns_suffix)
        pod_gpu_counts = validate_cli_args(args)
    except ValueError as exc:
        raise SystemExit(f"ERROR: {exc}") from exc

    tarball_name = faber_url.rsplit("/", 1)[-1]
    faber_sha_url = faber_url + ".sha256"
    out_dir = pathlib.Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    key = load_key(args.api_key, args.api_key_file)
    t0 = time.monotonic()
    hard_deadline = t0 + args.deadline_min * 60.0

    expected_sha256 = fetch_expected_sha256(faber_sha_url, tarball_name, deadline=hard_deadline)
    print(f"[preflight] pinned release digest for {tarball_name}: {expected_sha256[:16]}...", flush=True)

    existing = list_pods(api_base, api_origin, key, deadline=hard_deadline)
    if existing:
        print(f"ERROR: refusing to start with {len(existing)} existing pod(s)", file=sys.stderr)
        return 2

    if pod_gpu_counts:
        args.pods = len(pod_gpu_counts)
        target_alloc = len(pod_gpu_counts)
    else:
        target_alloc = args.pods + args.spare
    gpu_counts = [int(x) for x in args.gpus_per_pod.split(",") if x.strip()]
    candidates = (
        []
        if pod_gpu_counts
        else discover_live_candidates(
            api_base, api_origin, key, target_alloc, gpu_counts, args.max_cost_hr, args.sku, args.allow_b200_b300, deadline=hard_deadline
        )
    )

    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + secrets.token_hex(3)
    all_created_ids: list[str] = []
    live_pod_rates: dict[str, float] = {}
    uncertain_create_names: set[str] = set()
    created_ids: list[str] = []
    created_meta: list[dict] = []
    exit_code = 1

    try:
        excluded = set(args.exclude_dc or [])

        # 0. Asymmetric bag allocation (--pod-gpu-counts 3,2,1,1,1)
        if pod_gpu_counts:
            used_sku_dc: set[tuple[str, str]] = set()
            used_mig_dcs: set[str] = set()
            cand_cache: dict[int, list[tuple[float, str, str, int]]] = {}
            for req_g in sorted(pod_gpu_counts, reverse=True):
                remaining_time(hard_deadline)
                if req_g not in cand_cache:
                    raw = discover_live_candidates(
                        api_base, api_origin, key, 1, [req_g], args.max_cost_hr, args.sku, args.allow_b200_b300, deadline=hard_deadline
                    )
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
                    remaining_time(hard_deadline)
                    if (dc, gpu_id) in used_sku_dc or sum(live_pod_rates.values()) + slot_cost > args.max_cost_hr + 1e-6:
                        continue
                    is_mig = "MIG" in gpu_id
                    if is_mig and dc in used_mig_dcs:
                        continue
                    rank = len(created_ids)
                    body = {
                        "name": f"faber-cluster-asym-{run_id}-n{len(all_created_ids)}-g{gpu_count}",
                        "cloud": "SECURE",
                        "image": args.image,
                        "disk": 20,
                        "globalNetworking": True,
                        "dataCenterIds": [dc],
                        "gpu": {"id": gpu_id, "count": gpu_count},
                    }
                    try:
                        pod, actual_cost = create_pod_checked(
                            api_base, api_origin, key, body, slot_cost, args.max_cost_hr, run_id, all_created_ids, live_pod_rates, uncertain_create_names, hard_deadline
                        )
                        pid = validate_pod_id(pod["id"])
                        created_ids.append(pid)
                        used_sku_dc.add((dc, gpu_id))
                        if is_mig:
                            used_mig_dcs.add(dc)
                        created_meta.append({"id": pid, "sku": gpu_id, "gpus": gpu_count, "dc": pod.get("dataCenterId"), "cost": actual_cost})
                        print(f"[provision-asym] created rank={rank} gpus={gpu_count} sku={gpu_id} dc={pod.get('dataCenterId')} cost={actual_cost}/hr (total=${sum(live_pod_rates.values()):.2f}/hr)", flush=True)
                        allocated = True
                        break
                    except (TimeoutError, FatalProvisioningError):
                        raise
                    except Exception as exc:
                        used_sku_dc.add((dc, gpu_id))
                        print(f"[provision-asym] skip {gpu_count}x {gpu_id} dc={dc}: {str(exc)[:140]}", flush=True)
                if not allocated:
                    raise RuntimeError(f"unable to allocate {req_g}-GPU pod under ${args.max_cost_hr:.2f}/hr")

        # 1. Homogeneous allocation (honors --spare by targeting target_alloc pods)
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
            remaining_time(hard_deadline)
            unit_pod_cost = unit_price * gpu_count
            attempt_ids: list[str] = []
            attempt_meta: list[dict] = []
            ok = True
            for rank in range(target_alloc):
                remaining_time(hard_deadline)
                body = {
                    "name": f"faber-cluster-hom-{run_id}-n{len(all_created_ids)}",
                    "cloud": "SECURE",
                    "image": args.image,
                    "disk": 20,
                    "globalNetworking": True,
                    "dataCenterIds": gn_dcs,
                    "gpu": {"id": gpu_id, "count": gpu_count},
                }
                try:
                    pod, actual_cost = create_pod_checked(
                        api_base, api_origin, key, body, unit_pod_cost, args.max_cost_hr, run_id, all_created_ids, live_pod_rates, uncertain_create_names, hard_deadline
                    )
                    pid = validate_pod_id(pod["id"])
                    attempt_ids.append(pid)
                    attempt_meta.append({"id": pid, "sku": gpu_id, "gpus": gpu_count, "dc": pod.get("dataCenterId"), "cost": actual_cost})
                    created_ids.append(pid)
                    print(f"[provision] created rank={rank} dc={pod.get('dataCenterId')} cost={actual_cost}/hr (total=${sum(live_pod_rates.values()):.2f}/hr)", flush=True)
                except (TimeoutError, FatalProvisioningError):
                    raise
                except Exception as exc:
                    print(f"[provision] rank={rank} failed ({gpu_count}x {gpu_id}): {str(exc)[:200]}", flush=True)
                    ok = False
                    break
            if ok and len(attempt_ids) == target_alloc:
                created_meta = attempt_meta
                break
            if attempt_ids:
                cleaned, rem = teardown_all(api_base, api_origin, key, attempt_ids, live_pod_rates=live_pod_rates)
                if not cleaned:
                    raise FatalProvisioningError(f"stopping provisioning: failed to confirm cleanup of failed attempt pods {rem}")
                created_ids = [p for p in created_ids if p not in attempt_ids]

        # 1b. Heterogeneous greedy cheapest-first worldwide allocation
        if len(created_ids) < target_alloc and (args.allow_heterogeneous or args.heterogeneous_only):
            target_g = gpu_counts[-1]
            het_cands = discover_live_candidates(
                api_base, api_origin, key, 1, [target_g], args.max_cost_hr, args.sku, args.allow_b200_b300, deadline=hard_deadline
            )
            used_mig_dcs = {m["dc"] for m in created_meta if "MIG" in m.get("sku", "")}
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
                        remaining_time(hard_deadline)
                        if (dc, gpu_id) in exhausted_slots or sum(live_pod_rates.values()) + slot_cost > args.max_cost_hr + 1e-6:
                            continue
                        is_mig = "MIG" in gpu_id
                        if is_mig and (pass_idx > 1 or dc in used_mig_dcs):
                            continue
                        rank = len(created_ids)
                        body = {
                            "name": f"faber-cluster-het-{run_id}-n{len(all_created_ids)}",
                            "cloud": "SECURE",
                            "image": args.image,
                            "disk": 20,
                            "globalNetworking": True,
                            "dataCenterIds": [dc],
                            "gpu": {"id": gpu_id, "count": gpu_count},
                        }
                        try:
                            pod, actual_cost = create_pod_checked(
                                api_base, api_origin, key, body, slot_cost, args.max_cost_hr, run_id, all_created_ids, live_pod_rates, uncertain_create_names, hard_deadline
                            )
                            pid = validate_pod_id(pod["id"])
                            created_ids.append(pid)
                            if is_mig:
                                used_mig_dcs.add(dc)
                            created_meta.append({"id": pid, "sku": gpu_id, "gpus": gpu_count, "dc": pod.get("dataCenterId"), "cost": actual_cost})
                            print(f"[provision-het] p{pass_idx} created rank={rank} sku={gpu_id} dc={pod.get('dataCenterId')} cost={actual_cost}/hr (total=${sum(live_pod_rates.values()):.2f}/hr)", flush=True)
                        except (TimeoutError, FatalProvisioningError):
                            raise
                        except Exception as exc:
                            exhausted_slots.add((dc, gpu_id))
                            print(f"[provision-het] p{pass_idx} skip sku={gpu_id} dc={dc}: {str(exc)[:140]}", flush=True)
            else:
                for gpu_id, gpu_count, gn_dcs, unit_price in het_cands:
                    filtered_dcs = [dc for dc in gn_dcs if dc not in excluded]
                    if not filtered_dcs:
                        continue
                    slot_cost = unit_price * gpu_count
                    while len(created_ids) < target_alloc and sum(live_pod_rates.values()) + slot_cost <= args.max_cost_hr + 1e-6:
                        remaining_time(hard_deadline)
                        rank = len(created_ids)
                        body = {
                            "name": f"faber-cluster-het-{run_id}-n{len(all_created_ids)}",
                            "cloud": "SECURE",
                            "image": args.image,
                            "disk": 20,
                            "globalNetworking": True,
                            "dataCenterIds": filtered_dcs,
                            "gpu": {"id": gpu_id, "count": gpu_count},
                        }
                        try:
                            pod, actual_cost = create_pod_checked(
                                api_base, api_origin, key, body, slot_cost, args.max_cost_hr, run_id, all_created_ids, live_pod_rates, uncertain_create_names, hard_deadline
                            )
                            pid = validate_pod_id(pod["id"])
                            created_ids.append(pid)
                            created_meta.append({"id": pid, "sku": gpu_id, "gpus": gpu_count, "dc": pod.get("dataCenterId"), "cost": actual_cost})
                            print(f"[provision-het] created rank={rank} sku={gpu_id} dc={pod.get('dataCenterId')} cost={actual_cost}/hr (total=${sum(live_pod_rates.values()):.2f}/hr)", flush=True)
                        except (TimeoutError, FatalProvisioningError):
                            raise
                        except Exception:
                            break
                    if len(created_ids) >= target_alloc:
                        break

        if len(created_ids) < args.pods:
            raise RuntimeError(f"unable to allocate {args.pods} pods under ${args.max_cost_hr:.2f}/hr (got {len(created_ids)})")

        # 2. Boot all pods in parallel & recheck authoritative provider rates
        remaining_time(hard_deadline)
        boot_deadline = min(hard_deadline, time.monotonic() + 150.0)

        def boot_one(rank_pid: tuple[int, str]) -> tuple[int, dict | None]:
            rank, pid = rank_pid
            try:
                info = wait_running(api_base, api_origin, key, pid, boot_deadline)
                wait_exec_ready(api_base, api_origin, key, pid, boot_deadline)
                print(f"[boot] rank={rank} dc={info.get('dataCenterId')} READY ({time.monotonic() - t0:.1f}s)", flush=True)
                return rank, info
            except Exception as exc:
                print(f"[boot] rank={rank} FAILED ({exc}); dropping pod", flush=True)
                teardown_all(api_base, api_origin, key, [pid], live_pod_rates=live_pod_rates, cleanup_budget_s=30.0)
                return rank, None

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, len(created_ids))) as pool:
            boot_results = list(pool.map(boot_one, enumerate(created_ids)))

        ok_boot_idxs = [rank for rank, info in boot_results if info is not None]
        if len(ok_boot_idxs) < args.pods:
            raise RuntimeError(f"only {len(ok_boot_idxs)}/{args.pods} pods booted in time")
        created_ids = [created_ids[i] for i in ok_boot_idxs]
        pods_info = [info for _, info in boot_results if info is not None]
        created_meta = [created_meta[i] for i in ok_boot_idxs]

        for pid, info, meta in zip(created_ids, pods_info, created_meta):
            if info.get("cost") is not None:
                confirmed = parse_confirmed_rate(info.get("cost"), label=f"running pod {pid} cost")
                live_pod_rates[pid] = confirmed
                meta["cost"] = confirmed
        if sum(live_pod_rates.values()) > args.max_cost_hr + 1e-6:
            raise FatalProvisioningError(
                f"confirmed running pod rates (${sum(live_pod_rates.values()):.2f}/hr) exceed --max-cost-hr ${args.max_cost_hr:.2f}/hr"
            )

        # 2b. Validate overlay IPs & run 2-second M x M TCP mesh probe + exact clique selection
        remaining_time(hard_deadline)
        pod_ips: list[str] = []
        for idx, (pid, info) in enumerate(zip(created_ids, pods_info)):
            raw_ip = ((info.get("globalNetworking") or {}).get("ip")) or ""
            if not raw_ip and dns_suffix:
                probe_peer = created_ids[(idx + 1) % len(created_ids)]
                fqdn = f"{validate_pod_id(pid)}.{dns_suffix}"
                dns_res = exec_short(
                    api_base,
                    api_origin,
                    key,
                    probe_peer,
                    ["python3", "-c", "import socket,sys; print(socket.gethostbyname(sys.argv[1]))", fqdn],
                    timeout_s=15,
                    deadline=hard_deadline,
                    retry=True,
                )
                raw_ip = (dns_res.get("stdout") or "").strip().splitlines()[0]
            pod_ips.append(validate_ip_address(raw_ip))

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
            list(pool.map(lambda pid: start_bg(api_base, api_origin, key, pid, "mesh_srv", mesh_listen, deadline=hard_deadline), created_ids))
        bounded_sleep(1.2, hard_deadline)

        targets_json = json.dumps(pod_ips)
        probe_py = (
            "import concurrent.futures,json,socket,sys,time\n"
            "ips=json.loads(sys.argv[1]); my_rank=int(sys.argv[2])\n"
            "def one(j):\n"
            "  if j==my_rank: return 'self'\n"
            "  t=time.monotonic()\n"
            "  try:\n"
            "    s=socket.create_connection((ips[j],29599),timeout=4.0); b=s.recv(4); s.close()\n"
            "    return f'{(time.monotonic()-t)*1000:.1f}ms' if b==b'OK' else f'BAD({b!r})'\n"
            "  except Exception as e:\n"
            "    return f'FAIL({type(e).__name__})'\n"
            "with concurrent.futures.ThreadPoolExecutor(max_workers=len(ips)) as ex:\n"
            "  print(json.dumps(list(ex.map(one, range(len(ips))))))\n"
        )

        def probe_mesh_from(rank_pid: tuple[int, str]) -> tuple[int, list[str]]:
            rank, pid = rank_pid
            res = exec_short(
                api_base, api_origin, key, pid, ["python3", "-c", probe_py, targets_json, str(rank)], timeout_s=20, deadline=hard_deadline, retry=True
            )
            try:
                return rank, json.loads((res.get("stdout") or "[]").strip())
            except Exception:
                return rank, [f"ERR({res})"]

        mesh_rows: dict[int, list[str]] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, len(created_ids))) as pool:
            for rank, row in sorted(pool.map(probe_mesh_from, enumerate(created_ids))):
                mesh_rows[rank] = row
                print(f"[mesh] from rank={rank} ({pods_info[rank].get('dataCenterId')}): {row}", flush=True)

        def pair_ok(i: int, j: int) -> bool:
            if i == j:
                return True
            ri = mesh_rows.get(i, [])
            rj = mesh_rows.get(j, [])
            ci = ri[j] if j < len(ri) else "ERR"
            cj = rj[i] if i < len(rj) else "ERR"
            return not ci.startswith(("FAIL", "BAD", "ERR")) and not cj.startswith(("FAIL", "BAD", "ERR"))

        costs_by_idx = {i: float(created_meta[i]["cost"]) for i in range(len(created_ids))}
        active_idxs = select_full_mesh_clique(list(range(len(created_ids))), pair_ok, costs_by_idx, args.pods, deadline=hard_deadline)
        if len(active_idxs) < args.pods:
            raise RuntimeError(f"full-mesh clique only has {len(active_idxs)}/{args.pods} pods")

        active_idxs = rank_active_by_median_rtt(active_idxs, mesh_rows)
        dropped_ids = [created_ids[i] for i in range(len(created_ids)) if i not in active_idxs]
        if dropped_ids:
            cleaned, rem = teardown_all(api_base, api_origin, key, dropped_ids, live_pod_rates=live_pod_rates)
            if not cleaned:
                raise FatalProvisioningError(f"failed to confirm deletion of pruned/surplus pod(s): {rem}")

        created_ids = [created_ids[i] for i in active_idxs]
        pods_info = [pods_info[i] for i in active_idxs]
        pod_ips = [pod_ips[i] for i in active_idxs]
        created_meta = [created_meta[i] for i in active_idxs]
        pod0_id = created_ids[0]
        pod0_gn_ip = validate_ip_address(pod_ips[0])
        topo_label = derive_topology_label(created_meta)

        # 3. Install faber-edge on all pods with HTTPS-only download + direct archive SHA-256 verification
        remaining_time(hard_deadline)
        q_url = shlex.quote(faber_url)
        q_tar = shlex.quote(tarball_name)
        q_sha = shlex.quote(expected_sha256)
        install_common = (
            "#!/bin/sh\nset -eu\n"
            "mkdir -p /tmp/faber-bin /tmp/work\n"
            "cd /tmp/faber-bin\n"
            f"curl --proto '=https' --proto-redir '=https' -fsSL {q_url} -o {q_tar}\n"
            f"printf '%s  %s\\n' {q_sha} {q_tar} | sha256sum -c -\n"
            f"tar -xzf {q_tar}\n"
            'FABER_BIN=$(find /tmp/faber-bin -maxdepth 3 -type f -name faber | head -n 1)\n'
            'ln -sf "$FABER_BIN" /usr/local/bin/faber\n'
            "faber --version\n"
        )
        install_pod0 = install_common + (
            "cd /tmp/work\n"
            "git clone --depth 1 https://github.com/faberlang/proof.git\n"
            "git clone --depth 1 https://github.com/faberlang/gradus.git\n"
            "git -C /tmp/work/proof rev-parse --short HEAD\n"
        )

        def setup_one(rank_pid: tuple[int, str]) -> None:
            rank, pid = rank_pid
            start_bg(api_base, api_origin, key, pid, "setup", install_pod0 if rank == 0 else install_common, deadline=hard_deadline)
            rc, out, err = poll_bg(api_base, api_origin, key, pid, "setup", hard_deadline)
            print(f"[setup rank={rank}] rc={rc} | {' ; '.join(out.strip().splitlines())}", flush=True)
            if rc != 0:
                raise RuntimeError(f"setup failed on rank={rank}:\n{err}")

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, len(created_ids))) as pool:
            list(pool.map(setup_one, enumerate(created_ids)))

        # 4. Distribute ephemeral 256-bit bootstrap token (mode 0600, never logged)
        remaining_time(hard_deadline)
        token = secrets.token_hex(32)
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, len(created_ids))) as pool:
            list(pool.map(lambda pid: write_secret_file(api_base, api_origin, key, pid, "/tmp/cluster.token", token + "\n", deadline=hard_deadline), created_ids))
        del token

        # 5. Execute unchanged proof multi-GPU workloads
        num_nodes = len(created_ids)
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
            remaining_time(hard_deadline)
            port = 29510 + idx
            print(f"\n[run] === Workload {idx + 1}/{len(workloads)}: {name} ({topo_label}, port {port}) ===", flush=True)
            join_target = shlex.quote(f"{pod0_gn_ip}:{port}")
            worker_script = (
                "#!/bin/sh\nset -eu\n"
                f"exec faber worker --join {join_target} --device cuda --bind 0.0.0.0:0 "
                "--token-file /tmp/cluster.token --join-timeout-ms 120000\n"
            )
            coord_script = (
                "#!/bin/sh\nset -eu\n"
                f"export MASTER_ADDR={shlex.quote(pod0_gn_ip)}\n"
                f"export MASTER_PORT={port}\n"
                "export NODE_RANK=0\n"
                f"export NUM_NODES={num_nodes}\n"
                f"exec {run_cmd}\n"
            )
            w_t0 = time.monotonic()
            start_bg(api_base, api_origin, key, pod0_id, f"coord_{idx}", coord_script, deadline=hard_deadline)
            bounded_sleep(1.5, hard_deadline)
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, max(1, num_nodes - 1))) as pool:
                list(pool.map(lambda pid: start_bg(api_base, api_origin, key, pid, f"worker_{idx}", worker_script, deadline=hard_deadline), created_ids[1:]))

            c_rc, c_out, c_err = poll_bg(api_base, api_origin, key, pod0_id, f"coord_{idx}", hard_deadline)
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, max(1, num_nodes - 1))) as pool:
                w_results = list(pool.map(lambda pid: poll_bg(api_base, api_origin, key, pid, f"worker_{idx}", hard_deadline), created_ids[1:]))
            elapsed = time.monotonic() - w_t0

            w_rcs = [r[0] for r in w_results]
            stats_res = exec_short(
                api_base, api_origin, key, pod0_id, ["sh", "-c", f"cat {shlex.quote(stats_path)} 2>/dev/null || true"], timeout_s=15, deadline=hard_deadline, retry=True
            )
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
            total_rate_hr_so_far = sum(float(m["cost"]) for m in created_meta)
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
        exit_code = 0 if all_ok else 1

    except Exception as exc:
        print(f"[error] run aborted: {exc}", file=sys.stderr, flush=True)
        exit_code = 1

    finally:
        teardown_ok, rem_ids = teardown_all(
            api_base,
            api_origin,
            key,
            all_created_ids,
            live_pod_rates=live_pod_rates,
            run_id=run_id,
            uncertain_create_names=uncertain_create_names,
        )
        if not teardown_ok:
            print(f"[summary] FAIL: unconfirmed teardown; remaining/unconfirmed: {rem_ids}", file=sys.stderr, flush=True)
            exit_code = 3

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
