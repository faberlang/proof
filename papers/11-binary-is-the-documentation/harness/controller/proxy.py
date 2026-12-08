#!/usr/bin/env python3
"""
Private OpenRouter reverse proxy + trial bundle collector for Paper 11.

Runs on a single Fly Machine over Fly's private 6PN network (no public HTTP).
- Holds OPENROUTER_API_KEY exclusively; trial VMs receive per-trial bearer tokens.
- Forwards /v1/chat/completions (and /v1/responses) to OpenRouter with streaming SSE
  passthrough, injects `usage.include = true` and optional provider pins, tracks exact
  token usage & USD cost, and enforces per-trial and per-run spend ceilings.
- Collects finished trial tarballs over POST /collect and serves them to the orchestrator.
"""

from __future__ import annotations

import datetime as dt
import hmac
import http.client
import json
import os
import secrets
import socket
import ssl
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

LISTEN_HOST = os.environ.get("LISTEN_HOST", "::")
LISTEN_PORT = int(os.environ.get("LISTEN_PORT", "8080"))
DATA_DIR = Path(os.environ.get("DATA_DIR", "/data"))
RUNS_DIR = DATA_DIR / "runs"
STATE_PATH = DATA_DIR / "state.json"
OPENROUTER_HOST = os.environ.get("OPENROUTER_HOST", "openrouter.ai")
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "").strip()
ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN", "").strip()
DEFAULT_MAX_TRIAL_USD = float(os.environ.get("DEFAULT_MAX_TRIAL_USD", "2.50"))
DEFAULT_MAX_RUN_USD = float(os.environ.get("DEFAULT_MAX_RUN_USD", "50.00"))
MAX_BUNDLE_BYTES = int(os.environ.get("MAX_BUNDLE_BYTES", str(64 * 1024 * 1024)))

ALLOWED_UPSTREAM_PATHS = {"/v1/chat/completions", "/v1/responses"}


class StateStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.Lock()
        self.tokens: dict[str, dict[str, Any]] = {}
        self.runs: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            self.tokens = raw.get("tokens", {})
            self.runs = raw.get("runs", {})
        except Exception as exc:
            print(f"[proxy] warning: failed loading {self.path}: {exc}", flush=True)

    def _save_locked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps({"tokens": self.tokens, "runs": self.runs}, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp, self.path)

    def register_wave(
        self,
        run_id: str,
        trials: list[dict[str, Any]],
        max_run_usd: float,
    ) -> dict[str, str]:
        assigned: dict[str, str] = {}
        with self.lock:
            run_rec = self.runs.setdefault(
                run_id,
                {
                    "run_id": run_id,
                    "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                    "max_run_usd": max_run_usd,
                    "cost_usd": 0.0,
                    "trials": {},
                },
            )
            run_rec["max_run_usd"] = max_run_usd

            for t in trials:
                slug = str(t["trial_slug"])
                tok = secrets.token_hex(24)
                rec = {
                    "token": tok,
                    "run_id": run_id,
                    "trial_slug": slug,
                    "scenario_id": t.get("scenario_id", ""),
                    "arm": t.get("arm", "full"),
                    "replicate": int(t.get("replicate", 1)),
                    "model_id": t.get("model_id", ""),
                    "provider": t.get("provider"),
                    "max_cost_usd": float(t.get("max_cost_usd", DEFAULT_MAX_TRIAL_USD)),
                    "requests": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "cached_tokens": 0,
                    "reasoning_tokens": 0,
                    "cost_usd": 0.0,
                    "cap_exceeded": False,
                    "bundle_collected": False,
                    "bundle_bytes": 0,
                    "registered_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                    "collected_at": None,
                }
                self.tokens[tok] = rec
                run_rec["trials"][slug] = tok
                (RUNS_DIR / run_id / slug).mkdir(parents=True, exist_ok=True)
                assigned[slug] = tok
            self._save_locked()
        return assigned

    def lookup_token(self, tok: str) -> dict[str, Any] | None:
        with self.lock:
            rec = self.tokens.get(tok)
            return dict(rec) if rec else None

    def check_budget(self, tok: str) -> tuple[bool, str]:
        with self.lock:
            rec = self.tokens.get(tok)
            if not rec:
                return False, "invalid trial token"
            if rec["cost_usd"] >= rec["max_cost_usd"]:
                rec["cap_exceeded"] = True
                self._save_locked()
                return False, f"trial spend cap exceeded (${rec['cost_usd']:.4f} >= ${rec['max_cost_usd']:.4f})"
            run_rec = self.runs.get(rec["run_id"])
            if run_rec and run_rec["cost_usd"] >= run_rec["max_run_usd"]:
                rec["cap_exceeded"] = True
                self._save_locked()
                return False, f"run spend cap exceeded (${run_rec['cost_usd']:.4f} >= ${run_rec['max_run_usd']:.4f})"
            return True, ""

    def record_usage(self, tok: str, log_entry: dict[str, Any]) -> None:
        usage = log_entry.get("usage") or {}
        prompt_tok = int(usage.get("prompt_tokens") or 0)
        comp_tok = int(usage.get("completion_tokens") or 0)
        p_details = usage.get("prompt_tokens_details") or {}
        c_details = usage.get("completion_tokens_details") or {}
        cached_tok = int(p_details.get("cached_tokens") or 0)
        reasoning_tok = int(c_details.get("reasoning_tokens") or 0)
        cost = float(usage.get("cost") or 0.0)

        with self.lock:
            rec = self.tokens.get(tok)
            if not rec:
                return
            rec["requests"] += 1
            rec["prompt_tokens"] += prompt_tok
            rec["completion_tokens"] += comp_tok
            rec["cached_tokens"] += cached_tok
            rec["reasoning_tokens"] += reasoning_tok
            rec["cost_usd"] = round(rec["cost_usd"] + cost, 8)
            run_rec = self.runs.get(rec["run_id"])
            if run_rec:
                run_rec["cost_usd"] = round(run_rec["cost_usd"] + cost, 8)
            run_id = rec["run_id"]
            slug = rec["trial_slug"]
            self._save_locked()

        log_path = RUNS_DIR / run_id / slug / "proxy_calls.jsonl"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

    def mark_collected(self, tok: str, nbytes: int) -> tuple[str, str] | None:
        with self.lock:
            rec = self.tokens.get(tok)
            if not rec:
                return None
            rec["bundle_collected"] = True
            rec["bundle_bytes"] = nbytes
            rec["collected_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
            self._save_locked()
            return rec["run_id"], rec["trial_slug"]

    def run_status(self, run_id: str) -> dict[str, Any] | None:
        with self.lock:
            run_rec = self.runs.get(run_id)
            if not run_rec:
                return None
            trials_out: dict[str, Any] = {}
            for slug, tok in run_rec["trials"].items():
                rec = self.tokens.get(tok)
                if rec:
                    safe = {k: v for k, v in rec.items() if k != "token"}
                    trials_out[slug] = safe
            return {
                "run_id": run_id,
                "created_at": run_rec["created_at"],
                "max_run_usd": run_rec["max_run_usd"],
                "cost_usd": run_rec["cost_usd"],
                "trials": trials_out,
            }


STORE = StateStore(STATE_PATH)
SSL_CTX = ssl.create_default_context()


def extract_bearer(headers: Any) -> str:
    auth = headers.get("Authorization") or ""
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return ""


def check_admin(headers: Any) -> bool:
    if not ADMIN_TOKEN:
        return True
    got = (headers.get("X-Admin-Token") or "").strip()
    return bool(got) and hmac.compare_digest(got, ADMIN_TOKEN)


class DualStackThreadingHTTPServer(ThreadingHTTPServer):
    address_family = socket.AF_INET6
    daemon_threads = True

    def server_bind(self) -> None:
        try:
            self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        except OSError:
            pass
        super().server_bind()


class ProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        # Suppress noisy per-request logs except errors; structured logs go to jsonl
        pass

    def send_json(self, code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def read_body(self, limit: int = 16 * 1024 * 1024) -> bytes:
        cl = int(self.headers.get("Content-Length") or 0)
        if cl > limit:
            raise ValueError(f"payload too large ({cl} > {limit})")
        if cl <= 0:
            return b""
        chunks: list[bytes] = []
        remaining = cl
        while remaining > 0:
            buf = self.rfile.read(min(remaining, 65536))
            if not buf:
                break
            chunks.append(buf)
            remaining -= len(buf)
        return b"".join(chunks)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/health":
            self.send_json(
                200,
                {
                    "ok": True,
                    "has_openrouter_key": bool(OPENROUTER_API_KEY),
                    "has_admin_token": bool(ADMIN_TOKEN),
                },
            )
            return

        if path.startswith("/admin/"):
            if not check_admin(self.headers):
                self.send_json(401, {"error": "unauthorized"})
                return
            parts = path.strip("/").split("/")
            if len(parts) == 3 and parts[1] == "status":
                st = STORE.run_status(parts[2])
                if st is None:
                    self.send_json(404, {"error": "run not found"})
                else:
                    self.send_json(200, st)
                return
            if len(parts) == 4 and parts[1] in ("bundle", "proxy-log"):
                run_id, slug = parts[2], parts[3]
                if ".." in run_id or ".." in slug or "/" in run_id or "/" in slug:
                    self.send_json(400, {"error": "invalid path"})
                    return
                fname = "bundle.tar.gz" if parts[1] == "bundle" else "proxy_calls.jsonl"
                fpath = RUNS_DIR / run_id / slug / fname
                if not fpath.is_file():
                    self.send_json(404, {"error": f"{fname} not found"})
                    return
                data = fpath.read_bytes()
                self.send_response(200)
                self.send_header(
                    "Content-Type",
                    "application/gzip" if fname.endswith(".gz") else "application/x-ndjson",
                )
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(data)
                return

        self.send_json(404, {"error": f"not found: {path}"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path

        if path == "/admin/register":
            if not check_admin(self.headers):
                self.send_json(401, {"error": "unauthorized"})
                return
            try:
                body = json.loads(self.read_body().decode("utf-8"))
                run_id = str(body["run_id"])
                trials = list(body["trials"])
                max_run_usd = float(body.get("max_run_usd", DEFAULT_MAX_RUN_USD))
                tokens = STORE.register_wave(run_id, trials, max_run_usd)
                self.send_json(200, {"ok": True, "run_id": run_id, "tokens": tokens})
            except Exception as exc:
                self.send_json(400, {"error": str(exc)})
            return

        if path == "/collect":
            tok = extract_bearer(self.headers)
            rec = STORE.lookup_token(tok)
            if not rec:
                self.send_json(401, {"error": "invalid trial token"})
                return
            try:
                data = self.read_body(limit=MAX_BUNDLE_BYTES)
                dest = RUNS_DIR / rec["run_id"] / rec["trial_slug"] / "bundle.tar.gz"
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_suffix(".gz.tmp")
                tmp.write_bytes(data)
                os.replace(tmp, dest)
                STORE.mark_collected(tok, len(data))
                print(
                    f"[proxy] collected {rec['run_id']}/{rec['trial_slug']} ({len(data)} bytes)",
                    flush=True,
                )
                self.send_json(200, {"ok": True, "bytes": len(data)})
            except Exception as exc:
                self.send_json(400, {"error": str(exc)})
            return

        if path in ALLOWED_UPSTREAM_PATHS:
            self._handle_llm_proxy(path)
            return

        self.send_json(403, {"error": f"endpoint not permitted by trial proxy: {path}"})

    def _handle_llm_proxy(self, path: str) -> None:
        if not OPENROUTER_API_KEY:
            self.send_json(500, {"error": "OPENROUTER_API_KEY is not configured on controller"})
            return

        tok = extract_bearer(self.headers)
        ok, reason = STORE.check_budget(tok)
        if not ok:
            code = 401 if "invalid" in reason else 402
            self.send_json(code, {"error": {"message": reason, "type": "trial_proxy_guard"}})
            return

        rec = STORE.lookup_token(tok)
        assert rec is not None

        try:
            raw_body = self.read_body()
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            self.send_json(400, {"error": {"message": f"invalid JSON body: {exc}"}})
            return

        # Enforce pinned model & inject OpenRouter usage accounting + provider routing
        if rec.get("model_id"):
            payload["model"] = rec["model_id"]
        usage_cfg = payload.get("usage")
        if not isinstance(usage_cfg, dict):
            usage_cfg = {}
        usage_cfg["include"] = True
        payload["usage"] = usage_cfg

        if isinstance(rec.get("provider"), dict) and rec["provider"]:
            payload["provider"] = rec["provider"]

        is_stream = bool(payload.get("stream", False))
        out_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        upstream_path = f"/api{path}"
        upstream_headers = {
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if is_stream else "application/json",
            "Accept-Encoding": "identity",
            "HTTP-Referer": "https://faberlang.dev",
            "X-Title": "faber-paper-11-trials",
        }

        t0 = time.monotonic()
        conn: http.client.HTTPSConnection | None = None
        usage_captured: dict[str, Any] = {}
        resolved_model: str = str(payload.get("model", ""))
        provider_used: str = ""
        upstream_status = 502

        try:
            conn = http.client.HTTPSConnection(OPENROUTER_HOST, 443, context=SSL_CTX, timeout=180)
            conn.request("POST", upstream_path, body=out_body, headers=upstream_headers)
            resp = conn.getresponse()
            upstream_status = resp.status
            ctype = resp.getheader("Content-Type") or "application/json"

            if "text/event-stream" in ctype.lower():
                self.send_response(upstream_status)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Connection", "close")
                self.end_headers()

                while True:
                    raw_line = resp.readline()
                    if not raw_line:
                        break
                    self.wfile.write(f"{len(raw_line):x}\r\n".encode("ascii"))
                    self.wfile.write(raw_line)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()

                    text_line = raw_line.decode("utf-8", errors="replace").strip()
                    if text_line.startswith("data:"):
                        data_str = text_line[5:].strip()
                        if data_str and data_str != "[DONE]":
                            try:
                                evt = json.loads(data_str)
                                if isinstance(evt, dict):
                                    if evt.get("model"):
                                        resolved_model = str(evt["model"])
                                    if evt.get("provider"):
                                        provider_used = str(evt["provider"])
                                    if isinstance(evt.get("usage"), dict):
                                        usage_captured = evt["usage"]
                            except json.JSONDecodeError:
                                pass

                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            else:
                resp_body = resp.read()
                try:
                    parsed = json.loads(resp_body.decode("utf-8", errors="replace"))
                    if isinstance(parsed, dict):
                        if parsed.get("model"):
                            resolved_model = str(parsed["model"])
                        if parsed.get("provider"):
                            provider_used = str(parsed["provider"])
                        if isinstance(parsed.get("usage"), dict):
                            usage_captured = parsed["usage"]
                except json.JSONDecodeError:
                    pass

                self.send_response(upstream_status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(resp_body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(resp_body)
        except Exception as exc:
            print(f"[proxy] upstream error for {rec['trial_slug']}: {exc}", flush=True)
            try:
                self.send_json(502, {"error": {"message": f"proxy upstream error: {exc}"}})
            except Exception:
                pass
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            latency_ms = int((time.monotonic() - t0) * 1000)
            STORE.record_usage(
                tok,
                {
                    "ts": dt.datetime.now(dt.timezone.utc).isoformat(),
                    "path": path,
                    "requested_model": rec.get("model_id", ""),
                    "resolved_model": resolved_model,
                    "provider_used": provider_used,
                    "stream": is_stream,
                    "status": upstream_status,
                    "latency_ms": latency_ms,
                    "usage": usage_captured,
                },
            )


def main() -> int:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    server = DualStackThreadingHTTPServer((LISTEN_HOST, LISTEN_PORT), ProxyHandler)
    print(
        f"[proxy] listening on [{LISTEN_HOST}]:{LISTEN_PORT} "
        f"(openrouter_key={'set' if OPENROUTER_API_KEY else 'MISSING'}, "
        f"admin_token={'set' if ADMIN_TOKEN else 'unset'})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
