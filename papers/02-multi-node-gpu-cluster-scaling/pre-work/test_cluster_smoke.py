"""Unit tests for Paper 02 pre-work cluster_smoke.py safety, transport, and clique helpers."""

from __future__ import annotations

import argparse
import http.client
import importlib.util
import os
from pathlib import Path
import secrets
import socket
import stat
import subprocess
import tempfile
import threading
import time
import unittest
from unittest import mock


def load_module():
    script_path = Path(__file__).resolve().parent / "cluster_smoke.py"
    spec = importlib.util.spec_from_file_location("cluster_smoke", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _TrickleResponse:
    def __init__(self, status: int, chunks: list[bytes], delay_s: float = 0.0, location: str | None = None) -> None:
        self.status = status
        self._chunks = list(chunks)
        self._delay_s = delay_s
        self._location = location

    def getheader(self, name: str):
        if name.lower() == "location":
            return self._location
        return None

    def read1(self, _n: int) -> bytes:
        if self._delay_s:
            time.sleep(self._delay_s)
        return self._chunks.pop(0) if self._chunks else b""


class _FakeHTTPSConnection:
    responses: list[_TrickleResponse] = []

    def __init__(self, host, port, timeout=None, context=None) -> None:
        self.host = host
        self.port = port
        self.timeout = timeout
        self.sock = None

    def request(self, method, target, body=None, headers=None) -> None:
        self.last_request = (method, target, body, headers)

    def getresponse(self):
        return self.responses.pop(0)

    def close(self) -> None:
        pass


class _LoopbackHTTPConnection(http.client.HTTPConnection):
    """Plain HTTPConnection subclass accepting the ssl context kwarg for local blocked-header tests."""

    def __init__(self, host, port, timeout=None, context=None) -> None:
        super().__init__(host, port, timeout=timeout)


class ClusterSmokeHelpersTest(unittest.TestCase):
    def test_exact_clique_finds_size_3_in_5_node_path_where_greedy_fails(self) -> None:
        mod = load_module()
        bad_edges = {(0, 1), (1, 2), (2, 3), (3, 4)}

        def pair_ok(i: int, j: int) -> bool:
            return (min(i, j), max(i, j)) not in bad_edges

        # Make node 2 more expensive than node 3 so cost-ordered greedy picks 0 -> 3 and gets stuck at size 2.
        costs = {0: 1.0, 1: 1.0, 2: 5.0, 3: 1.0, 4: 1.0}
        ordered = sorted(costs, key=lambda i: (costs[i], i))
        greedy: list[int] = []
        for node in ordered:
            if all(pair_ok(node, chosen) for chosen in greedy):
                greedy.append(node)
        self.assertEqual(greedy, [0, 3])
        self.assertNotEqual(sorted(greedy), [0, 2, 4])

        clique = mod.select_full_mesh_clique([0, 1, 2, 3, 4], pair_ok, costs, required_size=3)
        self.assertEqual(clique, [0, 2, 4])

        # Multiple valid 3-cliques: {0, 1, 2} (cost 11.0, contains cheapest single node 0)
        # vs {3, 4, 5} (cost 6.0). Must select the lowest total hourly cost clique.
        valid_pairs = {
            (0, 1), (0, 2), (1, 2),  # clique A: total cost 11.0
            (3, 4), (3, 5), (4, 5),  # clique B: total cost 6.0
            (0, 3),                  # cross-edge that does not form a cheaper 3-clique
        }

        def multi_pair_ok(i: int, j: int) -> bool:
            return (min(i, j), max(i, j)) in valid_pairs

        multi_costs = {0: 1.0, 1: 5.0, 2: 5.0, 3: 2.0, 4: 2.0, 5: 2.0}
        cheapest_clique = mod.select_full_mesh_clique(
            [0, 1, 2, 3, 4, 5], multi_pair_ok, multi_costs, required_size=3
        )
        self.assertEqual(cheapest_clique, [3, 4, 5])

    def test_elect_coordinator_uses_true_median_not_upper_middle(self) -> None:
        mod = load_module()
        # Symmetric 5-pod cluster (4 peer RTTs per pod):
        #   Pod 0 peers: [10, 10, 50, 50] -> true median 30.0, upper-middle 50.0
        #   Pod 1 peers: [35, 35, 40, 50] -> true median 37.5, upper-middle 40.0
        #   Pods 2, 3:   [10, 35, 80, 80] -> true median 57.5, upper-middle 80.0
        #   Pod 4 peers: [40, 50, 80, 80] -> true median 65.0, upper-middle 80.0
        mesh_rows = {
            0: ["self", "50.0ms", "10.0ms", "10.0ms", "50.0ms"],
            1: ["50.0ms", "self", "35.0ms", "35.0ms", "40.0ms"],
            2: ["10.0ms", "35.0ms", "self", "80.0ms", "80.0ms"],
            3: ["10.0ms", "35.0ms", "80.0ms", "self", "80.0ms"],
            4: ["50.0ms", "40.0ms", "80.0ms", "80.0ms", "self"],
        }
        active = [0, 1, 2, 3, 4]

        def old_upper_middle(idx: int) -> float:
            vals = sorted(
                float(mesh_rows[idx][j][:-2])
                for j in active
                if j != idx and mesh_rows[idx][j].endswith("ms")
            )
            return vals[len(vals) // 2]

        self.assertEqual(min(active, key=lambda i: (old_upper_middle(i), i)), 1)
        self.assertEqual(mod.median_rtt(0, active, mesh_rows), 30.0)
        self.assertEqual(mod.median_rtt(1, active, mesh_rows), 37.5)
        self.assertEqual(mod.elect_coordinator_index(active, mesh_rows), 0)
        self.assertEqual(mod.rank_active_by_median_rtt(active, mesh_rows), [0, 1, 2, 3, 4])

    def test_https_transport_blocks_redirects_downgrades_and_mutation_replays(self) -> None:
        mod = load_module()
        with self.assertRaises(ValueError):
            mod.validate_https_url("http://example.com")
        url, origin = mod.validate_https_url("https://api.example.com/")
        self.assertEqual(url, "https://api.example.com")
        self.assertEqual(origin, ("https", "api.example.com", 443))

        # Cross-origin redirect blocked for authenticated API requests
        _FakeHTTPSConnection.responses = [_TrickleResponse(302, [], location="https://evil.example.net/steal")]
        with self.assertRaises(RuntimeError):
            mod.https_request_bounded(
                "https://api.example.com/v2/pods",
                expected_origin=origin,
                connection_cls=_FakeHTTPSConnection,
            )

        # Authenticated HTTPS -> HTTP downgrade on same host blocked
        _FakeHTTPSConnection.responses = [_TrickleResponse(302, [], location="http://api.example.com/v2/pods")]
        with self.assertRaises(RuntimeError):
            mod.https_request_bounded(
                "https://api.example.com/v2/pods",
                expected_origin=origin,
                connection_cls=_FakeHTTPSConnection,
            )

        # Plaintext HTTP redirect hop blocked even for public release assets
        _FakeHTTPSConnection.responses = [_TrickleResponse(302, [], location="http://cdn.example.net/a.sha256")]
        with self.assertRaises(RuntimeError):
            mod.https_request_bounded(
                "https://github.com/faberlang/releases/download/faber-edge/a.sha256",
                expected_origin=None,
                connection_cls=_FakeHTTPSConnection,
            )

        # Mutation requests (POST) must NEVER follow redirects (neither 307 replay nor 302->GET)
        for redir_status in (302, 307, 308):
            _FakeHTTPSConnection.responses = [
                _TrickleResponse(redir_status, [], location="https://api.example.com/v2/pods/other")
            ]
            with self.assertRaises(RuntimeError):
                mod.https_request_bounded(
                    "https://api.example.com/v2/pods",
                    method="POST",
                    expected_origin=origin,
                    connection_cls=_FakeHTTPSConnection,
                )

    def test_deadline_enforcement_including_trickling_headers_slow_body_and_blocked_connect(self) -> None:
        mod = load_module()
        with self.assertRaises(TimeoutError):
            mod.remaining_time(time.monotonic() - 1.0)
        with self.assertRaises(TimeoutError):
            mod.bounded_sleep(5.0, time.monotonic() + 0.5)

        # 1. Slow trickling body must abort at the absolute deadline
        origin = ("https", "api.example.com", 443)
        _FakeHTTPSConnection.responses = [_TrickleResponse(200, [b"a"] * 20, delay_s=0.05)]
        with self.assertRaises(TimeoutError):
            mod.https_request_bounded(
                "https://api.example.com/v2/pods",
                expected_origin=origin,
                deadline=time.monotonic() + 0.15,
                connection_cls=_FakeHTTPSConnection,
            )

        # 2. A blocked connect/DNS that unblocks AFTER timeout must NEVER send the POST request
        connect_entered = threading.Event()
        release_connect = threading.Event()
        connect_finished = threading.Event()
        closed = threading.Event()
        sent_requests: list[tuple[str, str]] = []

        class _BlockedConnectConnection:
            def __init__(self, host, port, timeout=None, context=None) -> None:
                self.sock = None

            def connect(self) -> None:
                connect_entered.set()
                release_connect.wait(timeout=2.0)
                connect_finished.set()

            def request(self, method, target, body=None, headers=None) -> None:
                sent_requests.append((method, target))

            def close(self) -> None:
                closed.set()

        with self.assertRaises(TimeoutError):
            mod.https_request_bounded(
                "https://api.example.com/v2/pods",
                method="POST",
                expected_origin=origin,
                deadline=time.monotonic() + 0.1,
                connection_cls=_BlockedConnectConnection,
            )
        self.assertTrue(connect_entered.wait(timeout=1.0), "fake connection never entered connect()")
        release_connect.set()
        self.assertTrue(connect_finished.wait(timeout=1.0), "connect() did not finish after release")
        self.assertTrue(closed.wait(timeout=1.0), "worker did not invoke close() before exiting")
        self.assertEqual(sent_requests, [])

        # 3. Real socket server that actively trickles header bytes every 20ms (defeating inactivity timeouts)
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        stop_evt = threading.Event()

        def trickling_header_server() -> None:
            try:
                srv.settimeout(2.0)
                conn, _ = srv.accept()
                try:
                    conn.recv(4096)
                    conn.sendall(b"HTTP/1.1 200 OK\r\nX-Trickle: ")
                    while not stop_evt.is_set():
                        conn.sendall(b"x")
                        time.sleep(0.02)
                finally:
                    conn.close()
            except OSError:
                pass
            finally:
                srv.close()

        t = threading.Thread(target=trickling_header_server, daemon=True)
        t.start()
        try:
            t0 = time.monotonic()
            with self.assertRaises(TimeoutError):
                mod.https_request_bounded(
                    f"https://127.0.0.1:{port}/v2/pods",
                    expected_origin=("https", "127.0.0.1", port),
                    deadline=t0 + 0.25,
                    connection_cls=_LoopbackHTTPConnection,
                )
            self.assertLess(time.monotonic() - t0, 0.8)
        finally:
            stop_evt.set()
            t.join(timeout=1.0)

        # 4. Real loopback persistent keep-alive chunked response that sends complete headers
        #    and then trickles a chunk-size line slowly while staying open past the deadline.
        srv_chunked = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv_chunked.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv_chunked.bind(("127.0.0.1", 0))
        srv_chunked.listen(1)
        chunked_port = srv_chunked.getsockname()[1]
        stop_chunked = threading.Event()
        trickle_started = threading.Event()
        trickled_bytes = [0]

        def trickling_chunked_server() -> None:
            try:
                srv_chunked.settimeout(2.0)
                conn, _ = srv_chunked.accept()
                try:
                    conn.recv(4096)
                    conn.sendall(
                        b"HTTP/1.1 200 OK\r\n"
                        b"Connection: keep-alive\r\n"
                        b"Transfer-Encoding: chunked\r\n"
                        b"\r\n"
                    )
                    # Trickle valid leading hex digits of a chunk-size line without CRLF.
                    while not stop_chunked.is_set():
                        conn.sendall(b"0")
                        trickled_bytes[0] += 1
                        trickle_started.set()
                        time.sleep(0.02)
                finally:
                    conn.close()
            except OSError:
                pass
            finally:
                srv_chunked.close()

        t_chunked = threading.Thread(target=trickling_chunked_server, daemon=True)
        t_chunked.start()
        try:
            t0 = time.monotonic()
            with self.assertRaises(TimeoutError):
                mod.https_request_bounded(
                    f"https://127.0.0.1:{chunked_port}/v2/pods",
                    expected_origin=("https", "127.0.0.1", chunked_port),
                    deadline=t0 + 0.25,
                    connection_cls=_LoopbackHTTPConnection,
                )
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 0.8)
            self.assertTrue(trickle_started.is_set(), "server never started trickling chunk-size bytes")
            self.assertGreaterEqual(trickled_bytes[0], 2)
            self.assertFalse(stop_chunked.is_set())
        finally:
            stop_chunked.set()
            t_chunked.join(timeout=1.0)

    def test_non_finite_limits_and_rate_validation(self) -> None:
        mod = load_module()
        for bad_cost, bad_deadline in [
            (float("nan"), 5.0),
            (float("inf"), 5.0),
            (10.0, float("nan")),
            (10.0, float("inf")),
        ]:
            args = argparse.Namespace(
                pods=2,
                spare=0,
                max_cost_hr=bad_cost,
                deadline_min=bad_deadline,
                pod_gpu_counts="",
                same_dc=False,
                heterogeneous_only=False,
                allow_heterogeneous=False,
            )
            with self.assertRaises(ValueError):
                mod.validate_cli_args(args)

        with self.assertRaises(ValueError):
            mod.parse_confirmed_rate(None)
        with self.assertRaises(ValueError):
            mod.parse_confirmed_rate(float("nan"))
        with self.assertRaises(ValueError):
            mod.parse_confirmed_rate(-1.0)
        self.assertEqual(mod.parse_confirmed_rate(2.19), 2.19)

    def test_ip_and_cli_validation(self) -> None:
        mod = load_module()
        self.assertEqual(mod.validate_ip_address("10.1.82.249"), "10.1.82.249")
        with self.assertRaises(ValueError):
            mod.validate_ip_address("10.1.82.249; echo injected")

        bad_args = argparse.Namespace(
            pods=4,
            spare=0,
            max_cost_hr=20.0,
            deadline_min=5.0,
            pod_gpu_counts="3,2,1,1,1",
            same_dc=True,
            heterogeneous_only=False,
            allow_heterogeneous=False,
        )
        with self.assertRaises(ValueError):
            mod.validate_cli_args(bad_args)

        self.assertEqual(mod.derive_topology_label([{"gpus": 1}, {"gpus": 1}]), "2x1")
        self.assertEqual(mod.derive_topology_label([{"gpus": 3}, {"gpus": 2}, {"gpus": 1}]), "3+2+1=6gpu")

    def test_teardown_known_ids_unresolved_creates_and_malformed_inventory(self) -> None:
        mod = load_module()
        origin = ("https", "api.example.com", 443)
        deleted: list[str] = []

        def fake_delete(_base, _origin, _key, pid, deadline=None):
            deleted.append(pid)
            return True

        # 1. No known IDs + unresolved create + inventory failure -> unconfirmed
        with mock.patch.object(mod, "list_pods", side_effect=RuntimeError("network down")):
            ok0, rem0 = mod.teardown_all(
                "https://api.example.com",
                origin,
                "tok",
                [],
                uncertain_create_names={"faber-cluster-hom-r1-n0"},
                cleanup_budget_s=0.15,
            )
        self.assertFalse(ok0)
        self.assertIn("unresolved:faber-cluster-hom-r1-n0", rem0)

        # 2. Known IDs must still receive direct DELETE calls when inventory fails
        with (
            mock.patch.object(mod, "delete_pod", side_effect=fake_delete),
            mock.patch.object(mod, "list_pods", side_effect=RuntimeError("inventory down")),
        ):
            ok1, rem1 = mod.teardown_all(
                "https://api.example.com",
                origin,
                "tok",
                ["pod-known-1"],
                cleanup_budget_s=0.15,
            )
        self.assertFalse(ok1)
        self.assertIn("pod-known-1", deleted)
        self.assertIn("pod-known-1", rem1)

        # 3. Unobserved lost create polls full cleanup budget and still fails closed
        with mock.patch.object(mod, "list_pods", return_value=[]):
            ok2, rem2 = mod.teardown_all(
                "https://api.example.com",
                origin,
                "tok",
                [],
                uncertain_create_names={"faber-cluster-hom-r1-n0"},
                cleanup_budget_s=0.15,
            )
        self.assertFalse(ok2)
        self.assertIn("unresolved:faber-cluster-hom-r1-n0", rem2)

        # 4. Malformed row (truthy non-string name) must NOT escape teardown_all; returns unconfirmed
        with (
            mock.patch.object(mod, "delete_pod", return_value=True),
            mock.patch.object(mod, "api_req", return_value={"pods": [{"id": "pod-1", "name": 12345}]}),
        ):
            ok3, rem3 = mod.teardown_all(
                "https://api.example.com",
                origin,
                "tok",
                ["pod-1"],
                cleanup_budget_s=0.15,
            )
        self.assertFalse(ok3)
        self.assertIn("pod-1", rem3)

    def test_create_idless_2xx_and_malformed_inventory_are_fatal_or_rejected(self) -> None:
        mod = load_module()
        origin = ("https", "api.example.com", 443)
        with (
            mock.patch.object(mod, "api_req", return_value={}),
            mock.patch.object(mod, "list_pods", return_value=[]),
        ):
            with self.assertRaises(mod.FatalProvisioningError):
                mod.create_pod_checked(
                    "https://api.example.com",
                    origin,
                    "tok",
                    {"name": "faber-cluster-hom-r1-n0"},
                    1.0,
                    10.0,
                    "r1",
                    [],
                    {},
                    set(),
                    time.monotonic() + 5.0,
                )

        with mock.patch.object(mod, "api_req", return_value={"pods": [{"name": "no-id"}]}):
            with self.assertRaises(ValueError):
                mod.list_pods("https://api.example.com", origin, "tok")

    def test_start_bg_markers_and_recovery_reject_claimed_or_prep_err(self) -> None:
        mod = load_module()
        origin = ("https", "api.example.com", 443)

        # 1. Direct non-zero exitCode from launcher must raise immediately without false recovery
        with mock.patch.object(mod, "exec_short", return_value={"exitCode": 1, "stdout": "", "stderr": "decode failed"}) as m_exec:
            with self.assertRaises(RuntimeError):
                mod.start_bg("https://api.example.com", origin, "tok", "pod-1", "job_fail", "#!/bin/sh\necho hi\n")
            self.assertEqual(m_exec.call_count, 1)

        # 2. Transport error + remote state LAUNCHED -> idempotent success
        with mock.patch.object(
            mod,
            "exec_short",
            side_effect=[RuntimeError("lost response"), {"exitCode": 0, "stdout": "LAUNCHED\n"}],
        ):
            mod.start_bg("https://api.example.com", origin, "tok", "pod-1", "job_ok", "#!/bin/sh\necho hi\n")

        # 3. Transport error + CLAIMED_UNLAUNCHED or PREP_ERR -> must raise RuntimeError (never false success)
        for bad_state in ("CLAIMED_UNLAUNCHED\n", "PREP_ERR:decode_failed\n", "MISSING\n"):
            with mock.patch.object(
                mod,
                "exec_short",
                side_effect=[RuntimeError("lost response"), {"exitCode": 0, "stdout": bad_state}],
            ):
                with self.assertRaises(RuntimeError):
                    mod.start_bg("https://api.example.com", origin, "tok", "pod-1", "job_bad", "#!/bin/sh\necho hi\n")

        # 4. Real POSIX shell check: failing base64 leaves .claimed + .prep_err and NO .launched
        job_fail_real = f"test_bg_fail_{secrets.token_hex(4)}"
        job_ok_real = f"test_bg_ok_{secrets.token_hex(4)}"
        captured_cmds: list[list[str]] = []

        def capture_exec(_base, _origin, _key, _pod_id, cmd, **_kwargs):
            captured_cmds.append(cmd)
            return {"exitCode": 0, "stdout": ""}

        try:
            with mock.patch.object(mod, "exec_short", side_effect=capture_exec):
                mod.start_bg("https://api.example.com", origin, "tok", "pod-1", job_fail_real, "#!/bin/sh\necho ok\n")
                mod.start_bg("https://api.example.com", origin, "tok", "pod-1", job_ok_real, "#!/bin/sh\necho ok\n")

            fail_cmd = captured_cmds[0]
            ok_cmd = captured_cmds[1]

            with tempfile.TemporaryDirectory() as fake_bin:
                bad_b64 = Path(fake_bin) / "base64"
                bad_b64.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
                bad_b64.chmod(0o755)
                env = dict(os.environ, PATH=f"{fake_bin}:{os.environ.get('PATH', '')}")
                proc = subprocess.run(fail_cmd, env=env, capture_output=True, text=True, check=False)
                self.assertNotEqual(proc.returncode, 0)
                self.assertTrue(Path(f"/tmp/{job_fail_real}.claimed").exists())
                self.assertTrue(Path(f"/tmp/{job_fail_real}.prep_err").exists())
                self.assertFalse(Path(f"/tmp/{job_fail_real}.launched").exists())
                # Repeat call must also fail (never report success on a prep-failed claim)
                proc_repeat = subprocess.run(fail_cmd, env=env, capture_output=True, text=True, check=False)
                self.assertNotEqual(proc_repeat.returncode, 0)

            proc_ok = subprocess.run(ok_cmd, capture_output=True, text=True, check=False)
            self.assertEqual(proc_ok.returncode, 0)
            self.assertTrue(Path(f"/tmp/{job_ok_real}.claimed").exists())
            self.assertTrue(Path(f"/tmp/{job_ok_real}.launched").exists())
            self.assertFalse(Path(f"/tmp/{job_ok_real}.prep_err").exists())
            # Wait briefly for the spawned trivial echo script to finish writing .rc so cleanup is spotless
            deadline_rc = time.monotonic() + 2.0
            while time.monotonic() < deadline_rc and not Path(f"/tmp/{job_ok_real}.rc").exists():
                time.sleep(0.02)
            # Repeat call on launched job is idempotent (exit 0)
            proc_ok_repeat = subprocess.run(ok_cmd, capture_output=True, text=True, check=False)
            self.assertEqual(proc_ok_repeat.returncode, 0)
        finally:
            for job in (job_fail_real, job_ok_real):
                for suffix in ("claimed", "launched", "prep_err", "sh", "out", "err", "rc"):
                    Path(f"/tmp/{job}.{suffix}").unlink(missing_ok=True)

    def test_start_bg_failing_nohup_shim_creates_no_launched_and_raises(self) -> None:
        mod = load_module()
        origin = ("https", "api.example.com", 443)
        job_nohup_fail = f"test_bg_nohup_fail_{secrets.token_hex(4)}"

        try:
            with tempfile.TemporaryDirectory() as fake_bin:
                bad_nohup = Path(fake_bin) / "nohup"
                bad_nohup.write_text("#!/bin/sh\nexit 127\n", encoding="utf-8")
                bad_nohup.chmod(0o755)
                env = dict(os.environ, PATH=f"{fake_bin}:{os.environ.get('PATH', '')}")

                def run_in_real_sh(_base, _origin, _key, _pod_id, cmd, **_kwargs):
                    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
                    return {"exitCode": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}

                with mock.patch.object(mod, "exec_short", side_effect=run_in_real_sh):
                    with self.assertRaises(RuntimeError):
                        mod.start_bg(
                            "https://api.example.com",
                            origin,
                            "tok",
                            "pod-1",
                            job_nohup_fail,
                            "#!/bin/sh\necho should_not_run\n",
                        )

                self.assertTrue(Path(f"/tmp/{job_nohup_fail}.claimed").exists())
                self.assertTrue(Path(f"/tmp/{job_nohup_fail}.prep_err").exists())
                self.assertFalse(Path(f"/tmp/{job_nohup_fail}.launched").exists())
                self.assertFalse(Path(f"/tmp/{job_nohup_fail}.rc").exists())
        finally:
            for suffix in ("claimed", "launched", "prep_err", "sh", "out", "err", "rc"):
                Path(f"/tmp/{job_nohup_fail}.{suffix}").unlink(missing_ok=True)

    def test_write_secret_file_enforces_umask_077_and_chmod_600(self) -> None:
        mod = load_module()
        origin = ("https", "api.example.com", 443)
        captured: list[list[str]] = []

        def fake_exec(_base, _origin, _key, _pod_id, cmd, **_kwargs):
            captured.append(cmd)
            return {"exitCode": 0, "stdout": ""}

        with tempfile.TemporaryDirectory() as td:
            secret_path = Path(td) / "cluster.token"
            # Pre-create with overly permissive mode to ensure replacement still ends up 0600
            secret_path.write_text("stale\n", encoding="utf-8")
            secret_path.chmod(0o644)

            token_val = "0123456789abcdef" * 4 + "\n"
            with mock.patch.object(mod, "exec_short", side_effect=fake_exec):
                mod.write_secret_file("https://api.example.com", origin, "tok", "pod-1", str(secret_path), token_val)

            self.assertEqual(len(captured), 1)
            shell_cmd = captured[0][2]
            self.assertIn("umask 077", shell_cmd)
            self.assertIn("chmod 600", shell_cmd)
            self.assertLess(shell_cmd.index("umask 077"), shell_cmd.index("base64 -d"))

            proc = subprocess.run(captured[0], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(secret_path.read_text(encoding="utf-8"), token_val)
            self.assertEqual(stat.S_IMODE(secret_path.stat().st_mode), 0o600)


if __name__ == "__main__":
    unittest.main()
