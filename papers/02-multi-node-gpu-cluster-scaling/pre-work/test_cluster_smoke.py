"""Unit tests for Paper 02 pre-work cluster_smoke.py safety, transport, and clique helpers."""

from __future__ import annotations

import argparse
import http.client
import importlib.util
from pathlib import Path
import socket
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

        costs = {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0}
        clique = mod.select_full_mesh_clique([0, 1, 2, 3, 4], pair_ok, costs, required_size=3)
        self.assertEqual(clique, [0, 2, 4])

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
        release_connect = threading.Event()
        connect_finished = threading.Event()
        sent_requests: list[tuple[str, str]] = []

        class _BlockedConnectConnection:
            def __init__(self, host, port, timeout=None, context=None) -> None:
                self.sock = None

            def connect(self) -> None:
                release_connect.wait(timeout=2.0)
                connect_finished.set()

            def request(self, method, target, body=None, headers=None) -> None:
                sent_requests.append((method, target))

            def close(self) -> None:
                pass

        with self.assertRaises(TimeoutError):
            mod.https_request_bounded(
                "https://api.example.com/v2/pods",
                method="POST",
                expected_origin=origin,
                deadline=time.monotonic() + 0.1,
                connection_cls=_BlockedConnectConnection,
            )
        release_connect.set()
        connect_finished.wait(timeout=1.0)
        time.sleep(0.05)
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


if __name__ == "__main__":
    unittest.main()
