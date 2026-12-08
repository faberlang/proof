"""Unit tests for Paper 02 pre-work cluster_smoke.py safety, transport, and clique helpers."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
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


class ClusterSmokeHelpersTest(unittest.TestCase):
    def test_exact_clique_finds_size_3_in_5_node_path_where_greedy_fails(self) -> None:
        mod = load_module()
        bad_edges = {(0, 1), (1, 2), (2, 3), (3, 4)}

        def pair_ok(i: int, j: int) -> bool:
            return (min(i, j), max(i, j)) not in bad_edges

        costs = {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0}
        clique = mod.select_full_mesh_clique([0, 1, 2, 3, 4], pair_ok, costs, required_size=3)
        self.assertEqual(clique, [0, 2, 4])

    def test_https_transport_blocks_cross_origin_and_http_redirects_and_slow_trickle(self) -> None:
        mod = load_module()
        with self.assertRaises(ValueError):
            mod.validate_https_url("http://example.com")
        url, origin = mod.validate_https_url("https://api.example.com/")
        self.assertEqual(url, "https://api.example.com")

        # Cross-origin redirect blocked for authenticated API requests
        _FakeHTTPSConnection.responses = [_TrickleResponse(302, [], location="https://evil.example.net/steal")]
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

        # Trickling response that keeps delivering bytes must still abort at the absolute deadline
        _FakeHTTPSConnection.responses = [_TrickleResponse(200, [b"a"] * 20, delay_s=0.05)]
        with self.assertRaises(TimeoutError):
            mod.https_request_bounded(
                "https://api.example.com/v2/pods",
                expected_origin=origin,
                deadline=time.monotonic() + 0.15,
                connection_cls=_FakeHTTPSConnection,
            )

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

    def test_teardown_deletes_known_ids_even_when_inventory_fails_and_keeps_unobserved_creates_unconfirmed(self) -> None:
        mod = load_module()
        deleted: list[str] = []

        def fake_delete(_base, _origin, _key, pid, deadline=None):
            deleted.append(pid)
            return True

        # Known IDs must still receive direct DELETE calls when inventory fails
        with (
            mock.patch.object(mod, "delete_pod", side_effect=fake_delete),
            mock.patch.object(mod, "list_pods", side_effect=RuntimeError("inventory down")),
        ):
            ok, rem = mod.teardown_all(
                "https://api.example.com",
                ("https", "api.example.com", 443),
                "tok",
                ["pod-known-1"],
                cleanup_budget_s=0.15,
            )
        self.assertFalse(ok)
        self.assertIn("pod-known-1", deleted)
        self.assertIn("pod-known-1", rem)

        # Unobserved lost create must NOT return confirmed-clean from empty inventory snapshots
        with mock.patch.object(mod, "list_pods", return_value=[]):
            ok2, rem2 = mod.teardown_all(
                "https://api.example.com",
                ("https", "api.example.com", 443),
                "tok",
                [],
                uncertain_create_names={"faber-cluster-hom-r1-n0"},
                cleanup_budget_s=0.25,
                reconcile_window_s=0.1,
            )
        self.assertFalse(ok2)
        self.assertIn("unresolved:faber-cluster-hom-r1-n0", rem2)

    def test_create_idless_2xx_and_malformed_inventory_are_fatal_or_rejected(self) -> None:
        mod = load_module()
        origin = ("https", "api.example.com", 443)
        # Missing ID on 2xx response must raise FatalProvisioningError, not a normal skip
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

        # Malformed inventory row without id must fail validation inside list_pods
        with mock.patch.object(mod, "api_req", return_value={"pods": [{"name": "no-id"}]}):
            with self.assertRaises(ValueError):
                mod.list_pods("https://api.example.com", origin, "tok")


if __name__ == "__main__":
    unittest.main()
