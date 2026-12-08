"""Unit tests for Paper 02 pre-work cluster_smoke.py safety and clique helpers."""

from __future__ import annotations

import argparse
import importlib.util
import io
from pathlib import Path
import time
import unittest
from unittest import mock
import urllib.error
import urllib.request


def load_module():
    script_path = Path(__file__).resolve().parent / "cluster_smoke.py"
    spec = importlib.util.spec_from_file_location("cluster_smoke", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ClusterSmokeHelpersTest(unittest.TestCase):
    def test_exact_clique_finds_size_3_in_5_node_path_where_greedy_fails(self) -> None:
        mod = load_module()
        bad_edges = {(0, 1), (1, 2), (2, 3), (3, 4)}

        def pair_ok(i: int, j: int) -> bool:
            return (min(i, j), max(i, j)) not in bad_edges

        costs = {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0}
        clique = mod.select_full_mesh_clique([0, 1, 2, 3, 4], pair_ok, costs, required_size=3)
        self.assertEqual(clique, [0, 2, 4])

    def test_https_validation_and_redirect_handlers(self) -> None:
        mod = load_module()
        with self.assertRaises(ValueError):
            mod.validate_https_url("http://example.com")
        url, origin = mod.validate_https_url("https://api.example.com/")
        self.assertEqual(url, "https://api.example.com")
        self.assertEqual(origin, ("https", "api.example.com", 443))

        same_origin = mod.SameOriginHTTPSRedirectHandler(origin)
        req = urllib.request.Request("https://api.example.com/v2/pods", headers={"Authorization": "Bearer secret"})
        with self.assertRaises(urllib.error.HTTPError):
            same_origin.redirect_request(req, None, 302, "Found", {}, "https://evil.example.net/steal")
        with self.assertRaises(urllib.error.HTTPError):
            same_origin.redirect_request(req, None, 302, "Found", {}, "http://api.example.com/v2/pods")

        https_only = mod.HTTPSOnlyRedirectHandler()
        pub_req = urllib.request.Request("https://github.com/faberlang/releases/download/faber-edge/a.sha256")
        with self.assertRaises(urllib.error.HTTPError):
            https_only.redirect_request(pub_req, None, 302, "Found", {}, "http://cdn.example.net/a.sha256")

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

    def test_deadline_and_bounded_read(self) -> None:
        mod = load_module()
        with self.assertRaises(TimeoutError):
            mod.remaining_time(time.monotonic() - 1.0)
        with self.assertRaises(TimeoutError):
            mod.bounded_sleep(5.0, time.monotonic() + 0.5)
        with self.assertRaises(TimeoutError):
            mod.read_response_bounded(io.BytesIO(b"hello"), deadline=time.monotonic() - 1.0)
        self.assertEqual(mod.read_response_bounded(io.BytesIO(b"hello"), deadline=time.monotonic() + 5.0), b"hello")

    def test_teardown_reports_unconfirmed_on_unresolved_create_when_inventory_fails(self) -> None:
        mod = load_module()
        with mock.patch.object(mod, "list_pods", side_effect=RuntimeError("network down")):
            ok, rem = mod.teardown_all(
                "https://api.example.com",
                ("https", "api.example.com", 443),
                "tok",
                [],
                uncertain_create_names={"faber-cluster-hom-r1-n0"},
                cleanup_budget_s=0.2,
            )
        self.assertFalse(ok)
        self.assertIn("unresolved:faber-cluster-hom-r1-n0", rem)


if __name__ == "__main__":
    unittest.main()
