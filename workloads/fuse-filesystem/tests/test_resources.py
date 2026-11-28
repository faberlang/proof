"""Synthetic records only: these tests do not exercise a candidate or a mount."""

import unittest
from copy import deepcopy

from reference.resources import evaluate_resources, load_contract


MIB = 1024 * 1024
CONTRACT = load_contract()


def synthetic_receipt():
    counters = {field: policy.get("baseline", 0) for field, policy in CONTRACT["counters"].items()}
    counters.update(descriptors=6, workers=2, threads=4)

    def point(t_ms, rss=80 * MIB, requests=0, active=False):
        result = {"t_ms": t_ms, "daemon_rss_bytes": rss,
                  "daemon_peak_rss_bytes": 160 * MIB, "daemon_requests": requests,
                  "host_cached_bytes": 2**30, "host_sreclaimable_bytes": 2**28,
                  "host_shmem_bytes": 0, **counters}
        if active:
            result.update(descriptors=22, file_handles=16, inode_pins=32,
                          lookup_references=32, directory_handles=16, conversations=16,
                          workers=18, threads=36, inflight_requests=16)
        return result

    baseline = [point(t, rss=64 * MIB) for t in (0, 500, 1000)]
    cycles = []
    previous_end, requests = 1000, 0
    for i in range(15):
        start, end = previous_end + 100, previous_end + 200
        work = [point(start, requests=requests)]
        requests += CONTRACT["minimum_daemon_requests_per_cycle"]
        work.append(point(end, rss=96 * MIB, requests=requests, active=True))
        drain = [point(end + j * 100, rss=(80 + i % 2) * MIB, requests=requests) for j in range(51)]
        # Retained, unpinned cache objects are allowed, unlike live resources.
        for sample in drain:
            sample.update(cached_inodes=8192, cached_directory_entries=65536)
        cycles.append({"index": i + 1, "kind": "warmup" if i < 3 else "measured",
                       "work_completed": deepcopy(CONTRACT["work_per_cycle"]),
                       "work_end_ms": end, "work": work, "drain": drain})
        previous_end = end + 5000
    fields = (CONTRACT["memory_sample_fields"] + CONTRACT["cumulative_sample_fields"]
              + list(counters) + CONTRACT["diagnostic_sample_fields"])
    return {"schema_version": 1, "contract_id": "fuse-resource-v1",
            "fixture_id": "resource-tree-v1", "profile_id": "daemon_exercising",
            "evidence_kind": "synthetic", "source_identity": "TEST_ONLY",
            "build_identity": "TEST_ONLY", "host_identity": "TEST_ONLY",
            "correctness_pass": True,
            "counter_sources": {field: {"available": True, "source": "synthetic"} for field in fields},
            "baseline": baseline, "cycles": cycles}


def all_samples(receipt):
    yield from receipt["baseline"]
    for cycle in receipt["cycles"]:
        yield from cycle["work"]
        yield from cycle["drain"]


class ResourceContractTests(unittest.TestCase):
    def assert_incomplete(self, receipt, code):
        report = evaluate_resources(receipt)
        self.assertEqual(report["status"], "incomplete_evidence", report)
        self.assertFalse(report["resource_bounds_passed"])
        self.assertIn(code, {item["code"] for item in report["incomplete"]})

    def test_bounded_plateau_and_retained_caches_pass(self):
        report = evaluate_resources(synthetic_receipt())
        self.assertEqual(report["status"], "pass", report)
        self.assertTrue(report["evidence_complete"])
        self.assertTrue(report["resource_bounds_passed"])
        self.assertEqual(len(report["plateau"]["idle_bytes"]), 12)
        self.assertEqual(report["scope"], "supplied_samples_only")

    def test_monotonic_growth_fails_even_inside_range_and_peak_budget(self):
        receipt = synthetic_receipt()
        for i, cycle in enumerate(receipt["cycles"][3:]):
            for point in cycle["drain"]:
                point["daemon_rss_bytes"] = 80 * MIB + i * (MIB // 2)
        report = evaluate_resources(receipt)
        self.assertEqual(report["status"], "failed_bounds")
        self.assertTrue(report["evidence_complete"])
        self.assertIn("plateau_slope", {item["code"] for item in report["violations"]})
        self.assertLess(report["plateau"]["range_bytes"], 8 * MIB)

    def test_exact_memory_limits_are_inclusive(self):
        receipt = synthetic_receipt()
        for point in all_samples(receipt):
            point["daemon_peak_rss_bytes"] = 512 * MIB
        for cycle in receipt["cycles"]:
            for point in [cycle["work"][0], *cycle["drain"]]:
                point["daemon_rss_bytes"] = 128 * MIB  # exactly baseline + 64 MiB
        self.assertEqual(evaluate_resources(receipt)["status"], "pass")

    def test_transient_peak_budget_breach_fails_even_with_small_rss(self):
        receipt = synthetic_receipt()
        for point in all_samples(receipt):
            point["daemon_peak_rss_bytes"] = 512 * MIB + 1
        report = evaluate_resources(receipt)
        self.assertEqual(report["status"], "failed_bounds")
        self.assertIn("peak_memory", {item["code"] for item in report["violations"]})

    def test_every_live_resource_must_drain_by_deadline(self):
        for field, policy in CONTRACT["counters"].items():
            if policy["drain"] != "baseline":
                continue
            with self.subTest(field=field):
                receipt = synthetic_receipt()
                receipt["cycles"][-1]["drain"][-1][field] += 1
                report = evaluate_resources(receipt)
                self.assertEqual(report["status"], "failed_bounds")
                self.assertIn("resource_not_drained", {item["code"] for item in report["violations"]})

    def test_cache_and_live_peak_caps_are_not_exempt(self):
        for field, maximum in (("cached_inodes", 16384), ("cached_directory_entries", 131072),
                               ("conversations", 128), ("workers", 130), ("threads", 260)):
            with self.subTest(field=field):
                receipt = synthetic_receipt()
                receipt["cycles"][-1]["work"][-1][field] = maximum + 1
                report = evaluate_resources(receipt)
                self.assertEqual(report["status"], "failed_bounds")
                self.assertIn("resource_peak", {item["code"] for item in report["violations"]})

    def test_missing_counters_or_unavailable_sources_cannot_pass(self):
        for field in synthetic_receipt()["counter_sources"]:
            with self.subTest(field=field):
                receipt = synthetic_receipt()
                del receipt["cycles"][-1]["drain"][-1][field]
                self.assert_incomplete(receipt, "missing_counter")
        receipt = synthetic_receipt()
        receipt["counter_sources"]["inode_pins"]["available"] = False
        self.assert_incomplete(receipt, "missing_instrumentation")
        receipt = synthetic_receipt()
        del receipt["counter_sources"]["workers"]
        self.assert_incomplete(receipt, "missing_instrumentation")

    def test_insufficient_warmup_measured_work_or_drain_evidence(self):
        receipt = synthetic_receipt()
        receipt["cycles"].pop()
        self.assert_incomplete(receipt, "insufficient_or_extra_cycles")
        receipt = synthetic_receipt()
        receipt["cycles"][0]["kind"] = "measured"
        self.assert_incomplete(receipt, "invalid_cycle_identity")
        receipt = synthetic_receipt()
        receipt["cycles"][0]["work_completed"]["metadata_lifetime_sequences"] -= 1
        self.assert_incomplete(receipt, "incomplete_work")
        receipt = synthetic_receipt()
        receipt["cycles"][0]["drain"].pop()
        self.assert_incomplete(receipt, "insufficient_or_extra_drain_samples")
        receipt = synthetic_receipt()
        receipt["cycles"][0]["work"] = receipt["cycles"][0]["work"][:1]
        self.assert_incomplete(receipt, "insufficient_work_samples")

    def test_invalid_counter_types_and_values_are_incomplete(self):
        for value in (-1, True, 1.5, "0", None, float("nan"), float("inf")):
            with self.subTest(value=repr(value)):
                receipt = synthetic_receipt()
                receipt["cycles"][-1]["drain"][-1]["lookup_references"] = value
                self.assert_incomplete(receipt, "invalid_value")
        receipt = synthetic_receipt()
        receipt["cycles"][-1]["drain"][-1] = []
        self.assert_incomplete(receipt, "invalid_sample")
        self.assert_incomplete(None, "invalid_receipt")

    def test_timing_gaps_reordered_samples_and_watermark_regression(self):
        for collection, field, value, code in (
            ("drain", "t_ms", 0, "invalid_drain_timing"),
            ("work", "t_ms", 0, "invalid_work_timing"),
            ("drain", "daemon_peak_rss_bytes", 100 * MIB, "invalid_peak_watermark"),
            ("drain", "daemon_requests", 0, "invalid_request_counter"),
        ):
            with self.subTest(code=code):
                receipt = synthetic_receipt()
                receipt["cycles"][-1][collection][-1][field] = value
                self.assert_incomplete(receipt, code)
        receipt = synthetic_receipt()
        receipt["baseline"][1]["descriptors"] += 1
        self.assert_incomplete(receipt, "unstable_baseline")

    def test_scheduled_jitter_is_allowed_but_late_deadline_is_incomplete(self):
        receipt = synthetic_receipt()
        receipt["baseline"][1]["t_ms"] += 20
        for cycle in receipt["cycles"]:
            for j, point in enumerate(cycle["drain"][1:-1], start=1):
                point["t_ms"] += 20 if j % 2 else -20
            cycle["drain"][-1]["t_ms"] -= 20
        self.assertEqual(evaluate_resources(receipt)["status"], "pass")
        receipt = synthetic_receipt()
        receipt["cycles"][-1]["drain"][-1]["t_ms"] += 1
        self.assert_incomplete(receipt, "invalid_drain_timing")
        receipt = synthetic_receipt()
        receipt["cycles"][-1]["drain"][-3]["t_ms"] += 20
        receipt["cycles"][-1]["drain"][-1]["t_ms"] -= 40
        self.assert_incomplete(receipt, "insufficient_idle_confirmation_span")

    def test_range_and_retained_memory_bounds(self):
        receipt = synthetic_receipt()
        for i, cycle in enumerate(receipt["cycles"][3:]):
            for point in cycle["drain"]:
                point["daemon_rss_bytes"] = (80 * MIB + (17 * MIB // 4 if i == 5
                                                        else -17 * MIB // 4 if i == 6 else 0))
        report = evaluate_resources(receipt)
        self.assertIn("plateau_range", {item["code"] for item in report["violations"]})
        receipt = synthetic_receipt()
        receipt["cycles"][-1]["drain"][-1]["daemon_rss_bytes"] = 128 * MIB + 1
        report = evaluate_resources(receipt)
        self.assertIn("retained_memory", {item["code"] for item in report["violations"]})

    def test_known_violation_is_retained_alongside_incomplete_evidence(self):
        receipt = synthetic_receipt()
        del receipt["cycles"][-1]["drain"][-1]["inode_pins"]
        receipt["cycles"][-1]["drain"][-1]["file_handles"] = 1
        report = evaluate_resources(receipt)
        self.assertEqual(report["status"], "failed_bounds")
        self.assertFalse(report["evidence_complete"])
        self.assertFalse(report["resource_bounds_passed"])
        self.assertTrue(report["violations"])
        self.assertTrue(report["incomplete"])

    def test_missing_daemon_work_or_mismatched_profile_is_incomplete(self):
        receipt = synthetic_receipt()
        for point in all_samples(receipt):
            point["daemon_requests"] = 0
        self.assert_incomplete(receipt, "insufficient_daemon_work")
        receipt = synthetic_receipt()
        receipt["profile_id"] = "matched_warm_cache"
        self.assert_incomplete(receipt, "contract_mismatch")


if __name__ == "__main__":
    unittest.main()
