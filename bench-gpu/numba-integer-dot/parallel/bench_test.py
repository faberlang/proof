"""Focused validator and summary tests for the secondary benchmark runner."""
import sys
import unittest

sys.dont_write_bytecode = True

from bench import device_output, summarize, validate_device


class DeviceOutputTests(unittest.TestCase):
    def setUp(self):
        self.oracle = [31, -47]
        self.peak = 16384
        self.stats = {"device": {"runtime": {"peak_allocated_bytes": self.peak}}}
        self.output = "\n".join((
            "31", "-47", "SAMPLE,91", "31", "-47",
            "device: dispatched (measured)",
            f"device: peak allocated {self.peak} bytes",
        )) + "\n"

    def test_valid_numeric_protocol_and_matching_two_line_footer(self):
        self.assertEqual(device_output(self.output, self.oracle, 1, self.stats), [91])

    def test_rejects_unexpected_suffix(self):
        with self.assertRaisesRegex(ValueError, "statistics framing"):
            device_output(self.output + "extra\n", self.oracle, 1, self.stats)

    def test_rejects_corrupt_vector(self):
        corrupted = self.output.replace("-47", "-46", 1)
        with self.assertRaisesRegex(ValueError, "full output differs from arbitrary-precision oracle"):
            device_output(corrupted, self.oracle, 1, self.stats)

    def test_rejects_peak_footer_that_differs_from_stats(self):
        mismatched = self.output.replace(
            f"device: peak allocated {self.peak} bytes",
            "device: peak allocated 16385 bytes",
        )
        with self.assertRaisesRegex(ValueError, "statistics framing"):
            device_output(mismatched, self.oracle, 1, self.stats)


class DeviceValidationTests(unittest.TestCase):
    def test_shared_runtime_requires_budget_priorities_and_complete_launches(self):
        threads = 4
        partitions = 2
        stats = {
            "run": {"exit": 0},
            "device": {"runtime": {"cpu_partitions": {
                "workers": threads,
                "partitions": partitions,
                "worker_priorities": ["macos-qos=17,relative=0"] * threads,
                "memory_model": "shared",
                "launches": [
                    {"complete": True, "faulted": False},
                    {"complete": True, "faulted": False},
                ],
            }}},
        }
        result = validate_device(stats, threads, partitions, "shared")
        self.assertEqual(result["observed_workers"], threads)
        self.assertEqual(result["partitions"], partitions)
        self.assertEqual(len(result["worker_priorities"]), threads)

    def test_shared_runtime_rejects_bad_budget_priority_and_faulted_launch(self):
        def stats():
            return {
                "run": {"exit": 0},
                "device": {"runtime": {"cpu_partitions": {
                    "workers": 2,
                    "partitions": 1,
                    "worker_priorities": ["macos-qos=17,relative=0"] * 2,
                    "memory_model": "shared",
                    "launches": [{"complete": True, "faulted": False}],
                }}},
            }

        bad_budget = stats()
        bad_budget["device"]["runtime"]["cpu_partitions"]["workers"] = 1
        bad_priority = stats()
        bad_priority["device"]["runtime"]["cpu_partitions"]["worker_priorities"][1] = "unknown"
        bad_launch = stats()
        bad_launch["device"]["runtime"]["cpu_partitions"]["launches"][0]["faulted"] = True
        incomplete_launch = stats()
        incomplete_launch["device"]["runtime"]["cpu_partitions"]["launches"][0]["complete"] = False

        for invalid in (bad_budget, bad_priority, bad_launch, incomplete_launch):
            with self.subTest(stats=invalid), self.assertRaises(ValueError):
                validate_device(invalid, 2, 1, "shared")


class ClusterValidationTests(unittest.TestCase):
    compiler_hash = "a" * 64

    def cluster_stats(self, placement="private-process"):
        pids = (101, 202) if placement == "private-process" else (101, 101)
        workers = []
        for index in range(2):
            workers.append({
                "worker_id": f"worker-{index}",
                "threads": 2,
                "configured_threads": 2,
                "process_id": pids[index],
                "partitions": [{
                    "id": index,
                    "threads": 2,
                    "configured_threads": 2,
                    "worker_priorities": ["macos-qos=17,relative=0"] * 2,
                }],
                "completed_launches": [{"complete": True, "faulted": False}],
            })
        return {
            "run": {"exit": 0},
            "device": {
                "runtime": {},
                "cluster": {
                    "configured_workers": 2,
                    "global_partitions": 2,
                    "global_threads": 4,
                    "worker_image_sha256": self.compiler_hash,
                    "completed_logical_calls": 1,
                    "workers": workers,
                },
            },
        }

    def test_private_process_cluster_validates_live_receipts(self):
        stats = self.cluster_stats()
        result = validate_device(
            stats, 4, 2, "private-process", compiler_hash=self.compiler_hash
        )
        self.assertEqual(result["observed_workers"], 4)
        self.assertEqual(result["worker_endpoints"], 2)
        self.assertEqual(result["worker_processes"], 2)

    def test_private_local_cluster_accepts_shared_pid(self):
        stats = self.cluster_stats("private-local")
        result = validate_device(stats, 4, 2, "private-local", self.compiler_hash)
        self.assertEqual(result["worker_processes"], 1)

    def test_cluster_rejects_shared_pid_for_private_process(self):
        stats = self.cluster_stats()
        workers = stats["device"]["cluster"]["workers"]
        workers[1]["process_id"] = workers[0]["process_id"]
        with self.assertRaisesRegex(ValueError, "placement"):
            validate_device(stats, 4, 2, "private-process", self.compiler_hash)

    def test_cluster_rejects_duplicate_live_worker_identity(self):
        stats = self.cluster_stats()
        workers = stats["device"]["cluster"]["workers"]
        workers[1]["worker_id"] = workers[0]["worker_id"]
        with self.assertRaisesRegex(ValueError, "worker identities"):
            validate_device(stats, 4, 2, "private-process", self.compiler_hash)

    def test_cluster_rejects_image_budget_partition_priority_and_missing_work(self):
        cases = []

        wrong_image = self.cluster_stats()
        wrong_image["device"]["cluster"]["worker_image_sha256"] = "b" * 64
        cases.append((wrong_image, "worker image"))

        wrong_global_threads = self.cluster_stats()
        wrong_global_threads["device"]["cluster"]["global_threads"] = 2
        cases.append((wrong_global_threads, "global worker/partition/thread budget"))

        wrong_worker_threads = self.cluster_stats()
        wrong_worker_threads["device"]["cluster"]["workers"][0]["threads"] = 1
        cases.append((wrong_worker_threads, "live cluster worker threads"))

        missing_partition = self.cluster_stats()
        missing_partition["device"]["cluster"]["workers"][1]["partitions"][0]["id"] = 3
        cases.append((missing_partition, "partition coverage"))

        wrong_priority = self.cluster_stats()
        wrong_priority["device"]["cluster"]["workers"][0]["partitions"][0]["worker_priorities"][0] = "unknown"
        cases.append((wrong_priority, "utility priorities"))

        no_worker_completion = self.cluster_stats()
        no_worker_completion["device"]["cluster"]["workers"][1]["completed_launches"] = []
        cases.append((no_worker_completion, "completed work"))

        no_logical_calls = self.cluster_stats()
        no_logical_calls["device"]["cluster"]["completed_logical_calls"] = 0
        cases.append((no_logical_calls, "completed work"))

        for stats, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                validate_device(stats, 4, 2, "private-process", self.compiler_hash)


class SummaryTests(unittest.TestCase):
    @staticmethod
    def run_row(competitor, pair, samples, valid=True):
        return {
            "competitor": competitor,
            "pair": pair,
            "warm_nanoseconds": samples,
            "validity": {"valid": valid},
        }

    def complete_runs(self):
        return [
            self.run_row("faber", 0, [10, 12]),
            self.run_row("numba", 0, [5, 6]),
            self.run_row("faber", 1, [11, 13]),
            self.run_row("numba", 1, [4, 5]),
        ]

    def test_complete_rows_produce_ratio(self):
        result = summarize(self.complete_runs(), processes=2)
        self.assertEqual(result["classification"], "exploratory")
        self.assertEqual(result["competitors"]["faber"]["count"], 4)
        self.assertEqual(result["competitors"]["numba"]["count"], 4)
        self.assertEqual(result["faber_over_numba_median_time"], 2.3)

    def test_invalid_competitor_rows_are_excluded_and_remove_ratio(self):
        runs = self.complete_runs()
        runs[1]["validity"]["valid"] = False
        result = summarize(runs, processes=2)
        self.assertEqual(result["classification"], "invalid")
        self.assertEqual(result["competitors"]["faber"]["count"], 4)
        self.assertEqual(result["competitors"]["numba"]["count"], 2)
        self.assertNotIn("faber_over_numba_median_time", result)

    def test_missing_competitor_process_excludes_ratio(self):
        runs = self.complete_runs()[:-1]
        result = summarize(runs, processes=2)
        self.assertEqual(result["classification"], "invalid")
        self.assertEqual(result["competitors"]["faber"]["count"], 4)
        self.assertEqual(result["competitors"]["numba"]["count"], 2)
        self.assertNotIn("faber_over_numba_median_time", result)


if __name__ == "__main__":
    unittest.main()
