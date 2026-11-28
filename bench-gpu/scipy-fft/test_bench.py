"""Fast parser, receipt-summary and power-state checks; never launch benchmarks."""
from __future__ import annotations

from contextlib import redirect_stdout
import importlib.util
import io
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import analytic

import metadata
from bench import (
    _process_command,
    parse_stdout,
    peak_rss_bytes,
    render_report,
    run_one,
    summarize,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TEST_TARGET = ROOT / "target" / "scipy-fft" / "test-bench"


class PowerParsingTests(unittest.TestCase):
    def test_ac_power(self):
        parsed = metadata.classify_power(
            "Now drawing from 'AC Power'\n-InternalBattery-0 (id=1)\t100%; charged"
        )
        self.assertEqual(parsed, {"state": "ac", "battery_percent": 100, "known": True})

    def test_battery_power(self):
        parsed = metadata.classify_power(
            "Now drawing from 'Battery Power'\n-InternalBattery-0 (id=1)\t72%; discharging"
        )
        self.assertEqual(parsed, {"state": "battery", "battery_percent": 72, "known": True})

    def test_unknown_power_is_not_guessed(self):
        parsed = metadata.classify_power("-InternalBattery-0: (no batteries attached)")
        self.assertFalse(parsed["known"])
        self.assertEqual(parsed["state"], "unknown")

    def test_failed_power_command_is_unknown_even_with_ac_text(self):
        result = SimpleNamespace(
            stdout="Now drawing from 'AC Power'\n", stderr="", returncode=1
        )
        with patch("metadata.subprocess.run", return_value=result):
            state = metadata.power_state()
        self.assertFalse(state["known"])
        self.assertEqual(state["state"], "unknown")

    def test_stable_power_requires_known_equal_edges(self):
        ac = {"known": True, "state": "ac"}
        battery = {"known": True, "state": "battery"}
        unknown = {"known": False, "state": "unknown"}
        self.assertEqual(metadata.power_is_stable(ac, ac), (True, None))
        self.assertFalse(metadata.power_is_stable(ac, battery)[0])
        self.assertFalse(metadata.power_is_stable(unknown, unknown)[0])


class StdoutParserTests(unittest.TestCase):
    def parse(self, text):
        TEST_TARGET.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=TEST_TARGET, delete=False
        ) as stream:
            path = Path(stream.name)
            stream.write(text)
        try:
            return parse_stdout(path, batch=1, length=2, windows=2)
        finally:
            path.unlink()

    def valid_output(self):
        return (
            "F,0.01\nT,0,0.02\nT,1,0.03\nC,-1\n"
            "0,0,3,0\n0,1,-1,0\n"
        )

    def test_parses_timings_touch_and_complete_output(self):
        timings, values = self.parse(self.valid_output())
        self.assertEqual(timings["coefficient_count"], 2)
        self.assertEqual(timings["touch"], -1.0)
        self.assertEqual(timings["warm_workload_seconds"], {"0": 0.02, "1": 0.03})
        np.testing.assert_array_equal(values, np.array([[3 + 0j, -1 + 0j]]))

    def test_rejects_missing_coefficient(self):
        text = self.valid_output().replace("0,1,-1,0\n", "")
        with self.assertRaisesRegex(ValueError, "coefficients"):
            self.parse(text)

    def test_rejects_reordered_or_duplicate_coefficient(self):
        text = self.valid_output().replace("0,0,3,0\n0,1,-1,0", "0,1,-1,0\n0,0,3,0")
        with self.assertRaisesRegex(ValueError, "order"):
            self.parse(text)

    def test_rejects_nonfinite_coefficient(self):
        with self.assertRaisesRegex(ValueError, "non-finite"):
            self.parse(self.valid_output().replace("0,0,3,0", "0,0,nan,0"))

    def test_rejects_duplicate_timing_marker(self):
        text = self.valid_output().replace("T,1,0.03", "T,0,0.03")
        with self.assertRaisesRegex(ValueError, "duplicate T index"):
            self.parse(text)

    def test_rejects_nonzero_based_timing_indices(self):
        text = self.valid_output().replace("T,0,0.02\nT,1,0.03", "T,1,0.02\nT,2,0.03")
        with self.assertRaisesRegex(ValueError, "zero-based"):
            self.parse(text)

    def test_rejects_wrong_consumption_scalar(self):
        with self.assertRaisesRegex(ValueError, "expected consumed value"):
            self.parse(self.valid_output().replace("C,-1", "C,0"))

    def test_rejects_nonpositive_or_nonfinite_timing(self):
        for invalid in ("0", "-0.1", "nan", "inf"):
            with self.subTest(invalid=invalid):
                text = self.valid_output().replace("T,0,0.02", f"T,0,{invalid}")
                with self.assertRaisesRegex(ValueError, "finite and positive"):
                    self.parse(text)

    def test_parses_macos_time_resident_set_line(self):
        TEST_TARGET.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=TEST_TARGET, delete=False
        ) as stream:
            path = Path(stream.name)
            stream.write(
                " 123456 maximum resident set size\n"
                " 0 average shared memory size\n"
            )
        try:
            self.assertEqual(peak_rss_bytes(path), 123456)
        finally:
            path.unlink()

    def test_parses_explicit_kilobyte_resident_set_line(self):
        TEST_TARGET.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=TEST_TARGET, delete=False
        ) as stream:
            path = Path(stream.name)
            stream.write("maximum resident set size (kbytes): 120\n")
        try:
            self.assertEqual(peak_rss_bytes(path), 120 * 1024)
        finally:
            path.unlink()


class SummaryTests(unittest.TestCase):
    def test_summarizes_only_valid_same_power_pairs(self):
        def sample(pair, competitor, seconds, power="ac", valid=True):
            return {
                "pair": pair,
                "competitor": competitor,
                "measurement_valid": valid,
                "power_state": power,
                "timings": {
                    "first_workload_seconds": seconds * 2,
                    "warm_workload_seconds": {"0": seconds, "1": seconds * 2},
                },
                "peak_rss_bytes": 1024,
            }

        result = summarize([
            sample(0, "faber", 1.0), sample(0, "scipy", 2.0),
            sample(1, "faber", 1.0, power="ac"), sample(1, "scipy", 4.0, power="battery"),
            sample(2, "faber", 100.0, valid=False), sample(2, "scipy", 200.0, valid=False),
        ], windows=2)
        self.assertEqual(
            result["by_competitor"]["faber"]["by_power_state"]["ac"]["valid_processes"], 2
        )
        self.assertEqual(result["paired_warm_ratio"]["paired_window_count"], 2)
        self.assertEqual(result["paired_warm_ratio"]["median"], 0.5)
        self.assertEqual(
            result["paired_warm_ratio"]["stratified_by_power_state"]["battery"]["paired_window_count"],
            0,
        )
        self.assertFalse(result["paired_warm_ratio"]["pooled_across_power_sources"])


class RunOneIntegrationTests(unittest.TestCase):
    def test_mocked_process_parses_and_checks_full_output(self):
        inputs = analytic.make_input(1, 2)
        expected = analytic.reference(1, 2)
        output = ["F,0.01", "T,0,0.02", "C,-0.5"]
        output.extend(
            f"0,{column},{value.real:.17g},{value.imag:.17g}"
            for column, value in enumerate(expected[0])
        )
        ac = {"source": "test", "raw": "AC", "returncode": 0,
              "state": "ac", "known": True}

        class FinishedProcess:
            pid = 123

            def __init__(self, command, **kwargs):
                kwargs["stdout"].write(("\n".join(output) + "\n").encode())

            def wait(self, timeout):
                return 0

        target = ROOT / "target" / "scipy-fft"
        with tempfile.TemporaryDirectory(dir=target) as directory:
            log_dir = Path(directory)
            with (
                patch("bench.subprocess.Popen", FinishedProcess),
                patch("bench.metadata.power_state", side_effect=[ac, ac]),
                patch("bench.metadata.load_average", return_value=[0.1, 0.1, 0.1]),
                patch("bench.metadata.process_priority_nice", return_value=0),
            ):
                sample = run_one(
                    "faber", 0, 0, ["fake-worker"], 1, 2, 1, 1,
                    inputs, expected, log_dir, time.monotonic() + 30,
                )

        self.assertTrue(sample["measurement_valid"])
        self.assertTrue(sample["output_valid"])
        self.assertEqual(sample["timings"]["touch"], -0.5)
        self.assertEqual(sample["output_check"]["coefficient_count"], 2)

    def test_worker_arguments_reach_both_process_commands(self):
        input_path = Path("target/scipy-fft/input.txt")
        self.assertEqual(
            _process_command("faber", Path("native"), input_path, 3, 2, 4),
            ["native", str(input_path), "3", "2", "4"],
        )
        self.assertEqual(
            _process_command("scipy", Path("python"), input_path, 3, 2, 4),
            ["python", str(HERE / "baseline/worker.py"), str(input_path), "3", "2", "4"],
        )

    def test_scipy_worker_cli_passes_workers_to_fft(self):
        baseline_path = str(HERE / "baseline")
        with patch.object(sys, "path", [baseline_path, *sys.path]):
            run_spec = importlib.util.spec_from_file_location(
                "run", HERE / "baseline/run.py",
            )
            baseline_run = importlib.util.module_from_spec(run_spec)
            with patch.dict(sys.modules, {"run": baseline_run}):
                run_spec.loader.exec_module(baseline_run)
                worker_spec = importlib.util.spec_from_file_location(
                    "scipy_fft_baseline_worker", HERE / "baseline/worker.py",
                )
                worker = importlib.util.module_from_spec(worker_spec)
                worker_spec.loader.exec_module(worker)

                with tempfile.TemporaryDirectory() as directory:
                    input_path = Path(directory) / "input.txt"
                    input_path.write_text("1\n2\n1\n2\n", encoding="ascii")
                    observed_calls = []

                    def fake_fft(values, **kwargs):
                        observed_calls.append((values.dtype, kwargs["workers"]))
                        return np.asarray([[1.0 + 0.0j, 2.0 + 0.0j]])

                    with patch.object(baseline_run, "fft", side_effect=fake_fft):
                        with redirect_stdout(io.StringIO()):
                            worker.main([str(input_path), "0", "1", "4"])
                            worker.main([str(input_path), "0", "1"])
                    self.assertEqual(
                        observed_calls,
                        [(np.dtype("float64"), 4), (np.dtype("float64"), 1)],
                    )
                    with self.assertRaisesRegex(ValueError, "workers must be one of"):
                        worker.main([str(input_path), "0", "1", "3"])

    def test_budget_exhaustion_sample_renders_report(self):
        target = ROOT / "target" / "scipy-fft"
        with tempfile.TemporaryDirectory(dir=target) as directory:
            sample = run_one(
                "faber", 0, 0, ["not-started"], 1, 2, 1, 1,
                None, None, Path(directory), time.monotonic() - 1,
                workers=2, faber_actual_workers=1,
            )
            self.assertTrue(sample["not_started_due_budget"])
            self.assertIsNone(sample["power_before"])
            summary = summarize([sample], windows=1)
            report = render_report({
                "size": {"name": "smoke", "batch": 1, "length": 2},
                "completed_utc": "test",
                "quality": {
                    "run_class": "exploratory", "final_claim_eligible": False,
                    "quiet_reserved": True, "load_check_passed": False,
                    "reasons": ["invocation budget exhausted"],
                },
                "input": {"seed": 20261101},
                "summary": summary,
                "samples": [sample],
                "source": {"commit": "test", "integration_commit": "test", "dirty": True},
                "native": {
                    "compiler_sha256": "c", "compiler_version": "test",
                    "native_executable_sha256": "n", "generated_rust_sha256": "g",
                    "build_steps": [], "build_profile": "release",
                    "build_environment": {}, "benchmark_environment_rust_flags": {},
                    "build_toolchain": {}, "cargo_lock_sha256": "lock",
                },
                "host": {
                    "cpu_model": "test", "platform": "test", "logical_cpu_count": 1,
                    "physical_memory_bytes": 1024, "load_average_1_5_15": [0, 0, 0],
                    "thread_environment": {},
                },
                "dependencies": {
                    "python": "3.12.15 test", "numpy": "test", "scipy": "test",
                    "threadpools": {"status": "unknown"},
                    "native_dependency_config": "test config",
                },
                "run": {
                    "pass_class": "parallel",
                    "requested_compute_workers": 2,
                    "faber_actual_compute_workers": 1,
                    "scipy_requested_workers": 2,
                    "faber_thread_budget_definition": (
                        "actual=min(batch, requested); main plus route-handler threads"
                    ),
                    "faber_auxiliary_router_threads": (
                        "unknown; not sampled and excluded from the compute-worker budget"
                    ),
                    "scipy_actual_worker_threads": "unknown; child-process thread count not sampled",
                    "rounds": 1, "windows": 1, "repetitions": 1,
                    "invocation_budget_seconds": 30,
                },
                "pass_class": "parallel",
                "measurement_boundary": {
                    "faber_parallel_route": "native Rust direct single-thread transform",
                },
                "receipt_path": "target/receipt.json",
                "log_directory": "target/logs",
            })
        self.assertIn("not_started → unknown", report)
        self.assertIn("Invalid process samples", report)
        self.assertIn("parallel pass", report)
        self.assertIn("requested compute workers: 2", report)
        self.assertIn("Faber actual compute workers: 1", report)
        self.assertIn("SciPy workers parameter: 2", report)
        self.assertIn("auxiliary router thread count is unknown", report)
        self.assertIn("--workers 2", report)


if __name__ == "__main__":
    unittest.main()
