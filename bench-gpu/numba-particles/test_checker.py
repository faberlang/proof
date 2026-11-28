import unittest

from checker import (check, check_measurement_durations, check_samples, parse_faber,
                     rejects_wrong_result)
from oracle import solve, solve_samples


class CheckerTests(unittest.TestCase):
    def test_independent_oracle_has_fixture_summary(self):
        result = solve(256, 0)
        self.assertEqual([result[f"m{i}"] for i in range(5)], [36, 96, 84, 2, 38])
        self.assertEqual(result["total_steps"], 99007)
        self.assertEqual([row["id"] for row in result["samples"]],
                         [0, 36, 72, 109, 145, 182, 218, 255])

    def test_sample_oracle_integrates_only_documented_indices(self):
        expected = solve_samples(256, 0)
        self.assertEqual([row["id"] for row in expected],
                         [0, 36, 72, 109, 145, 182, 218, 255])

    def test_checker_accepts_oracle_and_rejects_deliberately_wrong_output(self):
        expected = solve(256, 0)
        check(expected, expected, "oracle-self-check")
        self.assertTrue(rejects_wrong_result(expected, expected))

    def test_one_step_flip_passes_and_returns_both_step_counts(self):
        expected = solve_samples(256, 0)
        actual = [dict(row) for row in expected]
        actual[0]["steps"] += 1
        notes = check_samples(actual, expected, "synthetic")
        self.assertEqual(len(notes), 1)
        self.assertIn("sample 0", notes[0])
        self.assertIn(f"candidate {actual[0]['steps']}", notes[0])
        self.assertIn(f"expected {expected[0]['steps']}", notes[0])

    def test_fractional_sample_step_is_rejected(self):
        expected = solve_samples(256, 0)
        actual = [dict(row) for row in expected]
        actual[0]["steps"] += 0.5
        with self.assertRaisesRegex(ValueError, "not an integer"):
            check_samples(actual, expected, "fractional-step")

    def test_compiler_identity_captures_version_and_targets(self):
        import tempfile
        from pathlib import Path
        from scenario import _compiler_identity

        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / "fake-faber"
            binary.write_text("#!/usr/bin/env python3\n"
                              "import sys\n"
                              "if sys.argv[1] == '--version': print('faber test-version')\n"
                              "elif sys.argv[1] == 'targets': print('rust: yes\\nfaber: yes')\n")
            binary.chmod(0o755)
            self.assertEqual(_compiler_identity(binary), {
                "compiler_version": "faber test-version",
                "compiler_targets": "rust: yes\nfaber: yes",
            })

    def test_large_identical_reference_bytes_still_reject_corrupted_oracle_sample(self):
        import json
        import tempfile
        from pathlib import Path
        from perf_adapter import check_output

        particles = 1_048_576
        record = {"particles": particles, "first_id": 0,
                  "m0": particles, "m1": 0, "m2": 0, "m3": 0, "m4": 0,
                  "max_energy_drift": 0.0, "total_steps": 1000 * particles,
                  "samples": solve_samples(particles, 0)}
        record["samples"][0]["x"] += 0.1
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "output.json"
            reference = root / "reference.json"
            input_path = root / "input.txt"
            payload = json.dumps(record)
            output.write_text(payload)
            reference.write_text(payload)
            input_path.write_text(f"{particles} 1 0\n")
            with self.assertRaisesRegex(ValueError, "sample .* x error"):
                check_output(output, reference, input_path, "large")

    def test_one_off_wall_count_between_faber_and_numba_is_rejected(self):
        import json
        import tempfile
        from pathlib import Path
        from perf_adapter import check_output

        reference_record = solve(256, 0)
        actual = {**reference_record, "samples": [dict(row) for row in reference_record["samples"]],
                  "m0": reference_record["m0"] + 1,
                  "m1": reference_record["m1"] - 1}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "output.json"
            reference = root / "reference.json"
            input_path = root / "input.txt"
            output.write_text(json.dumps(actual))
            reference.write_text(json.dumps(reference_record))
            input_path.write_text("256 1 0\n")
            with self.assertRaisesRegex(ValueError, "m0"):
                check_output(output, reference, input_path, "medium")

    def test_nan_sample_step_is_rejected_before_skipping_other_sample_checks(self):
        expected = solve(256, 0)
        actual = {**expected, "samples": [dict(row) for row in expected["samples"]]}
        sample = actual["samples"][0]
        sample.update(steps=float("nan"), wall=float("nan"), x=float("nan"),
                      energy_error=float("nan"))

        with self.assertRaisesRegex(ValueError, "step difference"):
            check(actual, expected, "nan-step")

    def test_non_finite_sample_steps_are_rejected(self):
        expected = solve(256, 0)
        for index in range(len(expected["samples"])):
            for steps in (float("nan"), float("inf"), float("-inf")):
                with self.subTest(sample=index, steps=steps):
                    actual = {**expected, "samples": [dict(row) for row in expected["samples"]]}
                    actual["samples"][index]["steps"] = steps
                    with self.assertRaisesRegex(ValueError, "step difference"):
                        check(actual, expected, "non-finite-step")

    def test_sample_step_tolerance_is_preserved(self):
        expected = solve(256, 0)
        for difference in (-2, -1, 0, 1, 2):
            with self.subTest(difference=difference):
                actual = {**expected, "samples": [dict(row) for row in expected["samples"]]}
                actual["samples"][0]["steps"] += difference
                if abs(difference) <= 1:
                    check(actual, expected, "step-tolerance")
                else:
                    with self.assertRaisesRegex(ValueError, "step difference"):
                        check(actual, expected, "step-tolerance")

    def test_boundary_flip_does_not_hide_non_finite_sample_values(self):
        expected = solve(256, 0)
        for field, value in (("wall", float("nan")), ("x", float("nan")),
                             ("energy_error", float("inf"))):
            with self.subTest(field=field):
                actual = {**expected, "samples": [dict(row) for row in expected["samples"]]}
                actual["samples"][0]["steps"] += 1
                actual["samples"][0][field] = value
                with self.assertRaisesRegex(ValueError, "invalid wall class|not finite"):
                    check(actual, expected, "boundary-flip-corruption")

    def test_invalid_measurements_are_rejected(self):
        valid = {"numba_kernel_s": 0.001, "numba_process_wall_s": 1.0,
                 "faber_process_wall_s": 0.1}
        check_measurement_durations(valid)
        for field, value in (("numba_kernel_s", 0.0),
                             ("numba_process_wall_s", -1.0),
                             ("faber_process_wall_s", float("nan"))):
            bad = dict(valid, **{field: value})
            with self.subTest(field=field, value=value):
                with self.assertRaises(ValueError):
                    check_measurement_durations(bad)
        missing = dict(valid)
        del missing["faber_process_wall_s"]
        with self.assertRaises(ValueError):
            check_measurement_durations(missing)

    def test_faber_transcript_parser_rejects_bad_shape(self):
        with self.assertRaises(ValueError):
            parse_faber("summary,0,256,1000,36,96,84,2,38,0.0,99007\n")

    def test_faber_transcript_parser_reads_complete_fixture_contract(self):
        from pathlib import Path
        transcript = Path(__file__).with_name("fixtures").joinpath("magna-256.expected")
        result = parse_faber(transcript.read_text())
        check(result, solve(256, 0), "fixture")


if __name__ == "__main__":
    unittest.main()
