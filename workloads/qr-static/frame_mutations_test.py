#!/usr/bin/env python3
"""Focused unit tests for deterministic frame mutation and receipt gating."""
import importlib.util
from pathlib import Path
import unittest

SPEC = importlib.util.spec_from_file_location("frame_mutations", Path(__file__).with_name("frame_mutations.py"))
frame_mutations = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(frame_mutations)


class FrameMutationTests(unittest.TestCase):
    def setUp(self):
        # 128 tiny, distinguishable grayscale frames; mutation indices match the fixed profile.
        self.frames = [bytes([index]) * 3 for index in range(128)]
        self.samples = b"".join(self.frames)

    def test_remove_and_append_have_exact_frame_indices_and_counts(self):
        removed = frame_mutations.mutate_gray(self.samples, 3, 1, "remove_one")
        self.assertEqual(len(removed), 127 * 3)
        self.assertEqual([removed[i:i + 3] for i in range(0, len(removed), 3)],
                         self.frames[:20] + self.frames[21:])
        appended = frame_mutations.mutate_gray(self.samples, 3, 1, "append_one")
        self.assertEqual(len(appended), 129 * 3)
        self.assertEqual(appended[-3:], self.frames[127])
        self.assertEqual(appended[:len(self.samples)], self.samples)

    def test_swap_is_adjacent_within_a_window(self):
        swapped = frame_mutations.mutate_gray(self.samples, 3, 1, "swap_adjacent")
        frames = [swapped[i:i + 3] for i in range(0, len(swapped), 3)]
        expected = list(self.frames)
        expected[20], expected[21] = expected[21], expected[20]
        self.assertEqual(frames, expected)
        self.assertEqual(len(frames), 128)

    def test_replacement_and_constant_gray_preserve_count(self):
        replaced = frame_mutations.mutate_gray(self.samples, 3, 1, "replace_one")
        frames = [replaced[i:i + 3] for i in range(0, len(replaced), 3)]
        expected = list(self.frames)
        expected[20] = expected[21]
        self.assertEqual(frames, expected)
        gray = frame_mutations.mutate_gray(self.samples, 3, 1, "constant_gray")
        frames = [gray[i:i + 3] for i in range(0, len(gray), 3)]
        expected = list(self.frames)
        expected[20] = bytes([128]) * 3
        self.assertEqual(frames, expected)
        self.assertEqual(len(frames), 128)

    def test_bad_lengths_indices_and_unknown_case_are_refused(self):
        with self.assertRaises(ValueError):
            frame_mutations.mutate_gray(b"bad", 2, 2, "remove_one")
        with self.assertRaises(ValueError):
            frame_mutations.mutate_gray(self.samples[:3], 3, 1, "swap_adjacent")
        with self.assertRaises(ValueError):
            frame_mutations.mutate_gray(self.samples, 3, 1, "unknown")

    def test_an_unexpected_outcome_cannot_make_a_receipt_accepted(self):
        expected = {name: "recovered_exact" for name in frame_mutations.CASE_SPECS}
        expected["remove_one"] = "adapter_frame_count_refusal"
        expected["append_one"] = "adapter_frame_count_refusal"
        cases = {}
        for name in frame_mutations.CASE_SPECS:
            if name in ("remove_one", "append_one"):
                native = {"outcome": "adapter_frame_count_refusal", "stage": "carrier-validation",
                          "category": "adapter_validation", "detail": "carrier frame count mismatch",
                          "argv": ["ffmpeg"], "return_status": 0, "log": "demux.log"}
                cases[name] = {"native": native, "oracle": None, "cross_decode_match": None}
            else:
                success = {"outcome": "recovered_exact", "bytes": 5, "sha256": "a" * 64,
                           "return_status": 0, "stage": "native-decode"}
                donor = dict(success, stage="oracle-decode")
                cases[name] = {"native": success, "oracle": donor, "cross_decode_match": True}
        control = {"native": {"outcome": "recovered_exact", "bytes": 5, "sha256": "a" * 64}}
        receipt = {"cases": cases, "positive_control": control}
        self.assertTrue(frame_mutations.mark_accepted(receipt, expected))
        cases["replace_one"]["native"]["outcome"] = "refused_child_exit"
        self.assertFalse(frame_mutations.mark_accepted(receipt, expected))
        self.assertFalse(receipt["accepted"])
        self.assertTrue(any("replace_one" in problem for problem in receipt["regression_problems"]))

    def test_unset_expectations_and_unstructured_refusals_fail(self):
        receipt = {"cases": {name: {"native": {"outcome": "recovered_exact"}}
                             for name in frame_mutations.CASE_SPECS},
                   "positive_control": {}}
        unset = {name: None for name in frame_mutations.CASE_SPECS}
        self.assertFalse(frame_mutations.mark_accepted(receipt, unset))
        self.assertTrue(receipt["regression_problems"])
        self.assertFalse(receipt["accepted"])


if __name__ == "__main__":
    unittest.main()
