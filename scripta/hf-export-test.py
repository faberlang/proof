#!/usr/bin/env python3
"""Regression tests for scripta/hf-export corpus-ramp normalization."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import unittest
from pathlib import Path

HF_EXPORT = Path(__file__).resolve().parent / "hf-export"


def load_hf_export():
    loader = importlib.machinery.SourceFileLoader("hf_export", str(HF_EXPORT))
    spec = importlib.util.spec_from_loader("hf_export", loader)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


class HfExportCorpusRampTest(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = load_hf_export()

    def test_mxfp8_forms_1_to_3_recompute_bandwidth_and_pct_peak(self) -> None:
        doc = {
            "date": "2026-12-08",
            "faber_version": "1.33.0",
            "commit": "abc1234",
            "device": "metal",
            "hardware": "Apple M5 Max",
            "suite": "inference",
            "peak_gbps": 546.0,
            "cases": {
                "mxfp8-mxfp4-linear 0": {
                    "status": "pass",
                    "unit_ms": 0.024,
                    "bytes_per_unit": 8_945_664,
                    "gb_per_s": 372.7,
                    "pct_peak": 68.3,
                },
                "mxfp8-mxfp4-linear 1": {
                    "status": "pass",
                    "unit_ms": 0.0523,
                    "bytes_per_unit": 8_945_664,
                    "gb_per_s": 171.0,
                    "pct_peak": 31.3,
                },
                "mxfp8-mxfp4-linear 2": {
                    "status": "pass",
                    "unit_ms": 0.0491,
                    "bytes_per_unit": 8_945_664,
                    "gb_per_s": 182.2,
                    "pct_peak": 33.4,
                },
                "mxfp8-mxfp4-linear 3": {
                    "status": "pass",
                    "unit_ms": 0.1599,
                    "bytes_per_unit": 8_945_664,
                    "gb_per_s": 55.9,
                    "pct_peak": 10.2,
                },
                "mxfp8-mxfp4-linear 9": {
                    "status": "pass",
                    "unit_ms": 0.05,
                    "bytes_per_unit": 8_945_664,
                    "gb_per_s": 178.9,
                    "pct_peak": 32.8,
                },
            },
        }
        rows = self.mod._normalize_corpus_ramp(doc, Path("ramp.json"), "deadbeef")
        by_form = {r["form"]: r for r in rows}

        self.assertEqual(by_form[0]["bytes_per_unit"], 8_945_664)
        self.assertEqual(by_form[0]["real_gbps"], 372.7)
        self.assertEqual(by_form[0]["pct_peak"], 68.3)

        self.assertEqual(by_form[1]["bytes_per_unit"], 17_334_272)
        self.assertEqual(by_form[1]["real_gbps"], round(17_334_272 / 0.0000523 / 1e9, 1))
        self.assertEqual(by_form[1]["pct_peak"], round((by_form[1]["real_gbps"] / 546.0) * 100.0, 1))

        self.assertEqual(by_form[2]["bytes_per_unit"], 16_811_008)
        self.assertEqual(by_form[2]["real_gbps"], round(16_811_008 / 0.0000491 / 1e9, 1))
        self.assertEqual(by_form[2]["pct_peak"], round((by_form[2]["real_gbps"] / 546.0) * 100.0, 1))

        self.assertEqual(by_form[3]["bytes_per_unit"], 17_334_272)
        self.assertEqual(by_form[3]["real_gbps"], round(17_334_272 / 0.0001599 / 1e9, 1))
        self.assertEqual(by_form[3]["pct_peak"], round((by_form[3]["real_gbps"] / 546.0) * 100.0, 1))

        self.assertIsNone(by_form[9]["bytes_per_unit"])
        self.assertIsNone(by_form[9]["real_gbps"])
        self.assertIsNone(by_form[9]["pct_peak"])

    def test_mxfp8_form_1_without_peak_gbps_clears_stale_pct_peak(self) -> None:
        doc = {
            "device": "metal",
            "suite": "inference",
            "cases": {
                "mxfp8-mxfp4-linear 1": {
                    "status": "pass",
                    "unit_ms": 0.0523,
                    "bytes_per_unit": 8_945_664,
                    "gb_per_s": 171.0,
                    "pct_peak": 31.3,
                },
            },
        }
        rows = self.mod._normalize_corpus_ramp(doc, Path("ramp.json"), "deadbeef")
        self.assertEqual(rows[0]["bytes_per_unit"], 17_334_272)
        self.assertEqual(rows[0]["real_gbps"], round(17_334_272 / 0.0000523 / 1e9, 1))
        self.assertIsNone(rows[0]["pct_peak"])


if __name__ == "__main__":
    unittest.main()
