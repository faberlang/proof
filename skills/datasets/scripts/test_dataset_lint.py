#!/usr/bin/env python3
"""Unit tests for skills/datasets/scripts/dataset-lint.py."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().parent / "dataset-lint.py"
SPEC = importlib.util.spec_from_file_location("dataset_lint", SCRIPT_PATH)
assert SPEC and SPEC.loader
dataset_lint = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(dataset_lint)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class DatasetLintTests(unittest.TestCase):
    def make_valid_fixture(self, root: Path) -> tuple[Path, Path]:
        run_dir = root / "simulations" / "demo" / "runs" / "2026-12-07-v1.33.0"
        run_dir.mkdir(parents=True)
        run_file = run_dir / "rtx5070.json"
        run_bytes = json.dumps({"schema": "demo-v1", "step_ms": 1.25}).encode("utf-8") + b"\n"
        run_file.write_bytes(run_bytes)
        run_sha = sha256_bytes(run_bytes)

        ds_dir = root / "datasets" / "demo-bench"
        (ds_dir / "data" / "summary").mkdir(parents=True)
        (ds_dir / "data" / "summary" / "test.jsonl").write_text(
            json.dumps(
                {
                    "workload": "demo",
                    "step_ms": 1.25,
                    "partitions": 1,
                    "verified": True,
                    "raw_receipt": "simulations/demo/runs/2026-12-07-v1.33.0/rtx5070.json",
                }
            )
            + "\n"
            + json.dumps(
                {
                    "workload": "demo",
                    "step_ms": 2,
                    "partitions": 8,
                    "verified": True,
                    "raw_receipt": "simulations/demo/runs/2026-12-07-v1.33.0/rtx5070.json",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        (ds_dir / "manifest.toml").write_text(
            f"""schema_version = 1
dataset_id = "faberlang/demo-bench"
version = "v1.33.0"
faber_release = "faber-v1.33.0"
license = "cc-by-4.0"

[[source_runs]]
workload = "demo"
tier = "rtx5070"
path = "simulations/demo/runs/2026-12-07-v1.33.0/rtx5070.json"
sha256 = "{run_sha}"
raw_dest = "raw/2026-12-07-v1.33.0/demo/rtx5070.json"
""",
            encoding="utf-8",
        )
        (ds_dir / "README.md").write_text(
            """---
pretty_name: "Demo Benchmark Receipts"
license: cc-by-4.0
tags:
  - benchmarks
  - faber
configs:
  - config_name: summary
    default: true
    data_files:
      - split: test
        path: data/summary/test.jsonl
---

# Demo Benchmark Receipts

Clean benchmark summary.
""",
            encoding="utf-8",
        )

        staged = root / "staged-demo"
        (staged / "data" / "summary").mkdir(parents=True)
        (staged / "raw" / "2026-12-07-v1.33.0" / "demo").mkdir(parents=True)
        for rel in ("README.md", "manifest.toml", "data/summary/test.jsonl"):
            (staged / rel).write_bytes((ds_dir / rel).read_bytes())
        (staged / "raw/2026-12-07-v1.33.0/demo/rtx5070.json").write_bytes(run_bytes)
        sums = []
        for p in sorted(staged.rglob("*")):
            if p.is_file():
                rel = p.relative_to(staged).as_posix()
                sums.append(f"{sha256_bytes(p.read_bytes())}  {rel}")
        (staged / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
        return ds_dir, staged

    def test_valid_dataset_and_staged_bundle_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_dir, staged = self.make_valid_fixture(root)
            rc = dataset_lint.main(
                ["--dataset-dir", str(ds_dir), "--repo-root", str(root), "--staged-dir", str(staged)]
            )
            self.assertEqual(rc, 0)

    def test_mixed_column_types_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_dir, _ = self.make_valid_fixture(root)
            split = ds_dir / "data" / "summary" / "test.jsonl"
            split.write_text(
                '{"workload": "demo", "step_ms": 1.25, "raw_receipt": "simulations/demo/runs/2026-12-07-v1.33.0/rtx5070.json"}\n'
                '{"workload": "demo", "step_ms": "OOM", "raw_receipt": "simulations/demo/runs/2026-12-07-v1.33.0/rtx5070.json"}\n',
                encoding="utf-8",
            )
            rc = dataset_lint.main(["--dataset-dir", str(ds_dir), "--repo-root", str(root)])
            self.assertEqual(rc, 1)

    def test_nested_object_column_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_dir, _ = self.make_valid_fixture(root)
            split = ds_dir / "data" / "summary" / "test.jsonl"
            split.write_text(
                '{"workload": "demo", "nested": {"a": 1}, "raw_receipt": "simulations/demo/runs/2026-12-07-v1.33.0/rtx5070.json"}\n',
                encoding="utf-8",
            )
            rc = dataset_lint.main(["--dataset-dir", str(ds_dir), "--repo-root", str(root)])
            self.assertEqual(rc, 1)

    def test_non_finite_float_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_dir, _ = self.make_valid_fixture(root)
            split = ds_dir / "data" / "summary" / "test.jsonl"
            split.write_text(
                '{"workload": "demo", "step_ms": NaN, "raw_receipt": "simulations/demo/runs/2026-12-07-v1.33.0/rtx5070.json"}\n',
                encoding="utf-8",
            )
            rc = dataset_lint.main(["--dataset-dir", str(ds_dir), "--repo-root", str(root)])
            self.assertEqual(rc, 1)

    def test_bad_source_sha256_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_dir, _ = self.make_valid_fixture(root)
            manifest = ds_dir / "manifest.toml"
            manifest.write_text(
                manifest.read_text(encoding="utf-8").replace('sha256 = "', 'sha256 = "0000'[:-4]),
                encoding="utf-8",
            )
            # Corrupt the first hex digit cleanly
            text = manifest.read_text(encoding="utf-8")
            corrupted = text.replace('sha256 = "', 'sha256 = "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff" # ')
            manifest.write_text(corrupted, encoding="utf-8")
            rc = dataset_lint.main(["--dataset-dir", str(ds_dir), "--repo-root", str(root)])
            self.assertEqual(rc, 1)

    def test_staged_checksum_mismatch_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_dir, staged = self.make_valid_fixture(root)
            (staged / "README.md").write_text(
                (staged / "README.md").read_text(encoding="utf-8") + "\nExtra line.\n",
                encoding="utf-8",
            )
            rc = dataset_lint.main(
                ["--dataset-dir", str(ds_dir), "--repo-root", str(root), "--staged-dir", str(staged)]
            )
            self.assertEqual(rc, 1)

    def test_local_path_leak_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_dir, _ = self.make_valid_fixture(root)
            readme = ds_dir / "README.md"
            leaked = "/" + "Users" + "/alice/work/file.json"
            readme.write_text(readme.read_text(encoding="utf-8") + f"\nBuilt from {leaked}\n", encoding="utf-8")
            rc = dataset_lint.main(["--dataset-dir", str(ds_dir), "--repo-root", str(root)])
            self.assertEqual(rc, 1)


if __name__ == "__main__":
    unittest.main()
