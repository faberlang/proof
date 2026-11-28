from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import checker

HERE = Path(__file__).resolve().parent


class CheckerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.input_path = HERE / "inputs" / "smoke.txt"
        self.config = checker.read_input(self.input_path)
        self.good = self.directory / "good.csv"
        checker._write_oracle(self.good, self.config)

    def test_independent_oracle_output_is_accepted(self) -> None:
        result = checker.check_files(self.good, None, self.input_path)
        self.assertEqual(result["actual_max_abs_error"], 0.0)

    def test_deliberately_wrong_result_is_rejected(self) -> None:
        wrong = self.directory / "wrong.csv"
        with self.good.open(newline="", encoding="utf-8") as source, wrong.open(
            "w", newline="", encoding="utf-8"
        ) as destination:
            reader = csv.reader(source)
            writer = csv.writer(destination, lineterminator="\n")
            writer.writerow(next(reader))
            first = next(reader)
            first[3] = repr(float(first[3]) + 0.5)
            writer.writerow(first)
            writer.writerows(reader)
        with self.assertRaisesRegex(ValueError, "differs"):
            checker.check_files(wrong, None, self.input_path)

    def test_missing_cell_is_rejected(self) -> None:
        missing = self.directory / "missing.csv"
        lines = self.good.read_text(encoding="utf-8").splitlines()
        missing.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "expected .* cells"):
            checker.check_files(missing, None, self.input_path)

    def test_duplicate_coordinate_is_rejected(self) -> None:
        duplicate = self.directory / "duplicate.csv"
        lines = self.good.read_text(encoding="utf-8").splitlines()
        lines[-1] = lines[1]
        duplicate.write_text("\n".join(lines) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate coordinate"):
            checker.check_files(duplicate, None, self.input_path)

    def test_nonfinite_value_is_rejected(self) -> None:
        bad = self.directory / "nonfinite.csv"
        lines = self.good.read_text(encoding="utf-8").splitlines()
        fields = next(csv.reader([lines[1]]))
        fields[3] = "nan"
        lines[1] = ",".join(fields)
        bad.write_text("\n".join(lines) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "invalid u concentration"):
            checker.check_files(bad, None, self.input_path)

    def test_input_rejects_unregistered_step_counts(self) -> None:
        invalid = self.directory / "invalid.txt"
        invalid.write_text("coupled 999 0.1 medium\n", encoding="ascii")
        with self.assertRaisesRegex(ValueError, "frozen deterministic fixture"):
            checker.read_input(invalid)


if __name__ == "__main__":
    unittest.main()
