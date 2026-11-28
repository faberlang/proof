"""Source-budget checks for the prepared native async-generator packages."""
from pathlib import Path
import tempfile
import sys
import unittest

sys.dont_write_bytecode = True
from native_scale import producer_plan

ROOT = Path(__file__).resolve().parents[4]
TEST_ROOT = ROOT / "target/performance/numba-integer-dot/native-scale-tests"


class NativeProducerPlanTests(unittest.TestCase):
    def test_medium_and_large_packages_prove_each_supported_budget(self):
        for package_name in ("faber", "large"):
            package = Path(__file__).resolve().parents[0] / "native" / package_name
            for workers in (1, 2, 4, 8):
                with self.subTest(package=package_name, workers=workers):
                    plan = producer_plan(package, workers)
                    self.assertEqual(plan["source_verified_producers"], workers)
                    self.assertEqual(plan["producer_bindings"], [f"t{i}" for i in range(workers)])
                    self.assertTrue(plan["all_producers_start_before_consumption"])
                    self.assertEqual(plan["slab_yields_per_producer"], 1)

    @staticmethod
    def valid_source():
        return """\
fn slab_dot() async generator → list<i64> {
    yield partial
}

fn parallel_2() async → list<i64> {
    let _ t0 ← slab_dot(copy slab0, copy vector, length)
    let _ t1 ← slab_dot(copy slab1, copy vector, length)
    for from t0 let partial {
        result.extend(partial)
    }
    for from t1 let partial {
        result.extend(partial)
    }
}
"""

    def assert_rejected_source(self, source):
        TEST_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=TEST_ROOT) as temporary:
            package = Path(temporary) / "faber"
            (package / "src").mkdir(parents=True)
            (package / "faber.toml").write_text(
                '[package]\nname = "native-scale-plan-test"\n', encoding="utf-8"
            )
            source_path = package / "src/main.fab"
            source_path.write_text(source, encoding="utf-8")
            with self.assertRaises(ValueError):
                producer_plan(package, 2)

    def test_rejects_missing_producer(self):
        source = self.valid_source().replace(
            "    let _ t1 ← slab_dot(copy slab1, copy vector, length)\n", ""
        )
        self.assert_rejected_source(source)

    def test_rejects_reordered_producers(self):
        source = self.valid_source().replace(
            "    let _ t0 ← slab_dot(copy slab0, copy vector, length)\n"
            "    let _ t1 ← slab_dot(copy slab1, copy vector, length)\n",
            "    let _ t1 ← slab_dot(copy slab1, copy vector, length)\n"
            "    let _ t0 ← slab_dot(copy slab0, copy vector, length)\n",
        )
        self.assert_rejected_source(source)

    def test_rejects_producer_created_after_consumption_begins(self):
        source = self.valid_source().replace(
            "    let _ t1 ← slab_dot(copy slab1, copy vector, length)\n", ""
        ).replace(
            "    }\n    for from t1 let partial {\n",
            "    }\n    let _ t1 ← slab_dot(copy slab1, copy vector, length)\n"
            "    for from t1 let partial {\n",
        )
        self.assert_rejected_source(source)

    def test_rejects_no_slab_yield(self):
        self.assert_rejected_source(self.valid_source().replace("    yield partial\n", ""))

    def test_rejects_multiple_slab_yields(self):
        self.assert_rejected_source(
            self.valid_source().replace(
                "    yield partial\n", "    yield partial\n    yield partial\n"
            )
        )


if __name__ == "__main__":
    TEST_ROOT.mkdir(parents=True, exist_ok=True)
    unittest.main()
