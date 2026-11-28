import errno
import unittest
from copy import deepcopy

from reference import DIRECTORY, FILE, MemoryFilesystem
from reference.checker import evaluate_results, load_manifest, required_rows


def pinned_test_manifest():
    """Use explicitly synthetic pins so unit fixtures never imply real versions."""
    manifest = deepcopy(load_manifest())

    def pin(value):
        if isinstance(value, dict):
            return {key: pin(child) for key, child in value.items()}
        if value == "UNRESOLVED":
            return "TEST_ONLY"
        return value

    manifest["linux_dependencies"] = pin(manifest["linux_dependencies"])
    return manifest


TEST_MANIFEST = pinned_test_manifest()


def passing_rows(manifest=TEST_MANIFEST):
    rows = []
    for identity in required_rows(manifest):
        workload = next(item for item in manifest["workloads"] if item["id"] == identity["workload"])
        threshold = workload["minimum_rate_ratio"]
        rate = 100.0 if threshold is None else 100.0 * threshold
        rows.append({
            **identity,
            "correctness_pass": True,
            "repetitions": manifest["thresholds"]["minimum_repetitions"],
            "baseline_rate": 100.0,
            "faber_rate": rate,
            "baseline_p99_ms": 1.0,
            "faber_p99_ms": 2.0,
        })
    return rows


class ReferenceTraceTests(unittest.TestCase):
    def test_positional_offsets_short_read_and_truncate(self):
        filesystem = MemoryFilesystem()
        self.assertTrue(filesystem.apply({"op": "create", "path": "/file"})["ok"])
        opened = filesystem.apply({"op": "open", "path": "/file"})
        handle = opened["handle"]

        written = filesystem.apply({"op": "write", "handle": handle, "offset": 2, "data": b"xyz"})
        self.assertEqual(written, {"ok": True, "count": 3})
        read = filesystem.apply({"op": "read", "handle": handle, "offset": 1, "size": 8})
        self.assertEqual(read, {"ok": True, "data": b"\0xyz", "count": 4})
        eof = filesystem.apply({"op": "read", "handle": handle, "offset": 5, "size": 8})
        self.assertEqual(eof, {"ok": True, "data": b"", "count": 0})

        self.assertTrue(filesystem.apply({"op": "truncate", "handle": handle, "size": 3})["ok"])
        self.assertTrue(filesystem.apply({"op": "truncate", "handle": handle, "size": 5})["ok"])
        extended = filesystem.apply({"op": "read", "handle": handle, "offset": 0, "size": 8})
        self.assertEqual(extended["data"], b"\0\0x\0\0")

    def test_open_handle_pins_file_across_rename_and_unlink(self):
        filesystem = MemoryFilesystem()
        created = filesystem.apply({"op": "create", "path": "/before"})
        inode = created["inode"]
        handle = filesystem.apply({"op": "open", "path": "/before"})["handle"]
        filesystem.apply({"op": "write", "handle": handle, "offset": 0, "data": b"alive"})

        self.assertTrue(filesystem.apply({"op": "rename", "path": "/before", "new_path": "/after"})["ok"])
        self.assertEqual(filesystem.apply({"op": "open", "path": "/before"})["errno"], errno.ENOENT)
        self.assertEqual(filesystem.apply({"op": "read", "handle": handle, "offset": 0, "size": 5})["data"], b"alive")

        self.assertTrue(filesystem.apply({"op": "unlink", "path": "/after"})["ok"])
        self.assertEqual(filesystem.apply({"op": "open", "path": "/after"})["errno"], errno.ENOENT)
        self.assertEqual(filesystem.live_inode_count, 1)
        self.assertEqual(filesystem.open_handle_count, 1)
        self.assertEqual(filesystem.apply({"op": "write", "handle": handle, "offset": 5, "data": b"!"})["count"], 1)

        self.assertTrue(filesystem.apply({"op": "close", "handle": handle})["ok"])
        # the create entry still holds one kernel lookup reference
        self.assertEqual(filesystem.live_inode_count, 1)
        self.assertTrue(filesystem.apply({"op": "forget", "inode": inode, "count": 1})["ok"])
        self.assertEqual(filesystem.live_inode_count, 0)
        self.assertEqual(filesystem.open_handle_count, 0)
        self.assertEqual(filesystem.apply({"op": "read", "handle": handle, "offset": 0, "size": 1})["errno"], errno.EBADF)

    def test_rejects_negative_offsets_and_unknown_operations(self):
        filesystem = MemoryFilesystem()
        filesystem.apply({"op": "create", "path": "/file"})
        bad_offset = filesystem.apply({"op": "read", "path": "/file", "offset": -1, "size": 1})
        self.assertEqual(bad_offset["errno"], errno.EINVAL)
        unknown = filesystem.apply({"op": "fsync", "path": "/file"})
        self.assertEqual(unknown["errno"], errno.ENOSYS)

    def test_zero_byte_write_beyond_eof_does_not_extend_file(self):
        filesystem = MemoryFilesystem()
        filesystem.apply({"op": "create", "path": "/empty"})
        result = filesystem.apply({"op": "write", "path": "/empty", "offset": 100, "data": b""})
        self.assertEqual(result, {"ok": True, "count": 0})
        read = filesystem.apply({"op": "read", "path": "/empty", "offset": 0, "size": 200})
        self.assertEqual(read, {"ok": True, "data": b"", "count": 0})

    def test_mkdir_lookup_rmdir_and_notempty(self):
        filesystem = MemoryFilesystem()
        made = filesystem.apply({"op": "mkdir", "path": "/d"})
        self.assertTrue(made["ok"])
        self.assertEqual(filesystem.apply({"op": "mkdir", "path": "/d"})["errno"], errno.EEXIST)

        seen = filesystem.apply({"op": "lookup", "path": "/d"})
        self.assertEqual(seen["inode"], made["inode"])
        self.assertEqual(seen["kind"], DIRECTORY)
        again = filesystem.apply({"op": "lookup", "path": "/d"})
        self.assertEqual(again["inode"], made["inode"])  # one inode per path, not per lookup

        self.assertTrue(filesystem.apply({"op": "mkdir", "path": "/d/sub"})["ok"])
        nested = filesystem.apply({"op": "lookup", "path": "/d/sub"})
        self.assertEqual(nested["kind"], DIRECTORY)
        self.assertEqual(filesystem.apply({"op": "lookup", "path": "/d/missing"})["errno"], errno.ENOENT)

        self.assertEqual(filesystem.apply({"op": "rmdir", "path": "/d"})["errno"], errno.ENOTEMPTY)
        self.assertTrue(filesystem.apply({"op": "rmdir", "path": "/d/sub"})["ok"])
        self.assertEqual(filesystem.apply({"op": "lookup", "path": "/d/sub"})["errno"], errno.ENOENT)
        self.assertTrue(filesystem.apply({"op": "rmdir", "path": "/d"})["ok"])
        self.assertEqual(filesystem.apply({"op": "rmdir", "path": "/d"})["errno"], errno.ENOENT)
        self.assertEqual(filesystem.apply({"op": "unlink", "path": "/e"})["errno"], errno.ENOENT)

    def test_readdir_continuation_and_kinds(self):
        filesystem = MemoryFilesystem()
        filesystem.apply({"op": "mkdir", "path": "/big"})
        for name in ("n5", "n1", "n3"):
            filesystem.apply({"op": "create", "path": "/big/%s" % name})
        filesystem.apply({"op": "mkdir", "path": "/big/n2"})

        first = filesystem.apply({"op": "readdir", "path": "/big", "offset": 0, "limit": 2})
        self.assertEqual([entry["name"] for entry in first["entries"]], ["n1", "n2"])
        self.assertEqual(first["entries"][0]["kind"], FILE)
        self.assertEqual(first["entries"][1]["kind"], DIRECTORY)
        rest = filesystem.apply({"op": "readdir", "path": "/big", "offset": 2})
        self.assertEqual([entry["name"] for entry in rest["entries"]], ["n3", "n5"])
        end = filesystem.apply({"op": "readdir", "path": "/big", "offset": 4})
        self.assertEqual(end["entries"], [])
        past = filesystem.apply({"op": "readdir", "path": "/big", "offset": 40})
        self.assertEqual(past["entries"], [])
        self.assertEqual(filesystem.apply({"op": "readdir", "path": "/big/n1"})["errno"], errno.ENOTDIR)

    def test_rename_across_directories_and_replacement(self):
        filesystem = MemoryFilesystem()
        filesystem.apply({"op": "mkdir", "path": "/a"})
        filesystem.apply({"op": "mkdir", "path": "/b"})
        filesystem.apply({"op": "create", "path": "/a/f"})
        self.assertTrue(filesystem.apply({"op": "create", "path": "/b/g"})["ok"])
        g_handle = filesystem.apply({"op": "open", "path": "/b/g"})["handle"]
        filesystem.apply({"op": "write", "handle": g_handle, "offset": 0, "data": b"old"})

        self.assertTrue(filesystem.apply({"op": "rename", "path": "/a/f", "new_path": "/b/g"})["ok"])
        self.assertEqual(filesystem.apply({"op": "lookup", "path": "/a/f"})["errno"], errno.ENOENT)
        moved = filesystem.apply({"op": "open", "path": "/b/g"})
        data = filesystem.apply({"op": "read", "handle": moved["handle"], "offset": 0, "size": 4})
        self.assertEqual(data["data"], b"")  # the replaced file's data is gone

        filesystem.apply({"op": "mkdir", "path": "/b/dir"})
        self.assertEqual(
            filesystem.apply({"op": "rename", "path": "/b/g", "new_path": "/b/dir"})["errno"], errno.EISDIR)
        self.assertEqual(
            filesystem.apply({"op": "rename", "path": "/b/dir", "new_path": "/b/g"})["errno"], errno.ENOTDIR)
        self.assertEqual(
            filesystem.apply({"op": "rename", "path": "/b/dir", "new_path": "/b/dir/x"})["errno"], errno.EINVAL)

    def test_truncate_by_path_extends_with_zeros(self):
        filesystem = MemoryFilesystem()
        filesystem.apply({"op": "create", "path": "/f"})
        filesystem.apply({"op": "write", "path": "/f", "offset": 0, "data": b"abcdef"})
        self.assertTrue(filesystem.apply({"op": "truncate", "path": "/f", "size": 3})["ok"])
        short = filesystem.apply({"op": "read", "path": "/f", "offset": 0, "size": 8})
        self.assertEqual(short["data"], b"abc")
        self.assertTrue(filesystem.apply({"op": "truncate", "path": "/f", "size": 5})["ok"])
        grown = filesystem.apply({"op": "read", "path": "/f", "offset": 0, "size": 8})
        self.assertEqual(grown["data"], b"abc\0\0")

    def test_lookup_and_forget_lifetime(self):
        filesystem = MemoryFilesystem()
        inode = filesystem.apply({"op": "create", "path": "/f"})["inode"]
        filesystem.apply({"op": "lookup", "path": "/f"})
        self.assertEqual(filesystem.live_inode_count, 1)
        self.assertTrue(filesystem.apply({"op": "unlink", "path": "/f"})["ok"])
        # one reference from create and one from lookup keep the inode alive
        self.assertEqual(filesystem.live_inode_count, 1)
        self.assertTrue(filesystem.apply({"op": "forget", "inode": inode, "count": 1})["ok"])
        self.assertEqual(filesystem.live_inode_count, 1)
        self.assertTrue(filesystem.apply({"op": "forget", "inode": inode, "count": 1})["ok"])
        self.assertEqual(filesystem.live_inode_count, 0)
        # forgetting an unknown inode is not an error
        self.assertTrue(filesystem.apply({"op": "forget", "inode": 999, "count": 1})["ok"])

    def test_opendir_readdir_handle_lifecycle(self):
        filesystem = MemoryFilesystem()
        filesystem.apply({"op": "mkdir", "path": "/d"})
        opened = filesystem.apply({"op": "opendir", "path": "/d"})
        self.assertTrue(opened["ok"])
        handle = opened["handle"]
        self.assertEqual(filesystem.open_dir_handle_count, 1)
        self.assertEqual(filesystem.apply({"op": "readdir", "path": "/d"})["entries"], [])
        self.assertTrue(filesystem.apply({"op": "releasedir", "handle": handle})["ok"])
        self.assertEqual(filesystem.open_dir_handle_count, 0)
        self.assertEqual(filesystem.apply({"op": "releasedir", "handle": handle})["errno"], errno.EBADF)
        self.assertEqual(filesystem.apply({"op": "close", "handle": handle})["errno"], errno.EBADF)


class BenchmarkContractTests(unittest.TestCase):
    def test_complete_matrix_accepts_exact_thresholds(self):
        report = evaluate_results(passing_rows(), TEST_MANIFEST)
        self.assertTrue(report["row_results_passed"], report["failures"])
        self.assertTrue(report["environment_pins_resolved"])
        self.assertTrue(report["matrix_contract_passed"], report["failures"])
        self.assertEqual(report["rows_checked"], report["required_rows"])

    def test_missing_row_and_failed_performance_and_correctness_are_reported(self):
        rows = passing_rows()
        rows.pop()
        rows[0]["faber_rate"] = 1.0
        rows[1]["correctness_pass"] = False
        report = evaluate_results(rows, TEST_MANIFEST)
        codes = {failure["code"] for failure in report["failures"]}
        self.assertIn("missing_row", codes)
        self.assertIn("rate_below_target", codes)
        self.assertIn("correctness_failed", codes)
        self.assertFalse(report["row_results_passed"])
        self.assertFalse(report["matrix_contract_passed"])

    def test_zero_baseline_is_not_an_acceptance_ratio(self):
        rows = passing_rows()
        rows[0]["baseline_rate"] = 0
        report = evaluate_results(rows, TEST_MANIFEST)
        self.assertIn("invalid_baseline_rate", {failure["code"] for failure in report["failures"]})
        self.assertFalse(report["matrix_contract_passed"])

    def test_p99_over_target_and_too_few_repetitions_fail(self):
        rows = passing_rows()
        rows[0]["faber_p99_ms"] = 2.1
        rows[1]["repetitions"] = 4
        report = evaluate_results(rows, TEST_MANIFEST)
        codes = {failure["code"] for failure in report["failures"]}
        self.assertIn("p99_over_target", codes)
        self.assertIn("insufficient_repetitions", codes)
        self.assertFalse(report["matrix_contract_passed"])

    def test_duplicate_row_is_rejected(self):
        rows = passing_rows()
        rows.append(dict(rows[0]))
        report = evaluate_results(rows, TEST_MANIFEST)
        self.assertIn("duplicate_row", {failure["code"] for failure in report["failures"]})
        self.assertFalse(report["row_results_passed"])

    def test_synchronized_write_rate_is_diagnostic_only(self):
        rows = passing_rows()
        sync = next(row for row in rows if row["workload"] == "synchronized_write_4k")
        sync["faber_rate"] = 0.01
        report = evaluate_results(rows, TEST_MANIFEST)
        self.assertTrue(report["matrix_contract_passed"], report["failures"])
        self.assertIsNone(next(row for row in report["rows"] if row["row"]["workload"] == sync["workload"])["rate_ratio"])
        self.assertNotIn("rate_below_target", {failure["code"] for failure in report["failures"]})

    def test_unresolved_linux_dependencies_block_contract_pass(self):
        # The shipped benchmark.json carries resolved pins since the hub baseline build
        # (an open compiler item); mark one leaf UNRESOLVED again to prove an unresolved pin still blocks.
        manifest = deepcopy(load_manifest())
        manifest["linux_dependencies"]["fio"]["version"] = "UNRESOLVED"
        report = evaluate_results(passing_rows(), manifest)
        self.assertTrue(report["row_results_passed"])
        self.assertFalse(report["environment_pins_resolved"])
        self.assertFalse(report["matrix_contract_passed"])
        self.assertIn("unresolved_dependency", {failure["code"] for failure in report["failures"]})

    def test_shipped_linux_dependencies_are_resolved(self):
        report = evaluate_results(passing_rows(), load_manifest())
        self.assertTrue(report["environment_pins_resolved"], report["failures"])


if __name__ == "__main__":
    unittest.main()
