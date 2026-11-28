import importlib.util
from pathlib import Path
import subprocess
import unittest
from unittest.mock import Mock, patch


RUN_PATH = Path(__file__).resolve().parents[1] / "run.py"
SPEC = importlib.util.spec_from_file_location("fuse_filesystem_run", RUN_PATH)
run_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run_module)


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.which = patch.object(run_module.shutil, "which", return_value="/usr/bin/pkg-config")
        self.which.start()
        self.addCleanup(self.which.stop)
        self.pkg_version = patch.object(run_module, "run", return_value=("3.16.2\n", "", 0))
        self.mock_run = self.pkg_version.start()
        self.addCleanup(self.pkg_version.stop)

    def preflight(self, system, fuse_device=False):
        with patch.object(run_module.platform, "system", return_value=system), \
             patch.object(run_module.platform, "node", return_value="test-host"), \
             patch.object(run_module.platform, "platform", return_value="test-platform"), \
             patch.object(run_module.Path, "exists", autospec=True,
                          side_effect=lambda path: str(path) == "/dev/fuse" and fuse_device) as exists:
            result = run_module.preflight()
        return result, exists

    def test_linux_requires_dev_fuse_for_mounted_test(self):
        result, exists = self.preflight("Linux", fuse_device=False)
        self.assertTrue(result["adapter_build_available"])
        self.assertFalse(result["mounted_test_available"])
        self.assertEqual(result["default_backend"], "kernel")
        exists.assert_called_once()
        self.assertEqual(str(exists.call_args.args[0]), "/dev/fuse")
        self.mock_run.assert_called_once_with(["/usr/bin/pkg-config", "--modversion", "fuse3"], 5)

    def test_linux_with_dev_fuse_enables_mounted_test(self):
        result, _ = self.preflight("Linux", fuse_device=True)
        self.assertTrue(result["adapter_build_available"])
        self.assertTrue(result["mounted_test_available"])
        self.assertEqual(result["default_backend"], "kernel")

    def test_darwin_uses_fskit_and_does_not_require_dev_fuse_path(self):
        result, exists = self.preflight("Darwin", fuse_device=False)
        self.assertTrue(result["adapter_build_available"])
        self.assertTrue(result["mounted_test_available"])
        self.assertEqual(result["default_backend"], "fskit")
        exists.assert_not_called()

    def test_other_platform_does_not_probe_libfuse(self):
        result, exists = self.preflight("FreeBSD", fuse_device=True)
        self.assertFalse(result["adapter_build_available"])
        self.assertFalse(result["mounted_test_available"])
        self.assertEqual(result["default_backend"], "kernel")
        self.mock_run.assert_not_called()
        exists.assert_not_called()

    def test_missing_pkg_config_disables_build_and_mount(self):
        self.which.stop()
        with patch.object(run_module.shutil, "which", return_value=None), \
             patch.object(run_module.platform, "system", return_value="Darwin"), \
             patch.object(run_module.Path, "exists", autospec=True) as exists:
            result = run_module.preflight()
        self.assertFalse(result["adapter_build_available"])
        self.assertFalse(result["mounted_test_available"])
        self.assertEqual(result["libfuse_version"], None)
        self.mock_run.assert_not_called()
        exists.assert_not_called()


class RunCommandTests(unittest.TestCase):
    def test_run_returns_captured_subprocess_output(self):
        process = Mock(returncode=0)
        process.communicate.return_value = ("captured stdout", "captured stderr")
        with patch.object(run_module.subprocess, "Popen", return_value=process) as popen:
            stdout, stderr, elapsed = run_module.run(["tool", "arg"], 7, cwd=Path("/tmp/work"))
        self.assertEqual((stdout, stderr), ("captured stdout", "captured stderr"))
        self.assertGreaterEqual(elapsed, 0)
        popen.assert_called_once_with(
            ["tool", "arg"], cwd=Path("/tmp/work"), stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, start_new_session=True,
        )
        process.communicate.assert_called_once_with(timeout=7)

    def test_run_reports_nonzero_exit_with_captured_output(self):
        process = Mock(returncode=2)
        process.communicate.return_value = ("out", "diagnostic")
        with patch.object(run_module.subprocess, "Popen", return_value=process):
            with self.assertRaisesRegex(RuntimeError, "diagnostic"):
                run_module.run(["tool"], 5)


class SmokeVerdictTests(unittest.TestCase):
    def smoke_result(self, **overrides):
        result = {
            "status": "pass",
            "mounted": False,
            "live_handles": 0,
            "live_inodes": 0,
            "live_conversations": 0,
            "sync_counts": [3, 0, 0, 0],
            "operations": [
                "create",
                "file_fsync_fdatasync_after_unlink",
                "fsyncdir_pinned_rename_unlink",
                "destroy_inode_drain",
            ],
        }
        result.update(overrides)
        return result

    def test_drained_unmounted_pass_with_sync_cases_is_accepted(self):
        run_module.verify_smoke_verdict(self.smoke_result())

    def test_leaked_resource_fails_the_verdict(self):
        for field in ("live_handles", "live_inodes", "live_conversations"):
            with self.assertRaisesRegex(RuntimeError, "invalid smoke verdict"):
                run_module.verify_smoke_verdict(self.smoke_result(**{field: 1}))

    def test_missing_synchronization_case_fails_the_verdict(self):
        without_directory_sync = ["create", "file_fsync_fdatasync_after_unlink"]
        with self.assertRaisesRegex(RuntimeError, "fsyncdir_pinned_rename_unlink"):
            run_module.verify_smoke_verdict(
                self.smoke_result(operations=without_directory_sync))
        with self.assertRaisesRegex(RuntimeError, "file_fsync_fdatasync_after_unlink"):
            run_module.verify_smoke_verdict(self.smoke_result(operations=[]))

    def test_mounted_or_failing_smoke_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "invalid smoke verdict"):
            run_module.verify_smoke_verdict(self.smoke_result(mounted=True))
        with self.assertRaisesRegex(RuntimeError, "invalid smoke verdict"):
            run_module.verify_smoke_verdict(self.smoke_result(status="failed"))

    def test_missing_or_malformed_sync_counts_fail_the_verdict(self):
        with self.assertRaisesRegex(RuntimeError, "Faber-path synchronization counts"):
            run_module.verify_smoke_verdict(
                self.smoke_result(sync_counts=None))
        with self.assertRaisesRegex(RuntimeError, "Faber-path synchronization counts"):
            run_module.verify_smoke_verdict(
                self.smoke_result(sync_counts=[1, 0, 0]))

    def test_smoke_without_a_successful_file_sync_fails_the_verdict(self):
        with self.assertRaisesRegex(RuntimeError, "Faber-path synchronization counts"):
            run_module.verify_smoke_verdict(self.smoke_result(sync_counts=[0, 0, 0, 0]))

    def test_smoke_with_a_sync_error_fails_the_verdict(self):
        with self.assertRaisesRegex(RuntimeError, "Faber-path synchronization counts"):
            run_module.verify_smoke_verdict(self.smoke_result(sync_counts=[2, 1, 4, 0]))


class MountedVerdictTests(unittest.TestCase):
    def mounted_result(self, **overrides):
        result = {
            "status": "pass",
            "continuation": "getdents64",
            "sync_counts": [2, 0, 6, 0],
            "operations": [
                "mkdir",
                "rename across directories",
                "mounted synchronization ordering trace",
                "mounted_write_file_fsync",
                "mounted_create_parent_fsync",
                "mounted_rename_parent_fsync",
                "mounted_unlink_pinned_fsync",
            ],
            "synchronization_trace": [
                "write sync-a/trace.bin; fsync file",
                "fsync sync-b after rename",
            ],
            "synchronization_evidence": (
                "successful mounted sync calls and their program order only; "
                "no restart-recovery or physical-durability evidence"),
        }
        result.update(overrides)
        return result

    def non_linux_result(self, **overrides):
        result = {
            "status": "pass",
            "continuation": "scandir",
            "operations": ["mkdir",
                           "mounted synchronization trace not run on this platform"],
            "synchronization_trace": [],
            "synchronization_evidence": "not_run_non_linux",
        }
        result.update(overrides)
        return result

    def test_linux_pass_with_synchronization_families_is_accepted(self):
        run_module.verify_mounted_verdict(self.mounted_result())

    def test_missing_synchronization_family_fails_the_verdict(self):
        reduced = [name for name in self.mounted_result()["operations"]
                   if name != "mounted_rename_parent_fsync"]
        with self.assertRaisesRegex(RuntimeError, "mounted_rename_parent_fsync"):
            run_module.verify_mounted_verdict(self.mounted_result(operations=reduced))
        with self.assertRaisesRegex(RuntimeError, "mounted_create_parent_fsync"):
            run_module.verify_mounted_verdict(self.mounted_result(operations=[]))

    def test_linux_pass_without_an_ordering_trace_fails_the_verdict(self):
        with self.assertRaisesRegex(RuntimeError, "no synchronization-order calls"):
            run_module.verify_mounted_verdict(self.mounted_result(synchronization_trace=[]))

    def test_non_linux_pass_is_accepted_without_synchronization_evidence(self):
        run_module.verify_mounted_verdict(self.non_linux_result())
        with self.assertRaisesRegex(RuntimeError, "non-Linux mounted probe"):
            run_module.verify_mounted_verdict(
                self.non_linux_result(synchronization_trace=["write; fsync"]))

    def test_failing_mounted_client_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "invalid mounted verdict"):
            run_module.verify_mounted_verdict(self.mounted_result(status="failed"))
        with self.assertRaisesRegex(RuntimeError, "invalid mounted verdict"):
            run_module.verify_mounted_verdict(self.non_linux_result(status="failed"))


class MountedSyncCountTests(unittest.TestCase):
    def test_linux_pass_with_the_probe_minimum_is_accepted(self):
        run_module.verify_mounted_sync_counts(
            {"continuation": "getdents64", "sync_counts": [2, 0, 6, 0]})

    def test_linux_counts_above_the_minimum_are_accepted(self):
        run_module.verify_mounted_sync_counts(
            {"continuation": "getdents64", "sync_counts": [3, 0, 8, 0]})

    def test_linux_missing_or_malformed_counts_fail(self):
        with self.assertRaisesRegex(RuntimeError, "no synchronization counts"):
            run_module.verify_mounted_sync_counts(
                {"continuation": "getdents64", "sync_counts": None})
        with self.assertRaisesRegex(RuntimeError, "no synchronization counts"):
            run_module.verify_mounted_sync_counts(
                {"continuation": "getdents64", "sync_counts": [2, 0, 6]})

    def test_linux_counts_below_the_minimum_fail(self):
        with self.assertRaisesRegex(RuntimeError, "fall short of the ordering trace"):
            run_module.verify_mounted_sync_counts(
                {"continuation": "getdents64", "sync_counts": [2, 0, 5, 0]})
        with self.assertRaisesRegex(RuntimeError, "fall short of the ordering trace"):
            run_module.verify_mounted_sync_counts(
                {"continuation": "getdents64", "sync_counts": [1, 0, 6, 0]})

    def test_linux_sync_errors_fail_the_verdict(self):
        with self.assertRaisesRegex(RuntimeError, "fall short of the ordering trace"):
            run_module.verify_mounted_sync_counts(
                {"continuation": "getdents64", "sync_counts": [2, 1, 6, 0]})
        with self.assertRaisesRegex(RuntimeError, "fall short of the ordering trace"):
            run_module.verify_mounted_sync_counts(
                {"continuation": "getdents64", "sync_counts": [2, 0, 6, 3]})

    def test_non_linux_counts_are_recorded_but_never_required(self):
        run_module.verify_mounted_sync_counts(
            {"continuation": "scandir", "sync_counts": [0, 0, 0, 0]})
        run_module.verify_mounted_sync_counts(
            {"continuation": "scandir", "sync_counts": None})

    def test_parse_sync_counts_takes_the_last_line(self):
        log = ("noise\n"
               "FUSE_SPIKE_SYNC 0 0 1 1\n"
               "FUSE_SPIKE_STATS 9 0 0 0\n"
               "FUSE_SPIKE_SYNC 2 0 6 0\n")
        self.assertEqual(run_module.parse_sync_counts(log), [2, 0, 6, 0])

    def test_parse_sync_counts_rejects_absent_or_malformed_lines(self):
        self.assertIsNone(run_module.parse_sync_counts("FUSE_SPIKE_STATS 9 0 0 0\n"))
        self.assertIsNone(run_module.parse_sync_counts("FUSE_SPIKE_SYNC 2 0 6\n"))
        self.assertIsNone(run_module.parse_sync_counts("FUSE_SPIKE_SYNC a b c d\n"))
        self.assertIsNone(run_module.parse_sync_counts(""))


class AdapterTests(unittest.TestCase):
    def build_adapter(self, system, release):
        calls = []

        def fake_run(command, timeout, cwd=run_module.ROOT):
            calls.append(([str(part) for part in command], timeout, cwd))
            if command[:3] == ["pkg-config", "--cflags", "--libs"]:
                return ("-I/include -lfuse3", "", 0)
            return ("", "", 0)

        with patch.object(run_module, "preflight", return_value={
                "adapter_build_available": True, "reason": None}), \
             patch.object(run_module, "run", side_effect=fake_run), \
             patch.object(run_module, "digest", return_value="0" * 64), \
             patch.object(run_module.Path, "mkdir", autospec=True):
            result = run_module.adapter(release)
        self.assertEqual(result["status"], "built")
        self.assertFalse(result["mounted"])
        self.assertEqual(result["performance_acceptance"], "not_run")
        self.assertEqual(calls[0][0], ["pkg-config", "--cflags", "--libs", "fuse3"])
        command = calls[1][0]
        self.assertEqual(command[0], "cc")
        self.assertIn("-I/include", command)
        self.assertIn("-lfuse3", command)
        self.assertTrue(command[-1].endswith("/out/fuse-filesystem"))
        self.assertTrue(any(
            part.endswith("/target/%s/libfuse_filesystem_spike.a" % ("release" if release else "debug"))
            for part in command
        ))
        self.assertEqual(("-liconv" in command), system == "Darwin")
        self.assertEqual(("-ldl" in command), system == "Linux")
        self.assertEqual(("-lpthread" in command), system == "Linux")
        self.assertEqual(calls[1][1], 60)
        return calls

    def test_darwin_adapter_uses_iconv_not_dl(self):
        with patch.object(run_module.platform, "system", return_value="Darwin"):
            self.build_adapter("Darwin", release=True)

    def test_linux_adapter_uses_dl_not_iconv(self):
        with patch.object(run_module.platform, "system", return_value="Linux"):
            self.build_adapter("Linux", release=False)

    def test_unavailable_adapter_raises_before_running_commands(self):
        with patch.object(run_module, "preflight", return_value={
                "adapter_build_available": False, "reason": "libfuse missing"}), \
             patch.object(run_module, "run") as run:
            with self.assertRaisesRegex(RuntimeError, "libfuse missing"):
                run_module.adapter(release=False)
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
