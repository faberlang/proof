import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from git_identity import integration_identity


class IntegrationIdentityTests(unittest.TestCase):
    def test_missing_remote_ref_uses_checkout_head_and_marks_unavailable(self):
        head = "a" * 40
        with patch("git_identity.subprocess.run", side_effect=[
            SimpleNamespace(returncode=0, stdout=head + "\n"),
            SimpleNamespace(returncode=128, stdout=""),
        ]):
            identity = integration_identity("origin/main", Path("."))
        self.assertEqual(identity["source_commit"], head)
        self.assertEqual(identity["integration_commit"], head)
        self.assertFalse(identity["integration_ref_available"])
        self.assertEqual(identity["integration_commit_source"], "checkout_head_fallback")

    def test_existing_remote_ref_remains_the_integration_identity(self):
        head, integration = "a" * 40, "b" * 40
        with patch("git_identity.subprocess.run", side_effect=[
            SimpleNamespace(returncode=0, stdout=head + "\n"),
            SimpleNamespace(returncode=0, stdout=integration + "\n"),
        ]):
            identity = integration_identity("origin/main", Path("."))
        self.assertEqual(identity["integration_commit"], integration)
        self.assertTrue(identity["integration_ref_available"])
        self.assertEqual(identity["integration_commit_source"], "integration_ref")


if __name__ == "__main__":
    unittest.main()
