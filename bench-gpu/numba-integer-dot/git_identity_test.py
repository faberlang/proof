import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from common import integration_identity


class IntegrationIdentityTests(unittest.TestCase):
    def test_missing_integration_ref_falls_back_to_head_and_is_explicit(self):
        head = "a" * 40
        with patch("common.subprocess.run", side_effect=[
            SimpleNamespace(returncode=0, stdout=head + "\n"),
            SimpleNamespace(returncode=128, stdout=""),
        ]):
            identity = integration_identity("upstream main", Path("."))
        self.assertEqual(identity["source_commit"], head)
        self.assertEqual(identity["integration_commit"], head)
        self.assertFalse(identity["integration_ref_available"])
        self.assertEqual(identity["integration_commit_source"], "checkout_head_fallback")

    def test_present_integration_ref_is_preserved(self):
        head, integration = "a" * 40, "b" * 40
        with patch("common.subprocess.run", side_effect=[
            SimpleNamespace(returncode=0, stdout=head + "\n"),
            SimpleNamespace(returncode=0, stdout=integration + "\n"),
        ]):
            identity = integration_identity("upstream main", Path("."))
        self.assertEqual(identity["integration_commit"], integration)
        self.assertTrue(identity["integration_ref_available"])


if __name__ == "__main__":
    unittest.main()
