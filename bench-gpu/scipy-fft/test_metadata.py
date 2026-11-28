"""Receipt source identity remains useful when remote refs are absent."""
import unittest
from pathlib import Path
from unittest.mock import patch

import metadata


class IntegrationIdentityTests(unittest.TestCase):
    def test_missing_integration_ref_falls_back_to_head(self):
        head = "a" * 40
        with patch("metadata._command_output", side_effect=[head, None]):
            identity = metadata.integration_identity("origin/main", Path("."))
        self.assertEqual(identity["source_commit"], head)
        self.assertEqual(identity["integration_commit"], head)
        self.assertFalse(identity["integration_ref_available"])
        self.assertEqual(identity["integration_commit_source"], "checkout_head_fallback")

    def test_available_integration_ref_is_kept(self):
        head, integration = "a" * 40, "b" * 40
        with patch("metadata._command_output", side_effect=[head, integration]):
            identity = metadata.integration_identity("origin/main", Path("."))
        self.assertEqual(identity["integration_commit"], integration)
        self.assertTrue(identity["integration_ref_available"])
        self.assertEqual(identity["integration_commit_source"], "integration_ref")


if __name__ == "__main__":
    unittest.main()
