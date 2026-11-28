"""Checker integrity tests: planted corruption must fail the acceptance oracle."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import run


class CheckerTests(unittest.TestCase):
    def protocol(self):
        return b"QRSTATIC1\n" + b"\n".join(str(x).encode() for x in
            [21, 21, 21, 64] + [0] * (32 + 8 + 21 * 21 + 64 * 21 * 21)) + b"\n"

    def test_missing_tail_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "numeric fields"):
            run.parse(self.protocol().rsplit(b"\n", 2)[0])

    def test_last_frame_corruption_is_rejected(self):
        expected = run.parse(self.protocol())
        got = copy.deepcopy(expected)
        got["frames"][-1] = 1
        with self.assertRaisesRegex(ValueError, "frame 63 cell 440"):
            run.compare(got, expected)

    def test_qr_corruption_is_rejected_before_frames(self):
        expected = run.parse(self.protocol())
        got = copy.deepcopy(expected)
        got["qr"][77] = 1
        with self.assertRaisesRegex(ValueError, "qr element 77"):
            run.compare(got, expected)

    def test_nonfinite_sample_is_rejected(self):
        record = run.parse(self.protocol())
        record["frames"][0] = 0x7f800000
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "non-finite"):
                run.artifacts(Path(directory), "invalid", record)

    def test_reference_provenance_is_intact(self):
        provenance = json.loads((run.HERE / "reference/provenance.json").read_text())
        for row in provenance["files"]:
            data = (run.HERE / "reference/vendor" / row["path"]).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), row["vendored_sha256"], row["path"])


if __name__ == "__main__":
    unittest.main()
