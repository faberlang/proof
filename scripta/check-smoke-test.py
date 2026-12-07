#!/usr/bin/env python3
"""Exercise the smoke gate when the corpus CLI reports a failure but exits zero."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


SMOKE = Path(__file__).resolve().with_name("check-smoke")
GUARDS = {
    "workload-heat2d/main.fab": 8,
    "workload-life/main.fab": 8,
    "async-await-chain/main.fab": 5,
    "closure-pipeline/main.fab": 5,
    "genus-particles/main.fab": 5,
    "recursion-tree/main.fab": 5,
}


def case(case_id, status="pass", **fields):
    return dict(type="case", case=case_id, status=status, **fields)


def passed_guards_except(excluded=None):
    return [case(name) for name in GUARDS if name != excluded]


class SmokeRegressionTest(unittest.TestCase):
    def smoke(self, *rows):
        with tempfile.TemporaryDirectory() as tmp:
            faber = Path(tmp) / "faber"
            faber.write_text('''#!/bin/sh
case "$1" in
  corpus) printf '%s\\n' "$REPORT" ;;
  build)
    mkdir -p "$6" || exit 1
    printf '#!/bin/sh\\nprintf "true\\\\ntrue\\\\n"\\n' > "$6/h264-encoder-conversation-smoke"
    chmod +x "$6/h264-encoder-conversation-smoke"
    ;;
esac
''', encoding="utf-8")
            faber.chmod(0o755)
            env = dict(os.environ, FABER_BIN=str(faber), REPORT="\n".join(map(json.dumps, rows)))
            env.pop("GITHUB_STEP_SUMMARY", None)
            return subprocess.run([str(SMOKE)], cwd=tmp, env=env, capture_output=True,
                                  text=True, timeout=15)

    def test_passing_guards_leave_unrelated_case_handling_unchanged(self):
        result = self.smoke(*passed_guards_except(), case("another-case/main.fab", "fail"))
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_each_reported_timeout_fails_smoke(self):
        for name, timeout in GUARDS.items():
            with self.subTest(case=name):
                reason = f"timeout: clif-jit did not finish within {timeout}s"
                result = self.smoke(*passed_guards_except(name), case(name, "fail", reason=reason))
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn(f"regression case: {name}", result.stderr)
                self.assertNotIn("h264-conversation-smoke", result.stdout)

    def test_missing_or_duplicate_guard_result_fails_smoke(self):
        for name in GUARDS:
            for rows in [[], [case(name), case(name)]]:
                with self.subTest(case=name, count=len(rows)):
                    result = self.smoke(*passed_guards_except(name), *rows)
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertIn(f"regression case: {name}", result.stderr)


if __name__ == "__main__":
    unittest.main()
