#!/usr/bin/env python3
"""Regression tests for scripta/build publish ordering.

Every gate (log audit, listing round-trip, public hygiene) runs against the
temporary candidate PDF. The published artifact may only be replaced once all of
them pass, so a failing gate must leave the previously published PDF untouched.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
BUILD_SCRIPT = SCRIPT_DIR / "build"
VERIFY_SCRIPT = SCRIPT_DIR / "verify-pdf-listings.py"

EXAMPLE = """import from "norma:console"

fn scale(f32 x) → f32 {
    return x * 2.0
}

main {
    console.print("§"(scale(1.0)))
}
"""

PUBLISHED_OLD = b"PREVIOUSLY-VERIFIED-PDF\n"
CANDIDATE_NEW = "NEWLY-COMPILED-PDF\n"

FAKE_TECTONIC = """#!/usr/bin/env bash
set -euo pipefail
outdir=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --outdir) outdir="$2"; shift 2 ;;
    *) shift ;;
  esac
done
mkdir -p "$outdir"
printf '%s' "$FAKE_PDF_TEXT" > "$outdir/main.pdf"
if [ -n "${FAKE_LOG_TEXT:-}" ]; then
  printf '%s\\n' "$FAKE_LOG_TEXT" > "$outdir/main.log"
fi
"""

FAKE_PDFTOTEXT = """#!/usr/bin/env bash
set -euo pipefail
if [ -n "${FAKE_PDFTOTEXT_LOG:-}" ]; then
  printf '%s\\n' "$2" >> "$FAKE_PDFTOTEXT_LOG"
fi
if [ -n "${FAKE_PDFTOTEXT_FILE:-}" ]; then
  awk '{printf "%d  %s\\n", NR, $0}' "$FAKE_PDFTOTEXT_FILE"
  exit 0
fi
printf '%s\\n' "${FAKE_PDFTOTEXT_TEXT:-}"
"""

FAKE_FABER = """#!/usr/bin/env bash
set -euo pipefail
if [ "$1" = check ] && [[ "$3" != */examples/* ]]; then
  echo "rejected extracted listing" >&2
  exit 1
fi
"""

FAKE_HYGIENE = """#!/usr/bin/env bash
set -euo pipefail
exit "${FAKE_HYGIENE_RC:-0}"
"""


class Sandbox:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.paper = root / "papers" / "00-introducing-faber"
        scripta = self.paper / "scripta"
        scripta.mkdir(parents=True)
        shutil.copy2(BUILD_SCRIPT, scripta / "build")
        (scripta / "build").chmod(0o755)
        shutil.copy2(VERIFY_SCRIPT, scripta / "verify-pdf-listings.py")

        examples = self.paper / "examples"
        examples.mkdir()
        self.example = examples / "01_demo.fab"
        self.example.write_text(EXAMPLE, encoding="utf-8")

        fonts = root / "papers" / ".cache" / "fonts"
        fonts.mkdir(parents=True)
        for name in (
            "JuliaMono-Regular.ttf",
            "NotoSansMonoCJKsc-Regular.otf",
            "NotoSansMonoCJKsc-Bold.otf",
        ):
            (fonts / name).write_bytes(b"stub")

        self.bins = root / "bin"
        self.bins.mkdir()
        for name, body in (("tectonic", FAKE_TECTONIC), ("pdftotext", FAKE_PDFTOTEXT), ("faber", FAKE_FABER)):
            exe = self.bins / name
            exe.write_text(body, encoding="utf-8")
            exe.chmod(0o755)

        hygiene = root / "scripta" / "check-public-hygiene"
        hygiene.parent.mkdir()
        hygiene.write_text(FAKE_HYGIENE, encoding="utf-8")
        hygiene.chmod(0o755)

        self.published = self.paper / "00-introducing-faber.pdf"
        self.published.write_bytes(PUBLISHED_OLD)

        self.pdftotext_log = root / "pdftotext-args.log"

    def build(self, *, skip_faber: bool = True, **env_overrides: str) -> subprocess.CompletedProcess[str]:
        # Drop shell/compiler hooks so only the sandbox fakes are used.
        env = {
            key: value
            for key, value in os.environ.items()
            if key not in {"FABER_BIN", "BASH_ENV", "ENV"}
        }
        env["PATH"] = f"{self.bins}{os.pathsep}{env.get('PATH', '')}"
        env["FAKE_PDF_TEXT"] = CANDIDATE_NEW
        env["FAKE_PDFTOTEXT_FILE"] = str(self.example)
        env["FAKE_PDFTOTEXT_LOG"] = str(self.pdftotext_log)
        env.update(env_overrides)
        if not skip_faber:
            env["FABER_BIN"] = str(self.bins / "faber")
        return subprocess.run(
            [str(self.paper / "scripta" / "build")] + (["--skip-faber"] if skip_faber else []),
            env=env,
            capture_output=True,
            text=True,
        )

    def staging_leftovers(self) -> list[str]:
        return [p.name for p in self.paper.iterdir() if p.name.startswith(".")]


def check(condition: bool, message: str, failures: list[str]) -> None:
    if condition:
        print(f"  ok: {message}")
    else:
        print(f"  FAIL: {message}")
        failures.append(message)


def main() -> int:
    failures: list[str] = []
    with tempfile.TemporaryDirectory(prefix="test-build-") as tmp:
        tmp_root = Path(tmp)

        print("all gates pass: verified candidate replaces the published PDF")
        ok = Sandbox(tmp_root / "pass")
        result = ok.build()
        check(result.returncode == 0, f"build exits 0 (rc={result.returncode})", failures)
        check(
            ok.published.read_bytes() == CANDIDATE_NEW.encode(),
            "published PDF becomes the verified candidate",
            failures,
        )
        check(
            ok.published.stat().st_mode & 0o777 == 0o644,
            "published PDF is readable by other users",
            failures,
        )
        seen = [line for line in ok.pdftotext_log.read_text(encoding="utf-8").splitlines() if line]
        check(bool(seen), "listing round-trip ran", failures)
        check(
            bool(seen)
            and all(Path(p).parent.name.startswith("faber-paper00-build.") for p in seen)
            and all(Path(p) != ok.published for p in seen),
            f"round-trip read the temporary candidate, not the publication path ({seen})",
            failures,
        )
        check(not ok.staging_leftovers(), "no staging files left in the paper directory", failures)

        print("listing round-trip failure: previous published PDF unchanged")
        listing = Sandbox(tmp_root / "listing-fail")
        result = listing.build(
            FAKE_PDFTOTEXT_FILE="",
            FAKE_PDFTOTEXT_TEXT="no numbered listings in this text",
        )
        check(result.returncode != 0, f"build exits nonzero (rc={result.returncode})", failures)
        check(
            listing.published.read_bytes() == PUBLISHED_OLD,
            "previous published PDF unchanged",
            failures,
        )
        check(not listing.staging_leftovers(), "no staging files left in the paper directory", failures)

        print("extracted listing Faber failure: previous published PDF unchanged")
        faber = Sandbox(tmp_root / "faber-fail")
        result = faber.build(skip_faber=False)
        check(result.returncode != 0, f"build exits nonzero (rc={result.returncode})", failures)
        check("failed `faber check`" in result.stderr, "extracted listing check failed", failures)
        check(faber.published.read_bytes() == PUBLISHED_OLD, "previous published PDF unchanged", failures)

        print("hygiene failure: previous published PDF unchanged")
        hygiene = Sandbox(tmp_root / "hygiene-fail")
        result = hygiene.build(FAKE_HYGIENE_RC="1")
        check(result.returncode != 0, f"build exits nonzero (rc={result.returncode})", failures)
        check(
            hygiene.published.read_bytes() == PUBLISHED_OLD,
            "previous published PDF unchanged",
            failures,
        )

        print("missing-glyph log failure: previous published PDF unchanged")
        glyph = Sandbox(tmp_root / "glyph-fail")
        result = glyph.build(FAKE_LOG_TEXT="Missing character: There is no x in font y")
        check(result.returncode != 0, f"build exits nonzero (rc={result.returncode})", failures)
        check(
            glyph.published.read_bytes() == PUBLISHED_OLD,
            "previous published PDF unchanged",
            failures,
        )

        print("undefined-reference log failure: previous published PDF unchanged")
        refs = Sandbox(tmp_root / "refs-fail")
        result = refs.build(
            FAKE_LOG_TEXT="LaTeX Warning: Citation `demo' on page 1 undefined on input line 3."
        )
        check(result.returncode != 0, f"build exits nonzero (rc={result.returncode})", failures)
        check(
            refs.published.read_bytes() == PUBLISHED_OLD,
            "previous published PDF unchanged",
            failures,
        )

        print("failed gate without a published artifact: nothing is published")
        fresh = Sandbox(tmp_root / "fresh-fail")
        fresh.published.unlink()
        result = fresh.build(
            FAKE_PDFTOTEXT_FILE="",
            FAKE_PDFTOTEXT_TEXT="no numbered listings in this text",
        )
        check(result.returncode != 0, f"build exits nonzero (rc={result.returncode})", failures)
        check(not fresh.published.exists(), "rejected candidate is not published", failures)

    if failures:
        print(f"\n{len(failures)} check(s) failed", file=sys.stderr)
        return 1
    print("\nall checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
