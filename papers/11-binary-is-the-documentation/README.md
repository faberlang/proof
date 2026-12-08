# Paper 11: The Binary Is the Documentation

This manuscript studies self-guided programming with the embedded reference in
[Faber 1.33.0](https://github.com/faberlang/releases/releases/tag/faber-v1.33.0)
(`sourceCommit c04070f45723feafa4d14899e768a13057d91272`). The
[receipt snapshot](runs/2026-12-08-v1.33.0/) comes from source revision
`99dfbbb11d35cc0fdef4ce64d1ecdb16fab34ca5` of this repository. It includes
250 full trials and 75 restricted trials; the matched dataset reuses 25 full
trials. The build does not repeat the model trials or require model credentials.

## Verified build

Run from this directory with Python 3.11 or newer, Tectonic (or XeLaTeX and
BibTeX), and Poppler (`pdftotext`). The first build may fetch LaTeX packages
and JuliaMono 0.059. Put the pinned release binary on `PATH` or override
`FABER_BIN`. The build recognizes the published x86-64 Linux and arm64 macOS
binary digests; a development build reporting the same version is not enough.

```sh
FABER_BIN=/path/to/faber ./scripta/build
python3 ./scripta/verify_receipts.py
```

The build verifies the frozen receipt checksums, JSON/JSONL consistency, and
matching by model and task. It generates the manuscript's reported metrics
and plot coordinates directly from the receipts. It checks both listings
against the release's embedded English corpus (with comments and extra blank
lines omitted), runs them and compares exact standard output, checks the
LaTeX log, then compares the extracted PDF listings with the sources and
runs `faber check` on the extracted code. The public-hygiene check runs before
publishing the PDF. The result, `11-binary-is-the-documentation.pdf`, is not
tracked in Git.

`PAPER_PDF_OUT` optionally copies the verified PDF to another `.pdf` path
(or to `main.pdf` in an existing directory); `PAPER_BUILD_LOG` exports the
LaTeX `.log` for inspection and manuscript lint. `--unverified` (also
`--skip-faber`) skips only the live compiler checks for preview builds;
use the default verified build for review.

From the repository root:

```sh
python3 -m unittest papers/11-binary-is-the-documentation/scripta/test_build.py
./scripta/check-public-hygiene
```
