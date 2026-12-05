### Faber Package Lane Rules

- **Prebuilt compiler:** Do not rebuild the compiler from `faberlang/radix`. The studio's prebuilt compiler is exposed as `faber` on `PATH` and as `$FABER_BIN` (via `.github/shipyard/setup-env`).
- **Verification:** Run the repository's own check/test scripts directly (for example `./scripta/check-source`, `./scripta/check-compile`, `faber test .`, or the commands named in `AGENTS.md` and the issue) and report real output in `.done-when`.
- **Unrelated failures:** Do not chase pre-existing failures unrelated to your change; record them in `.done-when` with why your change cannot reach them.
