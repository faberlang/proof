# Parallel pass pause checkpoint — 2026-11-01

**Status:** paused at the operator's request. No measurement or development worker
is intentionally left running. The branch is `spike/perf-numba-integer-dot` in
`worktrees/perf-numba-integer-dot`; do not create a replacement worktree.

## Preserved state

- The completed pre-refresh CPU grid has 14 valid cells at source `8c585e96cf`,
  integrated `bb04f79810`: smoke/medium/large at 1/2/4/8 workers plus medium
  four-worker partition controls. The completed native async pass has eight
  cells at source `852531b9b6`, on that same integration. Existing reports state
  those exact historical source identities.
- The closeout sync merged `e8b23ae1413a6bc3d06afbd7682e817a834ff8bd` in
  `8c42cef4f1`. It contains MIR tensor-index/fast-path correctness changes, so
  the current-source refresh is required. The release compiler was rebuilt in
  33.337s; SHA256 `c552d51094249414c379aafc0c20e3b93b1dd5a5b12712c894ebf286588f07f9`.
- Current refresh source is `fbcbb1b4ba069ce7f88f56212b4748751af0ac11`.
  Ten clean cells completed: all smoke and medium worker budgets 1/2/4/8,
  plus large workers 1 and 2. Each per-run harness checked complete outputs and
  recorded AC/battery, topology, QoS, timings and memory. Final cross-receipt
  replay and current-source qualification are still pending.
- An initial eight-cell refresh batch overlapped an application build. That
  **entire batch** was excluded from selected comparisons and preserved, with
  no per-sample cherry-picking. The subsequent clean small-case batch is saved
  separately.

Compact data and the machine-readable continuation list are under
`../evidence/2026-11-01-parallel/pause-e8b23ae/resume-manifest.json`.
That archive includes the ten complete clean receipts and transcripts, excluded
contended batch, and fresh native application build receipts. The older complete
pass remains under `../evidence/2026-11-01-parallel/historical-bb04/`.
All raw data and shared binary/text inputs remain in ignored
`target/performance/numba-integer-dot/parallel/`.

## Remaining refresh work

1. CPU large workers 4 and 8 (`--processes 2 --windows 2`).
2. CPU medium four-worker controls with partitions 2 and 4.
3. Native medium and large producer counts 1/2/4/8, using the freshly rebuilt
   e8b23ae artifacts listed below. Native thread QoS/IDs are unobserved, so retain
   within-route scaling only and no matched-priority Numba ratio.
4. Recheck the private-cluster blockers and wide int64 correctness on the
   refreshed compiler; the earlier proofs and [issue #25](https://github.com/faberlang/radix/issues/25)
   remain labelled with their original source. Do not weaken private-plan gates.
5. Full receipt replay, regenerate the two current reports, and run current
   format/stage-1/stage-2 checks. Record strict pedantic results; the operator
   explicitly waived unrelated outside-scope pedantic blockers.

`parallel/report.py` and `parallel/verify_results.py` were planned but were not
created. Sub-agents stopped without running those tools. Existing `CPU_RESULTS.md`
and `NATIVE_RESULTS.md` are historical, not completed current-source reports.

Fresh prepared artifacts (paths relative to this checkout):

- Medium: `target/performance/numba-integer-dot/rust-build/1793580854402587000/source/target/release/numba-integer-dot-native-async`
- Large: `target/performance/numba-integer-dot/rust-build/1793580954047570000/source/target/release/numba-integer-dot-native-async-large`

The copied build receipts in the checkpoint preserve artifact/compiler/source
hashes. Large native source and all shared CPU packages preserve exact i32
inputs/i64 sums. No Faber language, compiler or runtime changes were made by this
scenario. Follow-up proposals stay in issues pending operator review.

## Resume rules

Reorient from live Git and current instructions before work. Keep the operator's
Luna xhigh preference for normal development; parent retains correctness review.
Every Git mutation group uses Python `fcntl.flock` on the absolute common Git
directory's `performance-writes.lock`, with bounded acquisition and no build
inside the lock. Commit only this scenario's paths and push coherent checkpoints.
If upstream changes again, rebuild and choose a single new measurement source;
never splice these historical/partial data into a purported complete current grid.
Do not restart measurements until the operator resumes the work.
