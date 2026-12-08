# Paper 11 Permanent Run Snapshot — `2026-12-08-v1.33.0`

## Pinned Provenance

- **Faber release:** `faber-v1.33.0` (`sourceCommit`: `c04070f45723feafa4d14899e768a13057d91272`)
- **Tarball SHA-256 (`x86_64-unknown-linux-gnu`):** `0cf85f787f305f29cae47db99f79059da0690cbf27f0dd7f95775f16b66fcb7f`
- **Binary SHA-256:** `f92663900a79bc00452a36d4e73a9ca196f7c4e500d410c5324787e4e3d0d111`
- **Uniform agent harness:** `opencode 1.18.21` (`--pure`, web/MCP/external-directory disabled)
- **Isolation:** Ephemeral Firecracker microVMs, airgapped Linux `unshare --net` (loopback-only) bridged strictly to an OpenRouter proxy; hidden `root`-only verifiers; hardened ablation runs add an execute-only `setgid` C wrapper (`chmod 2111` shim, `chmod 0710` real binary dir, `faber help` filtered, 0 shim bypasses across all 75 hardened trials).

## Study 1: Main Matrix (`main_25x10_full.jsonl` — 25 Models × 10 Scenarios = 250 Trials)

- **Overall pass rate:** **163/250 (65.2%)** · Warning-free: **180/250** · Isolation verified: **250/250** · OpenRouter spend: **$81.96**
- **Calibration (`00`–`03`):** **71/100 (71.0%)**
- **Held-out (`04`–`09`):** **92/150 (61.3%)**

## Study 2: Hardened 4-Arm Causal Ablation (`factorial_4arm_5x5.jsonl` — 5 Models × 5 Scenarios × 4 Arms = 100 Cells)

- **Hardened ablation spend (75 trials):** **$18.28** · Isolation verified: **75/75** · Shim bypasses: **0/75**

| Arm | Pass | Warn-Free | Median Turns | Median Wall | Avg Faber Errs | Total Cost |
| --- | :---: | :---: | ---: | ---: | ---: | ---: |
| `full` | **23/25 (92.0%)** | 23/25 | 30.0 | 124s | 7.2 | $3.09 |
| `no-help-banner` | **22/25 (88.0%)** | 22/25 | 43.0 | 139s | 10.4 | $4.70 |
| `no-skills` | **19/25 (76.0%)** | 18/25 | 42.0 | 151s | 14.8 | $6.23 |
| `diagnostics-only` | **18/25 (72.0%)** | 20/25 | 57.0 | 247s | 26.3 | $7.36 |

## Threat-Model Note (Ablation Hardening)

An initial ablation pilot using a readable Python wrapper script revealed that models actively inspect `which faber`, read wrapper scripts, and run `strings` on the binary when documentation subcommands are withheld (1/75 trial extracted hints via `strings` on the real binary). Replacing the wrapper with an execute-only `setgid` C binary (`trial/faber-shim.c`, `chmod 2111` over a `0710` directory) eliminated all binary-inspection side channels (0/75 bypasses verified by post-run transcript audit). Under `diagnostics-only`, strong models instead discovered the unpacked `norma/src/*.fab` standard library via `faber doctor` and `faber init`, paying 1.9x–3.1x in turns and 2.4x in API cost relative to `full`.

## Permanent Files

- `main_25x10_full.json` / `main_25x10_full.jsonl`
- `ablations_5x5x3_hardened.json` / `ablations_5x5x3_hardened.jsonl`
- `factorial_4arm_5x5.jsonl`
- `SHA256SUMS.txt`
