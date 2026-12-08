# Stage 3: Adversarial Cold-Read Review (`datasets` Skill)

**Mode:** Read-only cold read (do not edit files, commit, or upload).  
**Recommended tier:** `t0` in a fresh session with no drafting history.  
**Goal:** Catch schema traps, numeric/unit mismatches, dropped provenance caveats, HF Viewer hazards, and Card-vs.-Paper contradictions before the dataset becomes public on Hugging Face.

---

## 1. Setup

Check out or inspect the exact **frozen PR head SHA** produced by Stage 2 (`build`). Read:
1. `datasets/<slug>/manifest.toml`
2. `datasets/<slug>/README.md`
3. `datasets/<slug>/export.py`
4. Every split under `datasets/<slug>/data/*/test.jsonl`
5. The raw `runs/<run-id>/*.json` files referenced in `manifest.toml` (plus the companion paper if present)

Do not trust comments or PR summaries — verify directly against the raw JSON receipts.

---

## 2. Six-Axis Audit Checklist

### Axis 1: Raw-to-Tabular Numeric Fidelity
- Spot-check **at least 2 rows per workload per hardware tier** — specifically targeting boundary cases (largest scale, smallest scale, OOM/error rows, ablation variants, pre-fix runs, and losing baselines).
- Verify units and scaling factors (`B` vs. `GB` vs. `TB`, `ms` vs. `s`, `Mcells/s` vs. `Gsteps/s`, `1000^3` vs. `1024^3` consistency).
- Confirm no silent row drops: compare the number of runs/rungs in each raw JSON receipt against the exported row count.

### Axis 2: SQL & Aggregation Safety
- Imagine an external reader opening Hugging Face's DuckDB SQL console and running `SELECT framework, AVG(primary_metric_value) FROM summary GROUP BY framework`:
  - Would that query accidentally mix different units, different timing scopes (`exec_ms` vs. `loop_gpu_ms`), different `dtype`s (`f32` vs. `f64`), or pre-fix vs. post-fix forcing modes?
  - Are discriminator columns (`primary_metric_unit`, `timing_scope`, `dtype`, `forcing_mode`, `variant`, `status`) always populated (never ambiguous `null`)?
  - Are `README.md` Quick Start SQL examples safe and idiomatic?

### Axis 3: Provenance & Caveat Preservation
- Every known caveat in the raw receipts (for example: `forcing_mode: "fixed_spin_pre_fix"`, `exllamav3_note`, `nvcc_reg32` register cap, `--use_fast_math` vs. IEEE, `FrameStepper` self-test error, `mass_ppb`, seam mismatch counts) must appear cleanly in both the tabular columns and the Dataset Card's **Provenance & Known Caveats** section.
- Verify baseline fairness metadata (compiler version, flags, PyTorch/CUDA versions, GPU topology) is preserved in `environments` rather than stripped away.

### Axis 4: Hugging Face Hub & Viewer Compatibility
- Confirm `README.md` YAML frontmatter parses cleanly and `configs:` lists every `data/<config>/test.jsonl` split with exactly one `default: true`.
- Confirm every column has a single consistent Arrow/Parquet-compatible scalar type across all rows (no string `"N/A"` inside float columns, no mixed `int`/`str`, no nested objects that render as opaque blobs).
- Verify `export.py --stage` produces a clean bundle with `raw/` verbatim copies and valid `SHA256SUMS.txt`.

### Axis 5: Dataset Card vs. Companion Paper Parity
- Cross-check headline numbers, hardware tier counts, compiler version/commit, and non-claims in `README.md` against the companion paper (if present) and raw receipts.
- Flag any overclaim ("always beats", "full parity everywhere" when a row trails) or version mismatch (`1.33.0-pre` vs. `1.33.0`).

### Axis 6: Public-Repository Hygiene
- Confirm zero local paths, internal hostnames, private repo names, private commit/issue references, or forbidden filenames in `README.md`, `manifest.toml`, `export.py`, and every `.jsonl` row.

---

## 3. Required Review Report Format

Post the review on the tracking issue or PR (or external scratch file for local runs) using this exact structure:

```markdown
# Dataset Cold-Read Review: faberlang/<slug> @ <short-sha>

**Verdict:** `APPROVE` | `REQUEST_CHANGES`
**Reviewed files:** `datasets/<slug>/...` against `<N>` raw receipts under `runs/<run-id>/`

## Blocking Issues
1. **[B1] <Short title>** (`<file>:<line or row>`)
   - **Observed:** ...
   - **Raw receipt / invariant:** ...
   - **Required fix:** ...

## Suggested Improvements (Non-Blocking)
1. **[S1] ...**

## Raw-to-Tabular Spot-Check Ledger
| Workload | Tier | Row Key | Tabular Value | Raw Receipt Value | Match? |
| --- | --- | --- | --- | --- | :---: |
| ... | ... | ... | ... | ... | Yes/No |

## Hygiene & HF Compatibility Check
- `dataset-lint.py`: PASS / FAIL
- `export.py --check`: PASS / FAIL
- `./scripta/check-public-hygiene`: PASS / FAIL
- SQL aggregation traps found: None / <list>
```
