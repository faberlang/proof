# Stage 1: Charter (`datasets` Skill)

**Mode:** Planning only (do not edit dataset files or write exporter code).  
**Recommended tier:** `t0` / interactive with the operator.  
**Goal:** Lock the dataset identity, pinned source snapshot, split (`configs:`) schema, unit/provenance rules, and non-claims before `build` writes a single line of code.

---

## 1. Required Inputs

Before writing the charter, inspect (read-only):
1. Every target run file under `<workload>/runs/<run-id>/*.json` on `origin/main` (verify exact filenames, schemas, top-level keys, and nested fields — never guess structure from a summary).
2. Any companion paper in `papers/` (if one exists) so dataset naming, metric definitions, hardware tier names, and caveats align with the manuscript.
3. Existing entries under `datasets/` (if any) for naming and schema consistency.

---

## 2. Decisions to Lock in the Charter

Every charter must state each item explicitly:

1. **Dataset identity & target repo:**
   - Local directory: `datasets/<slug>/`
   - Hugging Face dataset ID: `faberlang/<slug>`
   - Dataset release version tag: dataset SemVer (e.g., `v1.0.0`), decoupled from the compiler release (`faber_release = "faber-v1.33.0"`) so additive dataset revisions or card fixes on the same compiler do not collide with compiler tags
   - License: e.g., `cc-by-4.0` (or dual `mit` / `apache-2.0`)
2. **Pinned ground-truth snapshot:**
   - Exact `faberlang/proof` commit SHA (`origin/main`)
   - Exact compiler release tag, commit identity, and binary SHA-256 recorded in the receipts
   - Complete enumerated list of every `runs/<run-id>/*.json` file included (and any explicitly excluded runs, with reason)
3. **Storage class:**
   - **Small tabular (`<= 5 MB` plain-text JSONL):** commit `data/<config>/test.jsonl` in `proof/datasets/<slug>/` for line-diffable PR review.
   - **Large/binary (`> 5 MB` or Parquet/media shards):** commit manifest, Card, exporter, and sample/stats report only; upload shards directly to HF Hub during `publish`.
4. **Subset (`configs:`) topology:**
   - Default `summary` config: flat cross-workload table with explicit `primary_metric_name`, `primary_metric_value`, `primary_metric_unit`, `timing_scope`, `verified`, and `provenance_note` columns so no two rows with different units or timing scopes can be silently averaged.
   - Workload-specific configs (e.g., `exl3_trellis_slab`, `nvlink_stencil`, `global_flood`, `fusion_containment`): full domain-specific columns without forcing unrelated workloads into sparse null columns.
   - `environments` config: one row per `(workload, hardware_tier)` capturing GPU model/count, interconnect topology, driver/CUDA/PyTorch versions, reference STREAM bandwidths, and compiler binary SHA-256.
5. **Unit, timing, and provenance rules:**
   - Distinguish kernel-only timing (`kernel_ms` / `loop_gpu_ms`) from end-to-end execution timing (`exec_ms`) in separate named columns — never overload one `ms` column.
   - Distinguish real memory bandwidth (`real_tb_s`) from effective/decompressed bandwidth (`fp16_equiv_tb_s`) in separate columns.
   - Name every known caveat or ablation that MUST survive as an explicit column (for example: `forcing_mode`, `nvcc_variant`, `reg_cap`, `oom`, `seam_mismatches`, `max_rel_err`, `mass_ppb`).
6. **Non-claims & scope boundaries:**
   - Explicitly list what the dataset does *not* measure (e.g., unmeasured hardware tiers, single-GPU vs. multi-GPU caveats, excluded baselines, or compiler versions outside the pinned snapshot).
7. **Companion links:**
   - Public GitHub repo URLs (`faberlang/proof`, `faberlang/demos`, `faberlang/faber` / `faberlang/gradus`), live Paper PDF URL, and whether an `arxiv:` tag will be attached post-publication.

---

## 3. Charter Output Format

Record the charter either in a GitHub tracking issue (with child issues for `build`, `review`, `publish`) or in an external scratch file outside the `proof` git tree (e.g., `/tmp/dataset-<slug>/charter.md`):

```markdown
# Dataset Charter: faberlang/<slug> (<version>)

- **Local path:** `datasets/<slug>/`
- **HF Hub target:** `https://huggingface.co/datasets/faberlang/<slug>` (tag: `<version>`)
- **Pinned `proof` commit:** `<sha>`
- **Compiler release:** `<release_tag>` (`<commit>`, SHA-256 `<sha256>`)
- **License:** `<license>`
- **Storage class:** `small-tabular-jsonl` | `large-publish-only`

## Source Runs (Exhaustive)
- `<path/to/run1.json>` — <hardware tier, baselines covered>
- ...

## Configs & Schema Contract
### `summary` (default)
- Required columns: ...
- Unit/aggregation guardrails: ...

### `<workload_config>`
- Domain columns & provenance fields: ...

### `environments`
- Hardware & toolchain columns: ...

## Mandatory Caveats & Provenance Flags
- <Exact caveat name, affected rows, column representation>

## Non-Claims
- <What this dataset does not claim>

## Done When
- [ ] `export.py` generates all configs deterministically from the pinned `runs/` files
- [ ] `scripts/dataset-lint.py --dataset-dir datasets/<slug>` passes with 0 errors
- [ ] `export.py --check` and `./scripta/check-public-hygiene` pass
- [ ] Cold-read `review` completed and reconciled
- [ ] Staged bundle (`raw/` + `SHA256SUMS.txt`) verified and published to `faberlang/<slug>` with tag `<version>`
```

---

## 4. Exit Gate

Do not advance to `build` until:
- Every source receipt path listed in the charter has been inspected directly on disk.
- Every unit, timing scope, and provenance caveat has an assigned column name.
- The operator has confirmed the dataset slug, license, and subset layout.
