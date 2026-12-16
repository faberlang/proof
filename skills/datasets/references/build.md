# Stage 2: Build (`datasets` Skill)

**Mode:** Write (on a clean `proof` lane branch `peer/dataset-<slug>`).  
**Recommended tier:** `t2` / `t1`.  
**Goal:** Produce a complete, deterministic, lint-clean `datasets/<slug>/` PR ready for an independent cold-read `review`.

---

## 1. Required Inputs

- Approved `charter` (exact slug, pinned `runs/` files, `configs:` schema, unit and provenance rules, license, and non-claims).
- Live inspection of every pinned `runs/<run-id>/*.json` file listed in the charter.

---

## 2. Files to Create in `datasets/<slug>/`

Acquire a clean `proof` lane (`./lane acquire --repo proof peer/dataset-<slug>`, branched off `origin/main`; never edit directly on `main`). Inside `datasets/<slug>/`, produce:

1. **`manifest.toml`** — machine-readable provenance manifest consumed by `export.py` and `scripts/dataset-lint.py`:
   ```toml
   schema_version = 1
   dataset_id = "faberlang/<slug>"
   version = "<version>"
   date = "YYYY-MM-DD"
   faber_release = "faber-v1.33.0"
   faber_commit = "<commit>"
   license = "cc-by-4.0"
   storage_class = "small-tabular-jsonl"
   companion_paper = "https://faberlang.github.io/proof/papers/<paper>.pdf"
   source_repo = "https://github.com/faberlang/proof"
   # arxiv_id = "2612.XXXXX"  # Uncomment once assigned

   [[source_runs]]
   workload = "<workload>"
   tier = "<tier>"
   path = "<repo-relative path to runs/.../*.json>"
   sha256 = "<64-hex sha256>"
   raw_dest = "raw/<run-id>/<workload>/<filename>"
   ```

2. **`export.py`** — stdlib-only Python 3.11+ deterministic builder supporting three flags:
   - *(default)*: reads `manifest.toml` and every pinned `source_runs` JSON file, validates each receipt's `sha256`, writes sorted, deterministic `data/<config>/test.jsonl` files (sorted keys, UTF-8, trailing newline, no `NaN`/`Infinity`).
   - `--check`: regenerates in memory and exits non-zero with a clear diff if any committed `data/<config>/test.jsonl` file is stale.
   - `--stage <dir>`: assembles the complete Hugging Face upload bundle in an **external** directory outside `proof` (copies `README.md`, `manifest.toml`, `data/`, copies every `source_runs` JSON verbatim into `raw_dest`, and writes `SHA256SUMS.txt` over all staged files).

3. **`data/<config>/test.jsonl`** *(for `small-tabular-jsonl` datasets)*:
   - One JSON object per line, strictly flat scalar columns (`str`, `int`, `float`, `bool`, or `null`).
   - Never mix types in the same column across rows (e.g., do not write `12.5` on one row and `"OOM"` on another; use `null` in the numeric column plus an explicit `status = "oom"` string column).
   - Every row includes `raw_receipt` pointing to the repo-relative source run path in `manifest.toml`.
   - Sort rows deterministically (e.g., by `(workload, hardware_tier, partitions, problem_size, framework, variant)`) so diffs across revisions stay minimal and readable.

4. **`README.md`** — Hugging Face Dataset Card with valid YAML frontmatter:
   ```yaml
   ---
   pretty_name: "<Human-Readable Dataset Title>"
   license: cc-by-4.0
   task_categories:
     - other
   tags:
     - benchmarks
     - gpu
     - compilers
     - faber
   size_categories:
     - n<1K
   configs:
     - config_name: summary
       default: true
       data_files:
         - split: test
           path: data/summary/test.jsonl
     - config_name: <workload_config>
       data_files:
         - split: test
           path: data/<workload_config>/test.jsonl
     - config_name: environments
       data_files:
         - split: test
           path: data/environments/test.jsonl
   ---
   ```
   Follow the YAML frontmatter with concise, reader-facing Markdown sections:
   - **Overview & Scope** (what is measured, compiler release & commit, 5 hardware tiers, links to companion paper + `faberlang/proof` + `faberlang/demos`)
   - **Quick Start** (`datasets.load_dataset("faberlang/<slug>", "summary")` and DuckDB SQL query examples with proper `WHERE` filters so readers don't aggregate across incomparable units)
   - **Configs & Schema** (table describing each config and its key columns, explicitly documenting timing scopes and unit columns)
   - **Provenance & Known Caveats** (explicitly surfacing every caveat from the charter, e.g., `forcing_mode`, compiler flags, single-GPU vs. multi-GPU tiers, OOM rows, and raw JSON mirror under `raw/`)
   - **Reproducibility & Licensing** (how to verify `SHA256SUMS.txt` and rerun via `faberlang/demos` / `faberlang/proof`)
   - **Citation** (clean BibTeX block)

---

## 3. Mandatory Mechanical Gate (Before Opening or Handing Off PR)

Run **all four** checks and verify zero errors:

```bash
# 1. Regenerate and verify byte-exact determinism
python3 datasets/<slug>/export.py
python3 datasets/<slug>/export.py --check

# 2. Run the skill's mechanical dataset linter
python3 skills/datasets/scripts/dataset-lint.py --dataset-dir datasets/<slug>

# 3. Smoke-test external staging + SHA256SUMS integrity (outside the git tree)
python3 datasets/<slug>/export.py --stage /tmp/hf-stage-<slug>
python3 skills/datasets/scripts/dataset-lint.py --dataset-dir datasets/<slug> --staged-dir /tmp/hf-stage-<slug>

# 4. Run repository public-hygiene gate
./scripta/check-public-hygiene
```

Clean up `/tmp/hf-stage-<slug>` with `trash` once verified (never leave staged artifacts inside `proof`).

---

## 4. Handoff to `review`

1. Stage explicitly (`git add -- datasets/<slug>/`), commit with a concise public-facing commit message, push `peer/dataset-<slug>`, and open a PR against `main` (do **not** merge yet and do **not** run `hf upload`).
2. Record the PR URL, frozen head SHA, row counts per config, and linter output on the tracking issue or handoff note for Stage 3 (`review`).
