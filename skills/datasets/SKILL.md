---
name: "datasets"
description: "Charter, build, lint, adversarially review, and publish Hugging Face benchmark datasets from proof/ runs under the faberlang organization. Load one specific subdomain reference per execution step (charter, build, review, publish)."
---

# Faber Hugging Face Datasets (`proof/datasets/`)

Use this skill whenever chartering, building, updating, reviewing, or publishing a Hugging Face dataset derived from immutable benchmark or simulation runs in `faberlang/proof` under `https://huggingface.co/datasets/faberlang/`.

Never load every reference file at once. Select **exactly one subdomain** from the routing table below for the current agent turn or issue, read only that reference file, and follow its contract strictly.

---

## 1. Public Repository & External Audience Boundary (Read First)

> **This repository (`faberlang/proof`) and the target Hugging Face organization (`faberlang`) are public.** Every edit to a dataset manifest, Dataset Card, exporter script, tabular split, review archive, commit message, pull request, or **this skill itself** must be filtered through the lens of an external researcher inspecting the data cold.

- **Zero private-infrastructure leaks:** Never include local filesystem paths, internal hostnames, private repository internals, private issue/PR numbers, or machine-specific secrets. Always pass `./scripta/check-public-hygiene` and `scripts/dataset-lint.py`.
- **No silent aggregation traps:** External users query Hugging Face datasets directly with DuckDB SQL and `datasets.load_dataset(...)`. Never mix incomparable units, timing scopes (e.g., end-to-end wall time vs. GPU loop time), or forcing modes inside a single column without explicit discriminator columns.
- **Honest provenance beats marketing:** Preserve losing baselines, hardware ceilings, OOM rows, compiler flags (`--use_fast_math`, register caps), and pre-fix caveats explicitly as queryable columns and Dataset Card notes.
- **No forbidden directory names:** Never place temporary or committed files under directories named `receipts/`, `results/`, or `oracle-out/` inside `proof` (rejected by `scripta/check-public-hygiene`). Source runs stay in `<workload>/runs/<run-id>/`; published datasets live in `datasets/<slug>/`.

---

## 2. Subdomain Routing

| Subdomain | Reference | Mode | Recommended Tier | Produces |
| --- | --- | --- | --- | --- |
| `charter` | [references/charter.md](references/charter.md) | Planning (no data edits) | `t0` / interactive | Dataset slug, HF org target, pinned `runs/` snapshot, `configs:` split topology, unit/provenance contract, non-claims, and tracked issue/epic plan |
| `build` | [references/build.md](references/build.md) | Write (PR branch) | `t2` / `t1` | `datasets/<slug>/` (`manifest.toml`, `export.py`, `README.md` Dataset Card, flat `data/<config>/test.jsonl` splits for small datasets) passing `scripts/dataset-lint.py`, `export.py --check`, and `scripta/check-public-hygiene` |
| `review` | [references/review.md](references/review.md) | Read-only cold read | `t0` | Adversarial audit on the frozen PR head SHA: raw-vs.-tabular numeric fidelity, SQL aggregation safety, provenance preservation, HF Viewer/YAML compatibility, Card-vs.-Paper parity, and public hygiene |
| `publish` | [references/publish.md](references/publish.md) | Interactive closeout | Manual (`t1`/`t0`) | Review disposition, scrubbed review archive (`reviews/`), PR merge, external staging (`raw/` + `SHA256SUMS.txt`), `hf upload` + version tag, live HF Dataset Viewer verification, and post-arXiv cross-linking |

---

## 3. Pipeline Flow & Storage Rule

```text
[Manual / t0]   charter  ──► Lock slug, pinned runs/<id>/, configs:, unit & provenance rules
                    │
                    ▼
[t2 / t1]       build    ──► PR: manifest.toml + export.py + README.md + data/*.jsonl + dataset-lint.py
                    │
                    ▼
[t0 cold read]  review   ──► Independent read-only audit on frozen PR head SHA
                    │
                    ▼
[Manual]        publish  ──► Disposition, archive review, merge PR, stage raw/ + SHA256SUMS,
                             hf upload + tag, verify live HF Dataset Viewer & load_dataset()
```

### What Lives in `proof` Git vs. Assembled at Publish Time

| Layer | Committed in `proof/datasets/<slug>/`? | Reason |
| --- | --- | --- |
| Immutable source runs (`<workload>/runs/<run-id>/*.json`) | **Already committed in place** | Single source of truth. Never duplicated inside `datasets/<slug>/`. |
| `manifest.toml` + `README.md` (HF Dataset Card) + `export.py` | **Yes** | Narrative, YAML `configs:`, provenance notes, and deterministic transform must be PR-reviewed. |
| Flat `data/<config>/test.jsonl` (for small tabular benchmark datasets, <= 5 MB total) | **Yes (with `export.py --check` gate)** | Plain-text JSONL is line-diffable in GitHub PRs so reviewers can audit exact rows, units, and provenance tags before upload. HF Hub automatically converts clean `.jsonl` splits to Parquet for the Dataset Viewer and DuckDB SQL console. |
| Binary `.parquet` shards / large multi-MB+ media or tensor splits | **No** | Commit `manifest.toml`, `README.md`, `export.py`, and a compact schema/sample report in Git; build and upload shards directly to the HF Dataset repo. |
| `raw/<run-id>/` verbatim copies & `SHA256SUMS.txt` | **No (assembled in external staging dir at `publish`)** | Avoids duplicating committed `runs/` files inside `proof` while giving HF visitors byte-for-byte auditability alongside the tabular splits. |

---

## 4. Universal Invariants (Every Subdomain)

1. **Immutable `runs/` files are ground truth:** Never copy numbers from chat summaries or memory. Every numeric value in `data/*.jsonl` and `README.md` must trace directly to a pinned `runs/<run-id>/*.json` file committed in `proof`.
2. **Deterministic export:** Running `python3 datasets/<slug>/export.py` twice on the same inputs must produce byte-identical outputs; `export.py --check` must verify zero drift between `runs/` and `datasets/<slug>/data/`.
3. **HF Dataset Viewer safety:** Every `.jsonl` split must have flat, uniform scalar column types (no mixed string/number columns, no `NaN`/`Infinity`, no unflattened nested objects that break Hugging Face's auto-Parquet converter).
4. **Mandatory pre-review mechanical gate:** Never request a `t0` `review` until `scripts/dataset-lint.py`, `export.py --check`, and `./scripta/check-public-hygiene` all pass cleanly.
5. **External scratch only:** Keep draft notes, staging directories (`/tmp/hf-stage-<slug>/`), and un-scrubbed review drafts outside the `proof` git worktree.
6. **Manual publish boundary:** External publication (`hf repo create`, `hf upload`, `hf repo tag create`) happens only during `publish` after PR review and merge — never from an automated build turn.

---

## 5. Deterministic Helper

Run the mechanical dataset linter before requesting `review`, after applying review fixes, and again against the staged Hugging Face bundle before `hf upload`:

```bash
# Lint committed dataset directory in proof
python3 skills/datasets/scripts/dataset-lint.py --dataset-dir datasets/<slug>

# Also validate a staged HF upload directory (including raw/ copies and SHA256SUMS.txt)
python3 skills/datasets/scripts/dataset-lint.py --dataset-dir datasets/<slug> --staged-dir /tmp/hf-stage-<slug>
```

The linter verifies:
- `README.md` YAML frontmatter (`pretty_name`, `license`, `tags`, `configs:` with valid `config_name` and `data_files`, no `../` paths, no `TODO`/`TBD`/`FIXME` placeholders).
- `manifest.toml` metadata (`dataset_id`, `version`, `faber_release`, `source_runs`) and existence/checksum integrity of every pinned source run in `proof`.
- `.jsonl` split validity: valid JSON objects, non-empty splits, uniform scalar column types across every row, zero `NaN`/`Infinity`, no nested objects (unless explicitly declared), and valid `raw_receipt` back-references.
- Public-hygiene compliance across `README.md`, `manifest.toml`, `export.py`, and all `.jsonl` rows.
- In `--staged-dir` mode: complete `SHA256SUMS.txt` verification and verbatim byte-equality between `raw/` copies and source `runs/` files.

---

## 6. Directing Sub-Agents

Give each sub-agent a single-line subdomain instruction naming the dataset slug, pinned commit/run ID, and target issue or PR:

```text
Load `proof/skills/datasets/SKILL.md` and follow `references/<subdomain>.md` only.
Dataset: faberlang/<slug> · Run snapshot: <run-id> · Pinned ref: <sha>.
```

---

## 7. Anti-Rationalization

| Rationalization | Rebuttal |
| --- | --- |
| "Just upload the raw JSON files directly to Hugging Face." | Nested hierarchical JSON breaks HF's Dataset Viewer and DuckDB SQL console. Pair flat tabular splits with verbatim `raw/` copies. |
| "Skip `charter`; the columns are obvious from the JSON." | Unplanned `summary` schemas mix incompatible units (`exec_ms` vs. `loop_gpu_ms`) or drop caveat flags like `forcing_mode`. Lock the schema contract first. |
| "Drop the caveat or losing row so the table looks cleaner." | Cherry-picked or unflagged rows destroy credibility on first audit. Keep every valid run and model caveats explicitly as columns. |
| "Copy numbers into the Dataset Card by hand." | Hand-typed tables drift from receipts. Reconcile Dataset Card highlights directly against the exported splits and raw runs. |
| "Upload straight from a dirty working tree before PR review." | HF Hub commits are immediately public. Always pass `dataset-lint.py`, cold-read `review`, and merge to `proof/main` before `hf upload`. |
