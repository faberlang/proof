# Stage 4: Publish (`datasets` Skill)

**Mode:** Interactive closeout (manual operator boundary for external publication).  
**Recommended tier:** Manual (`t1` / `t0`).  
**Goal:** Reconcile review findings, archive the scrubbed review, merge the PR into `proof/main`, upload and tag the verified bundle on Hugging Face (`faberlang/<slug>`), and verify the live Hub Dataset Viewer.

---

## 1. Reconcile Review & Merge in `proof`

1. **Disposition every finding** from Stage 3 (`review`):
   - Fix every **Blocking** issue in `datasets/<slug>/` (`export.py`, `manifest.toml`, `README.md`, regenerated `data/*.jsonl`).
   - Record accept/defer rationale for non-blocking suggestions.
2. **Archive the scrubbed review** at `datasets/<slug>/reviews/YYYY-MM-DD-review-01.md`:
   - Strip any local filesystem paths, `file://` URIs, agent tool logs, or private references.
   - Keep blocking criticisms and spot-check tables honest and intact; note the reviewed commit SHA and PR number.
3. **Re-run all mechanical gates on the final commit:**
   ```bash
   python3 datasets/<slug>/export.py --check
   python3 skills/datasets/scripts/dataset-lint.py --dataset-dir datasets/<slug>
   ./scripta/check-public-hygiene
   ```
4. **Push, verify PR checks are green, and merge into `faberlang/proof` `main`.**

---

## 2. Assemble & Verify the External Staging Bundle

Never upload directly from the `proof` working tree (it lacks the verbatim `raw/` mirror and `SHA256SUMS.txt` and contains repo-only files like `export.py` or `reviews/`). Assemble a clean staging directory outside `proof`:

```bash
STAGE_DIR="/tmp/hf-stage-<slug>-<version>"
python3 datasets/<slug>/export.py --stage "$STAGE_DIR"
python3 skills/datasets/scripts/dataset-lint.py \
  --dataset-dir datasets/<slug> \
  --staged-dir "$STAGE_DIR"
```

Confirm the staged tree contains only public Hub artifacts:
- `README.md` (HF Dataset Card with `configs:` YAML)
- `manifest.toml`
- `SHA256SUMS.txt`
- `data/<config>/test.jsonl`
- `raw/<run-id>/<workload>/*.json` (verbatim byte-identical copies of every pinned receipt)

---

## 3. Upload & Tag on Hugging Face Hub

Confirm `hf auth whoami` is signed in with write access to the `faberlang` organization, then publish:

```bash
# First publish only (skip if the repo already exists):
hf repo create faberlang/<slug> --type dataset

# Upload staged bundle (use --delete="*" on subsequent version bumps if files were renamed):
hf upload faberlang/<slug> "$STAGE_DIR" . \
  --repo-type dataset \
  --commit-message "Publish <version> benchmark receipts (faber <version>)"

# Create an immutable Git tag matching the release version:
hf repo tag create faberlang/<slug> <version> --repo-type dataset
```

Clean up `"$STAGE_DIR"` with `trash` after confirming the upload succeeded.

---

## 4. Live Hub Verification (Required Before Closing)

Do not mark `publish` done until all three live checks succeed:

1. **HF Dataset Viewer:** Visit `https://huggingface.co/datasets/faberlang/<slug>` and confirm every `config_name` in the dropdown loads rows cleanly with no auto-Parquet conversion errors.
2. **Programmatic load:** Verify `datasets.load_dataset("faberlang/<slug>", "summary", revision="<version>")` (and at least one workload config) returns the exact expected row count.
3. **Dataset Card rendering:** Confirm YAML tags, license badge, quick-start code blocks, provenance caveats, and external links (`faberlang/proof`, companion paper PDF) render cleanly.

---

## 5. Post-arXiv Cross-Linking

When the companion paper receives an arXiv identifier (`YYMM.NNNNN`):
1. Add `arxiv:YYMM.NNNNN` to `tags:` in `datasets/<slug>/README.md` and set `arxiv_id = "YYMM.NNNNN"` in `datasets/<slug>/manifest.toml`.
2. Merge that small update in `proof`, re-stage, and push `README.md` + `manifest.toml` + `SHA256SUMS.txt` to `faberlang/<slug>`.
3. Confirm the dataset appears automatically in the sidebar of `https://huggingface.co/papers/YYMM.NNNNN`.
