# ContrasTED v1.0.0 — Final Release, SAN Retrieval & Cleanup Runbook

Follow these steps in order to finalize the frozen GitHub release (`v1.0.0`), upload the Zenodo archive(s), and reclaim ~64 GB of local disk space.

---

## Step 1: Retrieve Missing Items from UCL SAN (`cs`)

Run from the repository root on your Mac:

```bash
# 1. Exact average-linkage C++ source (promised in Methods)
scp cs:/SAN/orengolab/cath_plm/contrasted/ted_v6/unassigned_protocol_v1/pool_graph_2026-11-18/gavg.cpp \
    reproduce/clustering/gavg.cpp

# 2. Check exact SAN locations & compressed sizes of TED v6 deliverables
#    (helps decide 1 Zenodo record vs. 2 linked records; default Zenodo limit is 50 GB/record)
ssh cs 'du -sh \
  /SAN/orengolab/cath_plm/contrasted/data/ted_s40_lt20_vs_s20_valtest_v2 \
  /SAN/orengolab/cath_plm/contrasted/ted_v6/assignments \
  /SAN/orengolab/cath_plm/contrasted/ted_v6/unassigned_protocol_v1/nsf_pipeline_2026-11-19 \
  /SAN/orengolab/cath_plm/contrasted/ted_v6/ref'
```

Also pull into `outputs/zenodo_staging/`:
- `models/cath_s95_index.pt` (71,806 projected CATH S95 reference embeddings + lengths + labels) → compute its `shasum -a 256` and paste it into `src/contrasted/registry.json`.
- `benchmarks/ted_s40_train_ids.txt.gz` (11,014,087 TED Gold S40 training IDs).
- Raw CSVs for SFig. 12a (`esmc_layer_loo`) and SFig. 12c–d (`prostt5_modality_layer_loo`) into `reproduce/baselines/results/` (optional if keeping pre-rendered PDFs).

---

## Step 2: Reconcile Branches, Commit Clean Release & Strip 830 MB of Binary Blobs

> **Safety first:** Copy `outputs/zenodo_staging/` (386 MB) and any cold backup off-repo before running `git filter-repo`.

```bash
# 1. Untrack large data/checkpoint binaries from the index (keeps local files intact)
git rm --cached -r checkpoints data/cath-domain-seqs-S100-c123.fasta data/cath-domain-sf-list.txt

# 2. Stage the clean release tree (src/, configs/, tests/, reproduce/, browser/, README.md, REPRODUCIBILITY.md, .gitignore, pyproject.toml, uv.lock)
git add .gitignore README.md REPRODUCIBILITY.md pyproject.toml uv.lock src/ configs/ tests/ reproduce/ browser/
git status   # verify ZERO binaries, ZERO data/, ZERO outputs/ are staged
git commit -m "Prepare clean v1.0.0 release aligned with frozen Nature Communications manuscript"

# 3. Merge into main (resolving checkpoints/ as deleted since weights move to Zenodo)
git checkout main
git merge --no-ff novel-sfs -m "Merge clean v1.0.0 release into main"

# 4. Prune stale local branches and codex refs
git branch -D \
  1-install-error-on-uv-sync-apple-m3-max \
  backup-before-history-sync \
  backup/train-ctg-and-sweeps-configs \
  fix/annotate-query-path \
  objective-generalization \
  revision/bioinformatics \
  novel-sfs
git stash clear

# 5. Strip >5 MB binary blobs (*.ckpt, *.pt, *.fasta) from git history while preserving all code/text commit history
#    (install via `brew install git-filter-repo` if not installed)
git filter-repo --strip-blobs-bigger-than 5M --force
git gc --prune=now --aggressive
du -sh .git   # should drop from 834 MB to ~5-15 MB!

# 6. Re-add origin remote (git filter-repo removes it for safety) and push clean main
git remote add origin https://github.com/dmmiller597/contrasted.git
git push --force-with-lease origin main
```

---

## Step 3: Tag Release & Mint Zenodo DOIs

1. Enable GitHub–Zenodo integration for `dmmiller597/contrasted`, then tag and push:
   ```bash
   git tag -a v1.0.0 -m "ContrasTED v1.0.0 (Nature Communications frozen release)"
   git push origin v1.0.0
   ```
   This automatically mints the **Code Availability DOI**.
2. Upload `outputs/zenodo_staging/` (+ `cath_s95_index.pt` and `ted_s40_train_ids.txt.gz`) and the SAN-staged TED v6 atlas / putative novel superfamily HMMs to Zenodo to mint the **Data Availability DOI**.
3. Update the two `\todo{archive DOI}` placeholders in `_contrasted-manuscript/natcomms/contrasted-article.tex`, plus `zenodo_record` / `zenodo_url` in `src/contrasted/registry.json` and `README.md`.

---

## Step 4: Reclaim ~64 GB of Local Disk Space (After Backup & Zenodo Verification)

Once `outputs/zenodo_staging/` is uploaded to Zenodo and any desired cold backup is safely stored externally:

```bash
# Move manuscript repo out of the code repo (optional, keeps repos cleanly separated)
mv _contrasted-manuscript ../contrasted-manuscript

# Remove superseded local analysis, raw data, intermediate outputs, vendored binaries & old archives
rm -rf analysis/ data/ outputs/ _archive/ tools/ checkpoints/
```
