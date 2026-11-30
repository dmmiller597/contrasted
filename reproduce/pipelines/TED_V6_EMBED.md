# TED v6 keep-list embedding (296M → 128-d)

Runbook for projecting [`data/ted/v6_assignments_keep_to_contrasted.list.gz`](../../data/ted/v6_assignments_keep_to_contrasted.list.gz)
through the production S40 seed-40 AA‖3Di head.

**Checkpoint:** `_archive/2026-08-dualfilt-production/production/aa3di_s40_seed40_head.pt`  
**SHA256:** `b4e5c2f7b01103a2510b9a12c3362eefc5458960454194f39a1b7ec3e98d7c46`

Do **not** use stock `contrasted-embed` / `contrasted-build-concat-store` at this scale.

## Disk and memory

N = 296,093,143. Estimates from ted100 on-disk record size (~139 B) plus FASTA headers.

| Artifact | Size | Notes |
|----------|------|--------|
| AA FASTA | ~50–54 GB | never gzip at this scale |
| 3Di FASTA | ~50–54 GB | same |
| `covered_ids.txt` | ~9 GB | already have 8.7 GB inventory list |
| Final 128-d float16 store | **76 GB** + ~15 GB `ids.txt` | `projected_s40_seed40/` |
| Assembled ProstT5 AA store | **~606 GB** | `prostt5_aa/` (1024-d fp16) |
| Assembled ProstT5 3Di store | **~606 GB** | `prostt5_3di/` (1024-d fp16) |
| One 30M-wave AA+3Di ProstT5 | **123 GB** | kept (`--keep-raw` default) |
| All 10 waves of raw AA+3Di | **~1.21 TB** | kept for assemble / backfill |
| All 10 waves of 128-d shards | **~76 GB** | then assemble |
| 2048-d concat | **1.2 TB** | do **not** materialise |
| bubba extract work-dir | ~200–300 GB peak | local `/state/partition2` only |

| Volume | Free (2026-08-18) | Fits? |
|--------|-------------------|--------|
| `functional-families` SAN | **51 GB** / 1.0 T | no — FASTAs alone overflow |
| robin `/scratch0` | **17 GB** / 340 G | no — even one wave is 123 GB |
| **`/SAN/orengolab/cath_plm`** | **6.4 TB** / 30 T | **yes** — writable (`orengo`) |
| bubba `/state/partition2` | **2.3 TB** / 28 T | yes for sort/join scratch only |
| robin RAM | **1.0 TB** (~830 GB avail) | yes; do not slurp 296M id lists |
| extract SGE | **32 GB** | ok (`sort -S 8G`, streaming join) |
| L40S GPU | 46 GB; ProstT5 fp16 used ~28 GB | ok |

**Root:** `/SAN/orengolab/cath_plm/contrasted/ted_v6/`

```
keep/                    aa.fasta, 3di.fasta, covered_ids.txt
embeddings/              per-wave aa/, 3di/, projected/ shards
prep/                    per-wave shard FASTAs
projected_s40_seed40/    assembled 128-d EmbeddingStore
prostt5_aa/              assembled 1024-d AA EmbeddingStore
prostt5_3di/             assembled 1024-d 3Di EmbeddingStore
logs/
```

Inventory (8.7 GB `covered_both_ids.txt`) stays on
`functional-families/.../data/ted_v6_keep/inventory/`. Symlinks from that
directory point at `cath_plm/.../keep/` so the running extract appends off the
small volume.

Peak on `cath_plm` during encode: **~1.21 TB** raw AA+3Di shards plus **~76 GB**
projected shards (plus FASTAs). The driver requires >= 1600G free. 6.4 T is
enough; do not copy onto `/scratch0`.

**Encode design (do not regress):**

- AA/3Di/`covered_ids` are the same order (verified first and last id). Split
  FASTAs **once** (`prepare`), not once per wave (that would be ~1 TB of NFS
  reads).
- Smoke copies the first 100k records and stops — it does not scan 47 GB.
- Incomplete shards **resume** from `progress.json`; they are not wiped.
- Raw AA/3Di stores are **kept** after projection (`--keep-raw` default). Pass
  `--delete-raw` only if you intend to drop them.
- `--goal projected` (default, used by `run-all` / `wave`): skip the whole wave
  when 128-d shards are complete, even if raw AA/3Di are missing. Wave 0 that
  already projected must not re-encode for 2.3 days.
- `--goal raw`: skip encode if raw is complete; encode missing AA/3Di; do not
  project.
- `--goal both`: skip only when raw **and** projected are complete.
- CUDA OOM splits the batch rather than killing a multi-hour shard.
- Wall time at ~40 seq/s × 7 GPUs × 2 modalities ≈ **3 weeks**. Re-run the
  same `wave N` / `run-all` to resume. If wave 0 raw was dropped under the old
  delete-after-project default, run `backfill-raw` then `assemble`.

## Status (2026-08-18)

| Step | State |
|------|--------|
| Inventory | **GO** — 296,093,143 / 296,093,143 both AA and 3Di |
| 1k length gate | **PASS** — 1000/1000, 0 mismatches |
| 1k robin encode+project | **PASS** — `(1000, 128)` float16, L2 norms ≈ 1, head sha256 match |
| 296M extract | **running** — SGE `7191681` on bubba-213-3 (`logs/ted_v6_extract.log`) |
| 100k / 7-GPU waves | waiting on `cath_plm/.../ted_v6/keep/{aa,3di}.fasta` |

Monitor extract::

```sh
ssh cs
qstat -u $USER
tail -f /SAN/orengolab/functional-families/contrasted/logs/ted_v6_extract.log
# done when /SAN/orengolab/cath_plm/contrasted/ted_v6/keep/extract.done exists
```

## Pipeline

| Step | Where | Script |
|------|-------|--------|
| 0 Inventory (go/no-go) | bubba-213-3 | `inventory_ted_v6_foldseek_coverage.py` |
| 1 Extract AA+3Di | bubba-213-3 | `extract_ted_aa_3di_from_foldseek_dbs.py` via `submit_extract_ted_v6.sge` |
| 2 Prepare shards | robin | `prepare_ted_v6_embed_shards.py` |
| 3 Encode + project | robin 7×L40S | `embed_ted_v6_multigpu.py` + `run_ted_v6_wave.py` |
| 4 Assemble | robin | `assemble_ted_v6_projected.py` |

Driver: `robin_ted_v6_embed.sh`.

## 0–1. Extract on bubba (from cs)

```sh
ssh cs
cd /SAN/orengolab/functional-families/contrasted
qsub analysis/pipelines/submit_extract_ted_v6.sge
qstat -u $USER
tail -f logs/ted_v6_extract.log
```

Verified Foldseek DBs (only):

- `/state/partition2/NO_BACKUP/databases/ted/foldseek/ted100/foldseek.db`
- `.../ted_redundant/ted_redundant_fs_db`

If `coverage_summary.json` has `"go_no_go": "NO-GO"`, **stop** — the verified
sources only cover the old ~20.8M T-hits (~7% of 296M). Encoding without 3Di
cannot use the 2048-d production head.

**Inventory result (2026-08-18):** `covered_both_ids.txt` is 296,093,143 lines
(100% of the keep-list). ted100 lookup is the full ~324M TED, not the 19M T-hit
subset. The 296M extract streams AA and 3Di from **separate** Foldseek indexes
(offsets are not interchangeable).

After the 1k smoke FASTAs land under `data/ted_v6_keep/inventory/`, robin can
validate the projection path before the full FASTAs exist:

```sh
bash analysis/pipelines/robin_ted_v6_embed.sh smoke-tiny
```

## 2–4. Encode on robin

FASTAs and embeddings stay on `cath_plm` (NFS). Do not `cp` them to `/scratch0`.

```sh
ssh robin
cd /SAN/orengolab/functional-families/contrasted
source .venv/bin/activate
export HF_HOME=/SAN/orengolab/functional-families/model_cache
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv

tmux new -s ted_v6
bash analysis/pipelines/robin_ted_v6_embed.sh smoke      # 100k, GPU 0 (~2h)
bash analysis/pipelines/robin_ted_v6_embed.sh prepare    # one 47GB×2 pass
bash analysis/pipelines/robin_ted_v6_embed.sh run-all    # waves 0..N then assemble
# or: bash analysis/pipelines/robin_ted_v6_embed.sh wave 0
# if raw shards are missing after projected waves: backfill-raw, then assemble
```

`wave` / `run-all` use `--goal projected` and pass `--keep-raw`. Resume: re-run
the same `wave N` command; completed `shard_XX/shard.done` directories are
skipped. `assemble` writes three stores; if AA/3Di assemble fails because wave
0 raw is missing, it prints a message to run `backfill-raw` and still succeeds
for the 128-d store.

`backfill-raw` runs each wave with `--goal raw --keep-raw` (encode missing
AA/3Di, skip projection).

## Deliverable

Three EmbeddingStores under `/SAN/orengolab/cath_plm/contrasted/ted_v6/`:

| Path | Shape | modality |
|------|-------|----------|
| `projected_s40_seed40/` | float16 `(N, 128)` | `aa_3di_concat_projected` |
| `prostt5_aa/` | float16 `(N, 1024)` | `aa` |
| `prostt5_3di/` | float16 `(N, 1024)` | `3di` |

Each has `embeddings.npy`, `ids.txt`, and `metadata.json`. The 128-d store
records head sha256 and sample L2 norms ≈ 1. Raw ProstT5 stores are not
L2-normalized to 1.

Optional later: centroid annotate at `d=0.24699` (REGISTRY `full_s40.validation_threshold`).
