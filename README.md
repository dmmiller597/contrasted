<p align="center">
  <img src="contrasted-logo.png" alt="contrasted logo" style="max-width: 100%; height: auto;"/>
</p>

Contrastive sequence–structure embeddings for CATH homologous superfamily classification and putative novel superfamily discovery.

ContrasTED encodes each protein domain with the frozen bilingual protein language model ProstT5 using its amino acid (AA) sequence and Foldseek 3Di structural-alphabet sequence (2,048-d concatenated representation), projects it through a two-layer feedforward network into a 128-d L2-normalized embedding space trained with center-contrastive loss, and classifies query domains by nearest CATH S95 representative (`d <= 0.25` and shorter-to-longer domain length ratio `>= 0.60`).

## Installation

```bash
git clone https://github.com/dmmiller597/contrasted
cd contrasted
uv sync
```

Or `pip install -e .` from the clone. Requires Python 3.11 or 3.12.

## Pretrained weights and reference index

Model weights and reference indexes are distributed via Zenodo rather than git. Place the downloaded files in `$CONTRASTED_DATA_DIR` (default `~/.cache/contrasted`):

| File | Role |
|---|---|
| `aa3di_s20_seed40_head.pt` | Production 128-d projection head (AA∥3Di, seed 40) |
| `cath_s95_index.pt` | Projected CATH v4.4 S95 reference index (71,806 domains, classes 1–3) |

Filenames, SHA-256 checksums, and calibrated thresholds (`distance_cutoff = 0.25`, `min_length_ratio = 0.60`) are recorded in `src/contrasted/registry.json`. `contrasted-annotate` resolves bare filenames against `$CONTRASTED_DATA_DIR` automatically.

```bash
export CONTRASTED_DATA_DIR="${CONTRASTED_DATA_DIR:-$HOME/.cache/contrasted}"
mkdir -p "$CONTRASTED_DATA_DIR"
# Place aa3di_s20_seed40_head.pt and cath_s95_index.pt in $CONTRASTED_DATA_DIR
```

## Quick start

### 1. Build query embeddings (AA∥3Di)

Encode amino acid sequences with ProstT5 (1,024-d):

```bash
contrasted-embed \
  input=queries.fasta \
  output_dir=data/embeddings/queries-aa
```

Combine with Foldseek 3Di representations to build a 2,048-d AA∥3Di `EmbeddingStore` (accepting a `.npy` 3Di cache, `--di-fasta`, or `--pdb-dir` with Foldseek on `PATH`):

```bash
contrasted-build-concat-store \
  --aa-store data/embeddings/queries-aa \
  --di-cache-npy path/to/3di_embeddings.npy \
  --di-cache-ids path/to/3di_embedding_ids.txt \
  --output-dir data/embeddings/queries-aa3di
```

### 2. Annotate against CATH S95

```bash
contrasted-annotate \
  input=queries.fasta \
  embedding_dir=data/embeddings/queries-aa3di
```

Defaults: 1-NN search (`method=knn`, `k=1`) against `cath_s95_index.pt` using `aa3di_s20_seed40_head.pt`, `distance_cutoff=0.25`, and `min_length_ratio=0.60` (applied whenever both query FASTA sequences and index domain lengths are present). Output is written to `outputs/annotations/{fasta_stem}_annotations.tsv` with columns `query_id`, `predicted_annotation`, and `distance`.

### 3. Build a custom reference index

```bash
contrasted-make-db \
  input=reference.fasta \
  embedding_dir=data/embeddings/reference-aa3di \
  label_file=reference-labels.txt \
  index_path=my_index.pt
```

Then annotate with `index=my_index.pt`.

### 4. Train a projection head (optional)

```bash
contrasted-train --config-name=train/cath_s20_aa3di
```

Uses the center-contrastive loss recipe (`scale=32`, `margin=0.3`, `lambda=1.0`, `label_smoothing=0.1`) on 2,048-d AA∥3Di embeddings. Override `datamodule.embedding_dir` and split FASTAs for local stores.

## Console scripts

| Script | Role |
|---|---|
| `contrasted-embed` | Encode domain FASTA sequences with ProstT5 |
| `contrasted-build-concat-store` | Assemble a 2,048-d AA∥3Di `EmbeddingStore` |
| `contrasted-make-db` | Project a reference set into a `VectorIndex` (with domain lengths) |
| `contrasted-annotate` | Classify queries by 1-NN (or centroid) search with distance & length-ratio cutoffs |
| `contrasted-train` | Train a ContrasTED projection head (Hydra) |

## Repository layout

- `src/contrasted/` — Core Python package for embedding, training, indexing, and superfamily annotation.
- `configs/` — Hydra recipes for training, embedding, indexing, and annotation.
- `tests/` — Unit and integration test suite for the core package and S20 split invariants.
- `reproduce/` — Self-contained analysis, novel-superfamily discovery workflow, and figure/table reproduction scripts for the manuscript (see `REPRODUCIBILITY.md`).
- `browser/` — Optional local interactive UMAP + 3D structure explorer for CATH domain embeddings (see `browser/README.md`).

## Citation

> Miller, D., Bordin, N., Jeyananthan, J., Waman, V., Heinzinger, M. & Orengo, C. *Mapping unclassified AlphaFold domains reveals protein family diversity within known folds.* (2026).

Code and data archive DOIs (Zenodo) will be linked here upon public release.
