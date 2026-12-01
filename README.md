![ContrasTED logo](contrasted-logo.png)

ContrasTED classifies protein domains into CATH homologous superfamilies. It
concatenates frozen ProstT5 amino-acid and Foldseek 3Di embeddings, projects
them into a 128-dimensional space trained with center-contrastive loss, and
matches each query against the nearest CATH v4.4 S95 representative (71,806
domains, classes 1–3). A superfamily is assigned when the cosine distance is
`<= 0.25` and the shorter-to-longer domain length ratio is `>= 0.60`.

## Install

We recommend [uv](https://docs.astral.sh/uv/) (typical install time: ~30–60 s
on a standard desktop):

```sh
git clone https://github.com/dmmiller597/contrasted
cd contrasted
uv sync
```

Then prefix commands with `uv run` (or activate `.venv/bin/activate`). You can
also install into an existing Python 3.11/3.12 environment with
`python -m pip install .` (~1–2 min).

Requires Python 3.11 or 3.12 (Linux or macOS). Annotating structure files
directly requires [Foldseek](https://github.com/steineggerlab/foldseek) on
`PATH` (or `--foldseek /path/to/foldseek`). ProstT5 (revision
`d7d097d5bf9a993ab8f68488b4681d6ca70db9e5`) is fetched automatically from
Hugging Face on first use.

## Quick start: annotate your protein domains

### 1. Segment multi-domain structures into domains (if needed)

ContrasTED classifies **individual protein domains**, not full-length
multi-domain chains. If you are starting from full-length AlphaFold or PDB
structures, segment them into domain PDB/mmCIF files first—we recommend
[Chainsaw](https://github.com/JudeWells/chainsaw) (Wells et al., 2024).

### 2. Download the pretrained model and CATH S95 reference index

```sh
contrasted download
```

This downloads and SHA-256-verifies `aa3di_s20_seed40_head.pt` (4.5 MB) and
`cath_s95_index.pt` (19 MB) into `$CONTRASTED_DATA_DIR` (default
`~/.cache/contrasted`). While the Zenodo record is pending, pass
`contrasted download --url <asset-base-url>` or place the files in that
directory manually.

### 3. Annotate a folder (or single file) of domain structures

```sh
contrasted annotate --structures domains/ --output annotations.tsv
```

`--structures` (alias `--pdb-dir`) accepts a directory or a single structure
file (`.pdb`, `.cif`, `.pdb.gz`, or `.cif.gz`). Foldseek extracts both
amino-acid and 3Di sequences automatically; you do not need to prepare a FASTA
file. If you already have AA and 3Di FASTAs, pass
`--input domains.fasta --di-fasta domains.3di.fasta` instead.

### Reading the output (`annotations.tsv`)

Example tab-separated output:

| `query_id` | `predicted_annotation` | `nearest_domain` | `distance` | `length_ratio` |
| --- | --- | --- | ---: | ---: |
| `my_domain_1` | `3.40.50.300` | `1abcA00` | `0.1142` | `0.9210` |
| `my_domain_2` | `unknown` | `2xyzB01` | `0.3418` | `0.8850` |
| `my_domain_3` | `unknown` | `3defC02` | `0.1890` | `0.4720` |

| Column | Meaning |
| --- | --- |
| `query_id` | Domain identifier (structure filename stem or FASTA header ID) |
| `predicted_annotation` | Assigned CATH superfamily (`C.A.T.H`), or `unknown` if rejected by the distance (`> 0.25`) or length-ratio (`< 0.60`) gate |
| `nearest_domain` | Closest CATH v4.4 S95 reference domain ID (useful for visual superposition) |
| `distance` | Cosine distance to `nearest_domain` (`0` = identical, `<= 0.25` required) |
| `length_ratio` | `min(query_len, ref_len) / max(query_len, ref_len)` (`>= 0.60` required) |

Pass `--tm-align --structure-dir cath_pdbs/` to append structural alignment
scores (`tm_score`, `rmsd`, `tm_coverage`), or `--min-length-ratio 0` to
disable the length gate.

### Verify your installation offline (5 seconds)

Run the [offline demo](examples/demo/README.md) on 20 precomputed CATH domains
without downloading ProstT5 or the full S95 index.

## Advanced usage

Use `contrasted --help` to see all six subcommands (`annotate`, `download`,
`embed`, `concat`, `make-db`, `train`).

<details>
<summary>Reuse cached embeddings at scale, build a custom index, or train a head</summary>

### Reuse cached embeddings

```sh
contrasted embed --input domains.fasta --modality aa --output-dir embeddings/aa
contrasted concat --aa-store embeddings/aa --pdb-dir domains/ \
  --output-dir embeddings/aa3di
contrasted annotate --embedding-dir embeddings/aa3di --output annotations.tsv
```

Search computes exact cosine similarities in float32 and breaks exact ties by
the lowest reference row index. The production S95 index stores its vectors in
float16.

### Build a custom reference index

```sh
contrasted make-db --input reference.fasta --embedding-dir embeddings/reference \
  --labels reference_labels.tsv --dtype float16 --output reference_index.pt
contrasted annotate --embedding-dir embeddings/aa3di --index reference_index.pt \
  --output custom_annotations.tsv
```

### Train a projection head

```sh
contrasted train --config configs/train/cath_s20_aa3di.yaml \
  --embedding-dir data/embeddings/cath-s100-aa3di-concat-s20 \
  --device cpu --precision fp32 --output-dir outputs/cath_s20
```

Recipes in `configs/train/` cover CATH+TED (`cath_ted_s20_aa3di.yaml`),
CATH-only AA∥3Di, AA-only, and the H50 held-out experiment.

</details>

## System requirements and runtime

| Item | Requirement or measurement |
| --- | --- |
| Python and OS | Python 3.11 or 3.12 on Linux or macOS |
| Hardware | CPU for cached lookup; CUDA or MPS recommended for ProstT5 encoding of large batches |
| RAM | <1 GB peak RSS for 120,707 cached domains against CATH S95 (71,806 domains) |
| Offline demo | 20 domains, ~83 KB cached embeddings, ~5 s including startup |
| PyTorch CPU, 1 thread | 20,173 domains/s, 942.9 MB peak RSS |
| PyTorch CPU, 16 threads | 42,744 domains/s, 951.0 MB peak RSS |

Benchmarked on an Apple M3 Max (projecting cached AA∥3Di embeddings + 1-NN
search + distance and length-ratio gates). See the
[benchmark report](reproduce/baselines/results/runtime/release_v1.json) for
stage-by-stage timings.

## Reproduce and cite

To redraw any main-article figure or Table 1 from the companion data bundle,
see [reproduce/REPRODUCIBILITY.md](reproduce/REPRODUCIBILITY.md) (or browse
[reproduce/](reproduce/) and [outputs/](outputs/README.md)). See
[browser/README.md](browser/README.md) for the local CATH domain atlas.

Miller, D., Bordin, N., Jeyananthan, J., Waman, V., Heinzinger, M., and
Orengo, C. *Mapping unclassified AlphaFold domains reveals protein family
diversity within known folds.* (2026).
