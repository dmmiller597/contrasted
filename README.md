![ContrasTED logo](contrasted-logo.png)

ContrasTED classifies protein domains into CATH homologous superfamilies. It
concatenates frozen ProstT5 amino-acid and Foldseek 3Di embeddings, projects
them into a 128-dimensional space trained with center-contrastive loss, and
looks up the nearest CATH S95 domain. The production rule accepts a match
when its cosine distance is at most 0.25 and its shorter-to-longer length
ratio is at least 0.60.

## Install

```sh
git clone https://github.com/dmmiller597/contrasted
cd contrasted
python -m pip install .
```

Use `contrasted --help` to see all six subcommands. The
[offline demo](examples/demo/README.md) runs on precomputed embeddings
without network access after installation.

## Annotate with the production model

```sh
contrasted download
contrasted annotate --input domains.fasta --pdb-dir domains/ --output annotations.tsv
```

The download verifies SHA-256 for `aa3di_s20_seed40_head.pt` and
`cath_s95_index.pt`, then places them in `$CONTRASTED_DATA_DIR` (defaults to
`~/.cache/contrasted`). While the Zenodo record is pending, use
`contrasted download --url <asset-base-url>` with a mirror serving those two
filenames, or place the files in the cache. Use `--head` and `--index` to
select other artifacts.

Direct annotation takes one structure per FASTA ID, named `<id>.pdb`, with
Foldseek on `PATH`. Use `--di-fasta domains.3di.fasta` in place of
`--pdb-dir` if the 3Di strings are already available. ProstT5 model and
tokenizer revision `d7d097d5bf9a993ab8f68488b4681d6ca70db9e5` is fetched from Hugging Face on first use.

## Reuse cached embeddings

```sh
contrasted embed --input domains.fasta --modality aa --output-dir embeddings/aa
contrasted concat --aa-store embeddings/aa --di-fasta domains.3di.fasta \
  --output-dir embeddings/aa3di
contrasted annotate --input domains.fasta --embedding-dir embeddings/aa3di \
  --output annotations.tsv
```

Omit `--input` to annotate every cached domain. The length gate requires
residue counts on both sides. Query counts can come from full FASTA sequences
or the embedding store. Use `--min-length-ratio 0` for a lookup without the
length gate, including centroid lookup. Search computes cosine scores in
float32 and breaks exact ties by the lowest reference row index.
The production S95 index stores its vectors in float16.

## Build an index or train a head

```sh
contrasted make-db --input reference.fasta --embedding-dir embeddings/reference \
  --labels reference_labels.tsv --dtype float16 --output reference_index.pt
contrasted annotate --embedding-dir embeddings/aa3di --index reference_index.pt \
  --output custom_annotations.tsv

contrasted train --config configs/train/cath_s20_aa3di.yaml \
  --embedding-dir data/embeddings/cath-s100-aa3di-concat-s20 \
  --device cpu --precision fp32 --output-dir outputs/cath_s20
```

The recipes in `configs/train/` cover CATH+TED, CATH-only AA∥3Di, AA-only, and
the H50 held-out experiment. Training writes the resolved YAML, provenance,
`csv_logs/metrics.csv`, a best checkpoint, and a standalone
`projection_head.pt` under the output directory.

## System requirements and runtime

| Item | Requirement or measurement |
| --- | --- |
| Python and OS | Python 3.11 or 3.12 on Linux or macOS |
| Hardware | CPU for cached inference. CUDA or MPS is optional for projection and encoding. |
| RAM | Measured just under 1 GB process RSS for the 120,707-domain cached run. The database and model determine additional memory for custom runs. |
| Offline demo | 20 domains, ~83 KB of cached embeddings, 5.1 s including startup on the benchmark machine |
| PyTorch CPU, 1 thread | 20,173 domains/s, 942.9 MB peak RSS |
| PyTorch CPU, 16 threads | 42,744 domains/s, 951.0 MB peak RSS |

The cached benchmark used an Apple M3 Max and a 71,806-domain reference.
These times include projecting the cached AA∥3Di vectors, running 1-NN
search, and applying the inference gates. Direct annotation also runs ProstT5 encoding. The
[benchmark report](reproduce/baselines/results/runtime/release_v1.json)
includes projection, lookup, annotation, and the pre-release implementation.

## Reproduce and cite

To redraw any manuscript figure or table from the companion data bundle, see [reproduce/REPRODUCIBILITY.md](reproduce/REPRODUCIBILITY.md) (or browse [reproduce/](reproduce/) and [outputs/](outputs/README.md)). See [browser/README.md](browser/README.md) for the local CATH domain atlas.

Miller, D., Bordin, N., Jeyananthan, J., Waman, V., Heinzinger, M., and
Orengo, C. *Mapping unclassified AlphaFold domains reveals protein family
diversity within known folds.* (2026).
