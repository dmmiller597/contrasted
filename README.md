![ContrasTED logo](contrasted-logo.png)

ContrasTED classifies protein domains into CATH homologous superfamilies using
concatenated ProstT5 amino-acid and Foldseek 3Di embeddings projected into a
128-dimensional contrastive space. Query domains are matched against CATH v4.4
S95 (71,806 domains, classes 1–3) and assigned when cosine distance `<= 0.25`
and shorter-to-longer length ratio `>= 0.60`.

## Install

We recommend [uv](https://docs.astral.sh/uv/) (~30–60 s on a standard desktop):

```sh
git clone https://github.com/dmmiller597/contrasted
cd contrasted
uv sync
```

Run commands with `uv run contrasted ...` (or activate `.venv/bin/activate`).
Alternatively, install with `python -m pip install .` (~1–2 min). Requires
Python 3.11–3.12 (Linux or macOS) and
[Foldseek](https://github.com/steineggerlab/foldseek) on `PATH` for structure
input.

## Quick start

1. **Segment multi-domain structures into domains** (if starting from
   full-length chains)—we recommend
   [Chainsaw](https://github.com/JudeWells/chainsaw).
2. **Download the pretrained weights and CATH S95 index** (`~24 MB`, verified
   by SHA-256 into `$CONTRASTED_DATA_DIR`, default `~/.cache/contrasted`):
   ```sh
   contrasted download
   ```
3. **Annotate a directory or single file** (`.pdb`, `.cif`, `.pdb.gz`,
   `.cif.gz`):
   ```sh
   contrasted annotate --structures domains/ --output annotations.tsv
   ```

Example tab-separated output (`annotations.tsv`):

| `query_id` | `predicted_annotation` | `nearest_domain` | `distance` | `length_ratio` |
| --- | --- | --- | ---: | ---: |
| `my_domain_1` | `3.40.50.300` | `1abcA00` | `0.1142` | `0.9210` |
| `my_domain_2` | `unknown` | `2xyzB01` | `0.3418` | `0.8850` |
| `my_domain_3` | `unknown` | `3defC02` | `0.1890` | `0.4720` |

To verify your installation offline in ~5 seconds without downloading weights
or ProstT5, run the [offline demo](examples/demo/README.md).

<details>
<summary>Output columns & annotation options</summary>

- `predicted_annotation`: CATH superfamily (`C.A.T.H`), or `unknown` if
  `distance > 0.25` or `length_ratio < 0.60`.
- `nearest_domain`: closest CATH v4.4 S95 reference domain ID.
- `distance`: cosine distance to `nearest_domain` (`0` = identical).
- `length_ratio`: `min(query_len, ref_len) / max(query_len, ref_len)`.

Useful flags (see `contrasted annotate --help` for all options):

- `--input domains.fasta --di-fasta domains.3di.fasta`: annotate from precomputed AA and 3Di FASTAs.
- `--tm-align --structure-dir cath_pdbs/`: append `tm_score`, `rmsd`, and `tm_coverage`.
- `--min-length-ratio 0`: disable the length-ratio gate.
- `contrasted download --url <asset-base-url>`: fetch weights from an alternate mirror while the Zenodo record is pending.

ProstT5 (revision `d7d097d5bf9a993ab8f68488b4681d6ca70db9e5`) is downloaded
automatically from Hugging Face on first use.

</details>

<details>
<summary>Advanced usage (cached embeddings, custom databases, training)</summary>

**Reuse cached embeddings at scale:**

```sh
contrasted embed --input domains.fasta --modality aa --output-dir embeddings/aa
contrasted concat --aa-store embeddings/aa --structures domains/ \
  --output-dir embeddings/aa3di
contrasted annotate --embedding-dir embeddings/aa3di --output annotations.tsv
```

**Build a custom reference index:**

```sh
contrasted make-db --input reference.fasta --embedding-dir embeddings/reference \
  --labels reference_labels.tsv --dtype float16 --output reference_index.pt
contrasted annotate --embedding-dir embeddings/aa3di --index reference_index.pt \
  --output custom_annotations.tsv
```

**Train a projection head** (recipes in `configs/train/`):

```sh
contrasted train --config configs/train/cath_s20_aa3di.yaml \
  --embedding-dir data/embeddings/cath-s100-aa3di-concat-s20 \
  --device cpu --precision fp32 --output-dir outputs/cath_s20
```

</details>

<details>
<summary>System requirements & runtime</summary>

| Item | Requirement or measurement |
| --- | --- |
| Python and OS | Python 3.11 or 3.12 on Linux or macOS |
| Hardware | CPU for cached lookup; CUDA or MPS recommended for ProstT5 encoding |
| RAM | <1 GB peak RSS for 120,707 cached domains against CATH S95 (71,806 domains) |
| Offline demo | 20 domains, ~83 KB cached embeddings, ~5 s including startup |
| PyTorch CPU, 1 thread | 20,173 domains/s, 942.9 MB peak RSS |
| PyTorch CPU, 16 threads | 42,744 domains/s, 951.0 MB peak RSS |

Benchmarked on an Apple M3 Max (projecting cached AA∥3Di embeddings + exact
float32 1-NN search + gates; see
[release_v1.json](reproduce/baselines/results/runtime/release_v1.json)).

</details>

## Reproduce & cite

See [reproduce/REPRODUCIBILITY.md](reproduce/REPRODUCIBILITY.md) to redraw
manuscript figures and Table 1 from the companion data bundle, and
[browser/README.md](browser/README.md) for the local CATH domain atlas.

Miller, D., Bordin, N., Jeyananthan, J., Waman, V., Heinzinger, M., and
Orengo, C. *Mapping unclassified AlphaFold domains reveals protein family
diversity within known folds.* (2026).
