# Reproducing the ContrasTED manuscript

The figure numbers, table numbers and results below refer to *Mapping unclassified AlphaFold domains reveals protein family diversity within known folds*.

## Start with Figure 2

From a fresh checkout, set `BUNDLE` to the directory containing the extracted archive's `SHA256SUMS.txt`. The following commands verify the archive, install the figure dependencies and draw the S20 benchmark.

```sh
BUNDLE=/path/to/extracted-bundle
(cd "$BUNDLE" && shasum -a 256 -c SHA256SUMS.txt)
mkdir -p data outputs
cp -R "$BUNDLE/benchmarks/data/." data/
cp -R "$BUNDLE/benchmarks/outputs/." outputs/
cp -R "$BUNDLE/reproduce_inputs/outputs/." outputs/
uv sync --locked --group reproduce
.venv/bin/python -m reproduce.figures.figure_2_benchmark
```

Open `outputs/figures/figure_2_benchmark.png`. The same directory contains the PDF, SVG and `figure_2_benchmark_source.tsv`. For an earlier bundle with directories such as `outputs/natcomms_v6`, run `.venv/bin/python reproduce/release/migrate_outputs.py outputs` after copying the files and before drawing a figure. The migration checks destinations before moving directories. Earlier bundles vary in coverage.

The following commands assume the repository root and the activated environment (`. .venv/bin/activate`). The [workflow index](reproduce/README.md) describes the upstream analyses. The [output guide](outputs/README.md) describes the data layout.

## Main figures

| Figure | Command |
| --- | --- |
| 1c–e · Domain coverage and embeddings | `python -m reproduce.figures.figure_1_overview` |
| 2 · Classification benchmark and calibration | `python -m reproduce.figures.figure_2_benchmark` |
| 3 · Independent assignment evidence | `python -m reproduce.figures.figure_3_assignment_evidence` |
| 4 · Functional annotations | `python -m reproduce.figures.figure_4_functional_annotations` |
| 5 · Census of unclassified domains | `python -m reproduce.figures.figure_5_unclassified_domains` |
| 6 · Putative novel superfamilies | `python -m reproduce.figures.figure_6_novel_superfamilies` |

Figure 1a–b are schematic artwork. The Figure 1 driver writes the computational panels together as `figure_1_overview_panels_cde`.

## Supplementary figures

| Figure | Command |
| --- | --- |
| 1, 2, 4 and 12a · Annotation gains, homology, calibration and encoder layers | `python -m reproduce.figures.supplementary_benchmarks` |
| 3 and 11 · Structural examples | `python -m reproduce.figures.supplementary_structural_examples` |
| 5 · Operating points and runtime | `python -m reproduce.figures.supplementary_figure_5_operating_points` |
| 6 · TEDLH concordance | `python -m reproduce.figures.supplementary_figure_6_tedlh` |
| 7 and 10 · Variants and fold assignment | `python -m reproduce.figures.supplementary_variants_and_folds` |
| 8 and 9 · Discovery protocol and validation | `python -m reproduce.figures.supplementary_discovery_protocol` |
| 12b · Projection dimension | `python -m reproduce.figures.supplementary_figure_12b_projection_dimension` |
| 12c · ProstT5 modalities on S20 | `python -m reproduce.baselines.prostt5_layer_loo.plot_prostt5_modality_layers_loo --split S20` |
| 12d · ProstT5 modalities on S40 | `python -m reproduce.baselines.prostt5_layer_loo.plot_prostt5_modality_layers_loo --split S40` |

Supplementary Figure 5c uses the deposited runtime measurements. Supplementary Figure 12a uses the deposited vector curves for ESMC when the original per-layer CSVs are unavailable. The driver checks the extraction against the ProstT5 CSVs.

## Tables and quoted statistics

**Table 1.** The [frozen Table 1](reproduce/data/table_inputs/table_1_published.tex) contains the exact LaTeX body used in the manuscript. Recomputing it with `python -m reproduce.tables.table_1_classification` requires the three CATH-only AA predictions (`aa_cath_only_seed40.tsv` through `aa_cath_only_seed42.tsv`) and both TM-Vec prediction files under `outputs/analysis/reference_evidence/benchmark_controls/method_predictions/`. These inputs are missing from the local release bundle. The script reports the first missing file. The separate benchmark TSV is available in the bundle under `source_data/Source_Data_NatComms.zip`.

**Supplementary tables and Supplementary Data 1.** Run the commands in order. Figure 6 supplies the example-family source rows, Supplementary Figure 6 writes the TEDLH topology table, and the loss-ablation script supplies per-seed scores.

```sh
python -m reproduce.figures.figure_6_novel_superfamilies
python -m reproduce.figures.supplementary_figure_6_tedlh
python -m reproduce.tables.loss_ablation_table
python -m reproduce.tables.supplementary_tables
python -m reproduce.tables.supplementary_discovery_tables
python -m reproduce.tables.study_statistics
python -m reproduce.tables.manuscript_macros
```

Look in `outputs/tables/` for files such as `supplementary_table_4a.tex` and `supplementary_data_1.tsv`. Four deposited [table fragments](reproduce/data/table_inputs/) supply the earlier training, Pfam, evidence-class and fragment summaries. The macro driver writes 105 quoted values under `outputs/tables/statistics/`. Five constants have their provenance recorded in the script. Its `--check` option compares recomputed values with the existing files. Authors with the manuscript source and compiled references can also run `python -m reproduce.tables.check_manuscript_references`.

## Benchmarks and large-scale analyses

The locked S20 predictions are in `tests/fixtures/s20/`. With the seed-40 head, CATH S95 index, S20 split, CATH embedding store and reference sequences installed, run `python -m reproduce.baselines.runtime.benchmark_release --verify-only`. The bundle's `models/` tree corresponds to the repository's `checkpoints/`. The [offline demo](examples/demo/README.md) includes its own small head, index, embeddings and expected annotations.

For TED-scale pipelines, copy `.env.example` to `.env` and set the shared-storage locations needed for your analysis. Exported variables take precedence. The clustering [protocol as run](reproduce/clustering/supplement/protocol_as_run.md) records the original job and data locations. These upstream jobs require the corresponding datasets and external binaries.

## Software Versions

Exact external tool versions used in the study:
- **ProstT5**: `Rostlab/ProstT5` (revision `d7d097d5bf9a993ab8f68488b4681d6ca70db9e5`) for CATH and the
  package; the TED v6 domains were embedded on GPU with the half-precision release
  `Rostlab/ProstT5_fp16` (snapshot `07a6547d51de603f1be84fd9f2db4680ee535a86`)
- **Foldseek**: commit `463739e`
- **MMseqs2**: commits `2a3dafc` and `8ef870f`
- **TM-align**: `20220412`
- **HH-suite3**: HHblits `3.3.0` (and TEDLH build)
- **HMMER3**, **MAFFT**, **SymD 1.61**, **PyMOL 3.1.0**, **Python 3.11**, **PyTorch 2.6.0**
