# Reproducing the ContrasTED manuscript

The figure and table numbers below refer to *Mapping unclassified AlphaFold domains reveals protein family diversity within known folds*.

## Start with Figure 2

From a fresh checkout, set `BUNDLE` to the directory containing the extracted Zenodo archive's `SHA256SUMS.txt`. The commands below verify the archive, install the figure dependencies, and draw Figure 2.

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

Open `outputs/figures/figure_2_benchmark.png`. The same directory contains the PDF, SVG, and `figure_2_benchmark_source.tsv`. For an earlier bundle with directories such as `outputs/natcomms_v6`, run `.venv/bin/python reproduce/release/migrate_outputs.py outputs` after copying the files and before drawing a figure.

The commands below assume the repository root and the activated environment (`. .venv/bin/activate`). See [README.md](README.md) for the directory layout and [outputs/README.md](../outputs/README.md) for the output structure.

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

## Main table

**Table 1.** The [frozen Table 1](data/table_inputs/table_1_published.tex) contains the exact LaTeX body used in the manuscript, and the benchmark TSV ships in `source_data/Source_Data_NatComms.zip`. Recomputing it with `python -m reproduce.tables.table_1_classification` requires the three CATH-only AA predictions (`aa_cath_only_seed40.tsv`–`seed42.tsv`) and both TM-Vec prediction files under `outputs/analysis/reference_evidence/benchmark_controls/method_predictions/`.

## Core methods and benchmarks

- **S20 reference verification & runtime:** With the seed-40 head, CATH S95 index, S20 split, CATH embedding store, and reference sequences installed (`models/` from the bundle corresponds to `checkpoints/`), run `python -m reproduce.baselines.runtime.benchmark_release --verify-only`. Locked S20 predictions live in `tests/fixtures/s20/`.
- **Conformal calibration:** `reproduce/validation/conformal/` implements the conformal risk-control cutoff calibration (`calibrate_thresholds.py`, `evaluate_risk.py`, `nearest_references.py`).
- **Average-linkage clustering:** [reproduce/clustering/gavg.cpp](clustering/gavg.cpp) and [GAVG_README.md](clustering/GAVG_README.md) provide the C++ clustering source used for putative novel superfamily discovery.
- **Offline demo:** [examples/demo/README.md](../examples/demo/README.md) runs end-to-end without network access using a compact demo head, index, and 20-domain embedding store.

## Software versions

Exact external tool versions used in the study:

- **ProstT5**: `Rostlab/ProstT5` (revision `d7d097d5bf9a993ab8f68488b4681d6ca70db9e5`) for CATH and the package; TED v6 domains were embedded on GPU with `Rostlab/ProstT5_fp16` (snapshot `07a6547d51de603f1be84fd9f2db4680ee535a86`)
- **Foldseek**: commit `463739e`
- **MMseqs2**: commits `2a3dafc` and `8ef870f`
- **TM-align**: `20220412`
- **HH-suite3**: HHblits `3.3.0` (and TEDLH build)
- **HMMER3**, **MAFFT**, **SymD 1.61**, **PyMOL 3.1.0**, **Python 3.11**, **PyTorch 2.6.0**
