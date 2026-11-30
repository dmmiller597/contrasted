# Reproducing the ContrasTED Manuscript

This document maps every computational workflow, main figure, table, and supplementary item in *Mapping unclassified AlphaFold domains reveals protein family diversity within known folds* to the minimal codebase under `reproduce/` and the companion Zenodo archive.

## Directory Overview

| Directory | Contents |
|---|---|
| `src/contrasted/` | Core Python package (`contrasted-embed`, `contrasted-build-concat-store`, `contrasted-train`, `contrasted-make-db`, `contrasted-annotate`) |
| `configs/` | Hydra training, embedding, indexing, and S95 1-NN annotation recipes |
| `reproduce/pipelines/` | S20 split & H50 holdout builders, output-dim sweep, TED v6 multi-GPU embedding & HomCheck join, unassigned pool quality filter |
| `reproduce/baselines/` | Table 1 & SI competing-method drivers (Foldseek, CATHe2, TEDLH, Foldclass, Progres, ProstT5 layer LOO, runtime) |
| `reproduce/validation/` | Conformal risk control (`conformal/`), within-fold ECOD/homologue–analogue controls, TEDLH/Pfam concordance, Swiss-Prot functional sites & humsavar disease variants |
| `reproduce/clustering/` | Final putative novel-superfamily discovery pipeline (`nsf_pipeline/`, Steps 1–6, QC/sensitivity, Pfam 38.2, ScoreCons conservation) and C++ `gavg` instructions |
| `reproduce/figures/` | Scripts reproducing Main Figs. 1–6 and Supplementary Figs. 1–12 |
| `reproduce/tables/` | Scripts reproducing Table 1, Supplementary Tables 1–9, LaTeX macros, and `SupplementaryData1_putative_novel_superfamilies.tsv` |
| `reproduce/figs/` | Shared publication plotting and palette helper |
| `reproduce/data/` | Small static reference files (`cath-names-v4_4_0.txt`) |
| `reproduce/release/` | Source Data bundler and Zenodo SHA-256 manifest verifier |

## Software Versions

Exact external tool versions used in the study:
- **ProstT5**: `Rostlab/ProstT5` (revision `d7d097d`)
- **Foldseek**: commit `463739e`
- **MMseqs2**: commits `2a3dafc` and `8ef870f`
- **TM-align**: `20220412`
- **HH-suite3**: HHblits `3.3.0` (and TEDLH build)
- **HMMER3**, **MAFFT**, **SymD 1.61**, **PyMOL 3.1.0**, **Python 3.11**, **PyTorch 2.6.0**

## Reproducing Display Items from the Zenodo Data Bundle

Unpack the Zenodo reproducibility bundle into `outputs/` and `data/` at the repository root, then run from the repository root with `PYTHONPATH=.`:

### Main Figures & Table 1

| Display Item | Command |
|---|---|
| **Fig. 1** (Workflow, coverage, UMAP) | `PYTHONPATH=. uv run python reproduce/figures/nc15_fig1.py` |
| **Fig. 2** (S20 benchmark, within-fold AUC, conformal calibration) | `PYTHONPATH=. uv run python reproduce/figures/nc15_fig2.py` |
| **Fig. 3** (HomCheck overlap, midnight-zone validation, examples) | `PYTHONPATH=. uv run python reproduce/figures/nc15_fig3.py` |
| **Fig. 4** (Functional sites, humsavar variants, human/NTD, *L. donovani* USB1) | `PYTHONPATH=. uv run python reproduce/figures/nc15_fig4.py` |
| **Fig. 5** (Unclassified TED domain census & quality filters) | `PYTHONPATH=. uv run python reproduce/figures/nc15_fig5.py` |
| **Fig. 6** (Putative novel superfamilies, Pfam gap, conservation cases) | `PYTHONPATH=. uv run python reproduce/figures/nc15_fig6.py` |
| **Table 1** (S20 1-NN benchmark accuracy) | `PYTHONPATH=. uv run python reproduce/tables/table1_nn.py` |

### Supplementary Figures 1–12

| Supplementary Figure | Command |
|---|---|
| **SFigs. 1, 2, 4, 12a** | `PYTHONPATH=. uv run python reproduce/figures/nc15_si_part1_figs.py` |
| **SFigs. 3, 11** | `PYTHONPATH=. uv run python reproduce/figures/nc15_si_part2_figs.py` |
| **SFig. 5** | `PYTHONPATH=. uv run python reproduce/figures/nc10_figS_moved.py` |
| **SFig. 6** | `PYTHONPATH=. uv run python reproduce/figures/nc15_si_tedlh.py` |
| **SFigs. 7, 10** | `PYTHONPATH=. uv run python reproduce/figures/nc15_si_figs.py` |
| **SFigs. 8, 9** | `PYTHONPATH=. uv run python reproduce/figures/nc15_si_part4_figs.py` |
| **SFig. 12b** | `PYTHONPATH=. uv run python reproduce/figures/output_dim_accuracy.py` |
| **SFigs. 12c, 12d** | `PYTHONPATH=. uv run python reproduce/baselines/prostt5_layer_loo/plot_prostt5_modality_layers_loo.py` |

### Supplementary Tables 1–9, Macros & Supplementary Data 1

```bash
PYTHONPATH=. uv run python reproduce/tables/nc15_si_tables.py
PYTHONPATH=. uv run python reproduce/tables/nc15_harmonize_si.py
PYTHONPATH=. uv run python reproduce/tables/nc15_gen_stats.py
PYTHONPATH=. uv run python reproduce/tables/nc15_check_si_refs.py
```
