# Reproduce the manuscript

To redraw a main-article figure or table from the deposited data bundle, start with [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

| Directory | What to look for |
| --- | --- |
| [figures](figures/) | Main Figures 1–6 drivers (`figure_1_overview.py`–`figure_6_novel_superfamilies.py`) and shared `panels/`. |
| [tables](tables/) | Table 1 classification accuracy driver (`table_1_classification.py`). |
| [validation/conformal](validation/conformal/) | Conformal risk-control cutoff calibration and evaluation. |
| [clustering](clustering/) | The `gavg.cpp` average-linkage clustering source and build guide (`GAVG_README.md`). |
| [baselines/runtime](baselines/runtime/) | Release runtime and numerical-equivalence benchmark (`benchmark_release.py`). |
| [plotting](plotting/) | Shared colours, figure dimensions, typography and plot checks. |
| [data](data/) | Small reference inputs distributed with the code (CATH names and Table 1 inputs). |
| [release](release/) | Migrate an earlier data bundle, build the offline demo or stage files for Zenodo. |

Drivers write outputs to [outputs/figures and outputs/tables](../outputs/README.md).
