# Reproduce the manuscript

To redraw a result from the deposited data, start with its figure or table number. The [reproduction guide](../REPRODUCIBILITY.md) gives the bundle layout, commands and input requirements.

| Directory | What to look for |
| --- | --- |
| [figures](figures/) | Main Figures 1–6 and supplementary figure drivers. Shared panel code lives in `panels/`. |
| [tables](tables/) | Table 1, supplementary tables, Supplementary Data 1 and statistics quoted in the text. |
| [data](data/) | Small reference inputs distributed with the code. |
| [baselines](baselines/) | Runtime benchmarks (`benchmark_release.py`), ProstT5 layer-LOO plots (SFig 12c–d) and benchmark summaries. |
| [validation/conformal](validation/conformal/) | Conformal risk-control cutoff calibration and evaluation. |
| [clustering](clustering/) | The `gavg.cpp` average-linkage clustering source (`GAVG_README.md`) and exact discovery protocol (`supplement/protocol_as_run.md`). |
| [plotting](plotting/) | Shared colours, figure dimensions, typography and plot checks. |
| [release](release/) | Migrate an earlier data bundle, build the offline demo or stage files for Zenodo. |

The drivers write manuscript displays to [outputs/figures and outputs/tables](../outputs/README.md). The underlying analysis files are distributed in the companion data bundle.
