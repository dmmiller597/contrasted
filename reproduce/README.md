# Reproduce the manuscript

To redraw a result from the deposited data, start with its figure or table number. The [reproduction guide](../REPRODUCIBILITY.md) gives the bundle layout, commands and input requirements.

| Directory | What to look for |
| --- | --- |
| [figures](figures/) | Main Figures 1–6 and supplementary figure drivers. Shared panel code lives in `panels/`. |
| [tables](tables/) | Table 1, supplementary tables, Supplementary Data 1 and statistics quoted in the text. |
| [data](data/) | Small reference inputs distributed with the code. |
| [pipelines](pipelines/) | Build splits, train and embed domains, and prepare the domain catalogue. |
| [baselines](baselines/) | Competing methods, model ablations, layer probes and runtime measurements. |
| [validation](validation/) | Assignment quality, functional evidence, homology, calibration and superfamily checks. |
| [clustering/discovery](clustering/discovery/) | The six numbered steps for identifying putative novel superfamilies. |
| [plotting](plotting/) | Shared colours, figure dimensions, typography and plot checks. |
| [release](release/) | Migrate an earlier data bundle, build the offline demo or stage files for Zenodo. |

The drivers write manuscript displays to [outputs/figures and outputs/tables](../outputs/README.md). The underlying analysis files are distributed in the companion data bundle.
