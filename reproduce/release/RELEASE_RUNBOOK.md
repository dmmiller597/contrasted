# Preparing the Zenodo data bundle

Use the [reproduction guide](../REPRODUCIBILITY.md) to redraw the figures and tables. For a release, assemble the input data, checkpoints and generated Source Data on the same checkout.

1. Place the model files in `checkpoints/`, the CATH benchmark split in `data/`, and the manuscript intermediates in `outputs/`. The archived TED Gold training ID list belongs at `data/ted_s40_train_ids.txt.gz`.
2. Run the six main figure drivers (`reproduce.figures.figure_1_overview` through `figure_6_novel_superfamilies`) to generate the main Source Data inputs.
3. Stage and verify the bundle from the repository root.

```sh
python reproduce/release/stage_zenodo_bundle.py
(cd outputs/release/zenodo && shasum -a 256 -c SHA256SUMS.txt)
```

The staging script verifies the canonical head and index against the package registry. It accepts `--output PATH` for a fresh staging directory. An explicit `--clean` replaces the default staging tree.

| Staged directory | Contents |
| --- | --- |
| `models/` | Projection heads, checkpoints, model registry and CATH S95 reference index |
| `benchmarks/` | Locked CATH splits, benchmark predictions, ablations and calibration |
| `reproduce_inputs/` | The intermediate tables and figure assets for the display drivers |
| `source_data/` | The nine-member manuscript Source Data ZIP and the standalone Supplementary Data 1 TSV |

Read `ZENODO_MANIFEST.md` for unavailable inputs before publishing. The full TED v6 assignment atlas, cluster memberships and MSA/HMM collections require the original large-scale runs. Table 1 requires the per-query CATH-only AA and TM-Vec predictions listed in the reproduction guide.

For the public record, make the canonical head and index individually downloadable with the basenames recorded in `src/contrasted/registry.json`. Once the record is published, update its identifier in the registry and cite the code and data records in the manuscript.
