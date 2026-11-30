# ContrasTED protein domain atlas

From the repository root, run:

```sh
.venv/bin/python browser/serve.py
```

Open [the local atlas](http://127.0.0.1:18765/). Use `--port` to choose another port. The server binds to loopback and serves the data from this checkout.

- Search for a CATH domain ID or a hierarchy code or name. Selecting a group filters the map. The **Classes** menu filters by the top level of the CATH hierarchy.
- Switch between **Density** and **Domains**, or zoom into the density map to see individual points. Click a point to inspect it. The inspector shows the 12 closest domains by exact cosine similarity over the 128-dimensional embedding bank.
- Drag the Cα backbone to rotate it. The viewer uses matching PDB files from the local CATH directories. Use `--pdb-dir` to override the search directories, repeating the option to add fallbacks.
- A URL such as `/?domain=2jp7A00` opens directly to a selected domain.

## Map data

The prepared coordinates are in `outputs/contrasted_browser/atlas.npz`. To rebuild them from `analysis/novel_clusters/contrasted_merge/emb_prod.npy` and its paired `ids.txt`, run:

```sh
.venv/bin/python browser/build_map.py
```

Serving requires NumPy and `faiss-cpu`. Rebuilding also requires `umap-learn`. The build fits a seeded 2-D UMAP to the exact 30-neighbor cosine graph. CATH labels and lengths come from the local v4.4 metadata and S100 FASTA files.

The density layer follows [SynthonMap’s histogram approach](https://github.com/mireklzicar/synthonmap/blob/main/docs/algorithm.md). The browser counts plotted domains in a 1,024 × 1,024 grid and sums adjacent bins for coarser levels. It uses a common logarithmic transfer across zoom levels and filters. Density and distance in the UMAP display describe the 2-D projection. The inspector computes similarities in the original 128 dimensions.

The atlas contains 120,707 of 120,799 S100 domains in classes 1–3 and 120,707 of 123,251 in the full CATH v4.4 S100 roster.
