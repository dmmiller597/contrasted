#!/usr/bin/env python3
"""NTD domain table (942,145 domains of the 42 matched species) with labels, and the accession list for the InterPro filter.
Outputs (OUT/): ntd_domains.tsv, interpro_accs.txt (human reviewed + NTD proteins)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from domain_data import OUT, U, load_arrays, log

g = load_arrays()
V6 = U / "natcomms_v6_2026-11-12"
rows = np.load(V6 / "rows_ntd.npy")
sp_idx = np.load(V6 / "species_of_rows_ntd.npy")
ids = pd.read_csv(V6 / "ntd_line_ids.tsv", sep="\t", header=None, names=["line", "id"])
# ntd_line_ids is store line (row+1) -> id, in sorted row order; align on row
ids["row"] = ids["line"] - 1
nd = pd.DataFrame({"row": rows, "sp": sp_idx}).merge(ids[["row", "id"]], on="row", how="left")
codes = g["codes"]
r = nd["row"].to_numpy()
for k in ("bucket", "hc", "d", "sf_c", "sf_h", "tax", "nsse", "nres", "plddt"):
    nd[k] = np.asarray(g[k])[r]
nd["sf_c"] = [codes[v] if v >= 0 else "" for v in nd["sf_c"]]
nd["sf_h"] = [codes[v] if v >= 0 else "" for v in nd["sf_h"]]
nd["acc"] = nd["id"].str.extract(r"AF-(.+)-F1")[0]
nd.to_csv(OUT / "ntd_domains.tsv", sep="\t", index=False)
sp = pd.read_csv(OUT / "sp_frame.tsv", sep="\t", usecols=["acc", "tax"])
hum = set(sp.loc[sp["tax"] == 9606, "acc"])
accs = sorted(hum | set(nd["acc"].dropna()))
(OUT / "interpro_accs.txt").write_text("\n".join(accs) + "\n")
log(f"NTD domains {len(nd):,} ({nd['id'].isna().sum()} missing ids), proteins {nd['acc'].nunique():,}; human reviewed {len(hum):,}; accession list {len(accs):,}")
