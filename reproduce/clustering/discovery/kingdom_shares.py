"""Superkingdom shares (Archaea / Bacteria / Eukaryota; other lineage strings ignored) per novel group, for groups >= 20 S50.
Writes WORK/paper/group_kingdoms.tsv. Usage: kingdom_shares.py CONFIG"""

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))  # repository root
from reproduce.paths import SAN_PLM  # noqa: E402  (set in .env)
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
CFG = json.load(open(sys.argv[1])); P, PAR = CFG["paths"], CFG["params"]; W = Path(P["work"]); O = W / "paper"
UP = f"{SAN_PLM}/ted_v6/unassigned_protocol_v1/"; TED = f"{SAN_PLM}/ted_v6/"
prow = np.load(O / "pool_store_rows.npy"); hr = np.load(TED + "unassigned_hdbscan_v1/rows.npy").astype(np.int64)
k = np.load(UP + "step1/kingdom_code.npy")[np.searchsorted(hr, prow)]; kn = [l.strip() for l in open(UP + "step1/kingdom_names.txt")]
t = PAR["merge_threshold"]; lab = np.load(W / f"s2_merge/labels_t{t}.npy"); up = np.load(P["unit_rep_pos"]); clus = lab[np.searchsorted(np.unique(up), up)]
hc = pd.read_parquet(W / "s4_homology/clusters_step4.parquet"); hc = hc[hc.status == "unassigned"]
ga = pd.read_parquet(W / "s6_annotate/groups_annot.parquet"); keep = set(ga.group[(ga.status == "novel") & (ga.s50 >= 20)])
gmap = dict(zip(hc.cluster, hc.group.astype(int)))
g = pd.Series(clus).map(gmap); m = g.isin(keep).values
d = pd.DataFrame({"group": g[m].astype(int).values, "k": np.array(kn, object)[k[m]]})
d = d[d.k.isin(["Archaea", "Bacteria", "Eukaryota"])]
t = pd.crosstab(d.group, d.k); t = t.div(t.sum(1), axis=0).add_prefix("share_"); t["classified_domains"] = d.group.value_counts()
t["n_sk_5pct"] = (t[[c for c in t if c.startswith("share_")]] >= 0.05).sum(1)
t.to_csv(O / "group_kingdoms.tsv", sep="\t"); print(t.n_sk_5pct.value_counts().to_string())
