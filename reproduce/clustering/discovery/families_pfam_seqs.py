"""v11 section 2 input (PRESPEC_novel_utility.md): S50-representative sequences for the Pfam scan.
  novel  every S50 representative of every cluster in a novel group with >= 5 S50 clusters
  known  up to 20 S50 representatives (largest S50 clusters first) of each known cluster with >= 20 S50 clusters (baseline)
Writes WORK/v11/pfam/seqs.fasta (header: TED domain id) and members.tsv (id, cluster, set, s50_size). Usage: families_pfam_seqs.py CONFIG
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CFG = json.load(open(sys.argv[1])); P, PAR = CFG["paths"], CFG["params"]
W = Path(P["work"]); O = W / "v11" / "pfam"; O.mkdir(parents=True, exist_ok=True)
d = pd.read_parquet(W / "s6_annotate/domains.parquet", columns=["pos", "row", "cluster", "id"])
s50 = np.load(P["s50_rep_pos"]); d["s50_size"] = np.bincount(s50, minlength=len(s50))[d.pos.values]
ga = pd.read_parquet(W / "s6_annotate/groups_annot.parquet")
hc = pd.read_parquet(W / "s4_homology/clusters_step4.parquet"); un = hc[hc.status == "unassigned"].copy(); un["group"] = un.group.astype(int)
nov = set(ga.group[(ga.status == "novel") & (ga.s50 >= PAR["report_tiers"][0])]); ncl = set(un.cluster[un.group.isin(nov)])
kcl = set(hc.cluster[(hc.status == "known") & (hc.s50 >= 20)])
a = d[d.cluster.isin(ncl)].assign(set="novel")
b = d[d.cluster.isin(kcl)].sort_values(["cluster", "s50_size"], ascending=[True, False]).groupby("cluster").head(20).assign(set="known")
m = pd.concat([a, b]).drop_duplicates("id")
m[["id", "cluster", "set", "s50_size"]].to_csv(O / "members.tsv", sep="\t", index=False)
want = dict(zip(m.row.astype(int), m.id)); print(f"novel {len(a):,}, known {len(b):,} sequences", flush=True)
r, keep, n = -1, False, 0
with open(P["aa_fasta"]) as f, open(O / "seqs.fasta.tmp", "w") as o:
    for line in f:
        if line[0] == ">":
            r += 1; keep = r in want
            if keep:
                o.write(f">{want[r]}\n"); n += 1
        elif keep:
            o.write(line)
assert n >= 0.999 * len(want), f"only {n:,} of {len(want):,} sequences found"
(O / "seqs.fasta.tmp").rename(O / "seqs.fasta"); print(f"wrote {n:,} sequences", flush=True)
