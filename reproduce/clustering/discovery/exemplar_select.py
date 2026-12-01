"""Fig. 6e exemplar selection, final rule: no structural precedent, >= 20 S50, novel fold, no chopping-audit flag, >= 2 clusters, >= 2
superkingdoms each with >= 5% of classified domains, median pLDDT >= 85, and no ECOD F40 or PDB match in either direction (ecod_match and
pdb_match False). Lists passing groups with their two largest clusters (S50, majority superkingdom). Writes WORK/paper/exemplar_select.tsv.
Usage: exemplar_select.py CONFIG"""

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))  # repository root
from reproduce.paths import SAN_PLM  # noqa: E402  (set in .env)
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); from s6_tiers import no_precedent, tf
CFG = json.load(open(sys.argv[1])); P, PAR = CFG["paths"], CFG["params"]; W = Path(P["work"]); O = W / "paper"
UP = f"{SAN_PLM}/ted_v6/unassigned_protocol_v1/"; TED = f"{SAN_PLM}/ted_v6/"
ga = pd.read_parquet(W / "s6_annotate/groups_annot.parquet").set_index("group"); n = ga[ga.status == "novel"]
ch = pd.read_parquet(W / "s6_chopping_audit/novel_group_chopping.parquet").set_index("group")
k = pd.read_csv(O / "group_kingdoms.tsv", sep="\t").set_index("group")
e = n[(n.s50 >= 20) & no_precedent(n)].join(ch[["any_straddling", "any_near_miss", "any_fold_asym"]]).join(k)
rule = (~e.any_straddling & ~e.any_near_miss & ~e.any_fold_asym & e.novel_fold & (e.clusters >= 2) & (e.n_sk_5pct >= 2) & (e.median_plddt >= 85))
e = e[rule].copy(); print("rule without match filter:", len(e))
e["no_match"] = ~tf(e.ecod_match) & ~tf(e.pdb_match); e = e[e.no_match]; print("and no ECOD/PDB match:", len(e))
prow = np.load(O / "pool_store_rows.npy"); hr = np.load(TED + "unassigned_hdbscan_v1/rows.npy").astype(np.int64)
kn = np.array([l.strip() for l in open(UP + "step1/kingdom_names.txt")], object); kp = kn[np.load(UP + "step1/kingdom_code.npy")[np.searchsorted(hr, prow)]]
t = PAR["merge_threshold"]; lab = np.load(W / f"s2_merge/labels_t{t}.npy"); up = np.load(P["unit_rep_pos"]); clus = lab[np.searchsorted(np.unique(up), up)]
hc = pd.read_parquet(W / "s4_homology/clusters_step4.parquet"); hc = hc[hc.status == "unassigned"].copy(); hc["group"] = hc.group.astype(int)
hc = hc[hc.group.isin(e.index)].sort_values(["group", "s50"], ascending=[True, False])
SK = ["Archaea", "Bacteria", "Eukaryota"]; rows = []
for g, d in hc.groupby("group"):
    c1, c2 = d.iloc[0], d.iloc[1]
    def maj(c):
        s = pd.Series(kp[clus == c.cluster]); s = s[s.isin(SK)].value_counts(normalize=True)
        return s.index[0], round(float(s.iloc[0]), 3)
    (k1, s1), (k2, s2) = maj(c1), maj(c2)
    r = e.loc[g]
    rows.append({"group": g, "s50": int(r.s50), "domains": int(r.domains), "clusters": int(r.clusters), "c1": c1["name"], "c1_s50": int(c1.s50),
                 "c1_kingdom": k1, "c1_share": s1, "c2": c2["name"], "c2_s50": int(c2.s50), "c2_kingdom": k2, "c2_share": s2,
                 "cross_kingdom_clusters": k1 != k2, "top_pfam": r.top_pfam, "top_pfam_share": float(r.top_pfam_share),
                 "tednf_overlap": bool((r.tednf_members > 0) or tf(pd.Series([r.tednf_covered]))[0]), "median_nres": float(r.median_nres),
                 "median_plddt": float(r.median_plddt), "share_A": r.get("share_Archaea"), "share_B": r.get("share_Bacteria"), "share_E": r.get("share_Eukaryota")})
x = pd.DataFrame(rows).sort_values("s50", ascending=False); x.to_csv(O / "exemplar_select.tsv", sep="\t", index=False)
print(x.head(20).to_string(index=False))
print("with second cluster >= 5 S50:", int((x.c2_s50 >= 5).sum()), "; and clusters from two superkingdoms:", int(((x.c2_s50 >= 5) & x.cross_kingdom_clusters).sum()))
