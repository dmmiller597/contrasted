"""Fig. 6e exemplar details for given groups: member clusters (size, superkingdom shares, Pfam), HHblits pairs between member clusters,
and per superkingdom (>= 5% of the group) the S50-representative domain with the highest pLDDT, for rendering.
Usage: exemplar_detail.py CONFIG GROUP [GROUP ...]  -> WORK/paper/exemplars_v2.json"""

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))  # repository root
from reproduce.paths import SAN_PLM  # noqa: E402  (set in .env)
import json, re, sys, gzip
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); from s6_tiers import tf
CFG = json.load(open(sys.argv[1])); P, PAR = CFG["paths"], CFG["params"]; W = Path(P["work"]); O = W / "paper"; G = [int(x) for x in sys.argv[2:]]
UP = f"{SAN_PLM}/ted_v6/unassigned_protocol_v1/"; TED = f"{SAN_PLM}/ted_v6/"
V3 = UP + "natcomms_v3_2026-11-08/"
prow = np.load(O / "pool_store_rows.npy"); hr = np.load(TED + "unassigned_hdbscan_v1/rows.npy").astype(np.int64)
kn = np.array([l.strip() for l in open(UP + "step1/kingdom_names.txt")], object); kpool = kn[np.load(UP + "step1/kingdom_code.npy")[np.searchsorted(hr, prow)]]
t = PAR["merge_threshold"]; lab = np.load(W / f"s2_merge/labels_t{t}.npy"); up = np.load(P["unit_rep_pos"]); clus = lab[np.searchsorted(np.unique(up), up)]
s50 = np.load(P["s50_rep_pos"]); pl = np.nan_to_num(np.load(V3 + "partition/props_plddt.npy", mmap_mode="r")[prow[s50]].astype(np.float32))
nres = np.load(V3 + "partition/props_nres.npy", mmap_mode="r")[prow[s50]]
hc = pd.read_parquet(W / "s4_homology/clusters_step4.parquet"); fg = pd.read_parquet(W / "s4_homology/final_groups.parquet").set_index("group")
ga = pd.read_parquet(W / "s6_annotate/groups_annot.parquet").set_index("group"); ca = pd.read_parquet(W / "s6_annotate/clusters_annot.parquet").set_index("name")
hits = pd.read_csv(W / "s4_homology/hits_clusters.tsv.gz", sep="\t")
SK = ["Archaea", "Bacteria", "Eukaryota"]; out = []; need = {}
for gid in G:
    mem = re.split(r"[ ,;|]+", fg.loc[gid, "members"].strip()); cl = hc.set_index("name").loc[mem]
    cids = set(cl.cluster); inm = np.isin(clus, list(cids))
    ks = pd.Series(kpool[inm]); ks = ks[ks.isin(SK)].value_counts(normalize=True)
    rows = []
    for name, r in cl.iterrows():
        kk = pd.Series(kpool[clus == r.cluster]); kk = kk[kk.isin(SK)].value_counts(normalize=True)
        rows.append({"name": name, "cluster": int(r.cluster), "s50": int(r.s50), "domains": int(r.domains), "rep_pos": int(r.rep_pos),
                     "kingdoms": {k: round(float(v), 3) for k, v in kk.items()}, "top_pfam": ca.loc[name, "top_pfam"],
                     "top_pfam_share": float(ca.loc[name, "top_pfam_share"] or 0), "median_nres": float(ca.loc[name, "median_nres"])})
        need[int(r.rep_pos)] = None
    # display set: per superkingdom with >= 5% of the group, the S50 representative of that superkingdom with the highest pLDDT (60-400 aa)
    sr = np.flatnonzero(np.isin(clus[s50], list(cids)))
    disp = []
    for k in [k for k in SK if ks.get(k, 0) >= 0.05]:
        c = sr[(kpool[s50[sr]] == k) & (nres[sr] >= 60) & (nres[sr] <= 400)]
        if len(c):
            j = c[np.argmax(pl[c])]; disp.append({"kingdom": k, "pos": int(s50[j]), "plddt": float(pl[j]), "nres": int(nres[j]),
                                                   "cluster": int(clus[s50[j]])}); need[int(s50[j])] = None
    h = hits[hits["query"].isin(mem) & hits.target.isin(mem) & (hits["query"] != hits.target)].copy()
    h["qcov"] = (h.qend - h.qstart + 1) / h.qlen; h["tcov"] = (h.tend - h.tstart + 1) / h.tlen
    r = ga.loc[gid]
    out.append({"group": gid, "members": rows, "display": disp, "kingdom_shares": {k: round(float(v), 3) for k, v in ks.items()},
                "hh_pairs": h[["query", "target", "prob", "evalue", "qcov", "tcov"]].to_dict("records"),
                **{c: (None if pd.isna(r[c]) else (r[c].item() if hasattr(r[c], "item") else r[c])) for c in
                   ["clusters", "s50", "domains", "median_nres", "median_plddt", "median_sse", "n_phyla", "n_genera", "top_pfam", "top_pfam_share",
                    "pfam_frac", "in_uniprot", "tednf_members", "tednf_best", "tednf_tm", "ecod_best", "ecod_tm", "pdb_best", "pdb_tm", "novel_fold"]},
                "tednf_covered": bool(tf(pd.Series([r.tednf_covered]))[0]), "ecod_match": bool(tf(pd.Series([r.ecod_match]))[0])})
with gzip.open(P["pool_ids"], "rt") as fh:
    for i, l in enumerate(fh):
        if i in need: need[i] = l.rstrip("\n")
for x in out:
    for c in x["members"]: c["rep_id"] = need[c["rep_pos"]]
    for d in x["display"]: d["id"] = need[d["pos"]]
json.dump(out, open(O / "exemplars_v2.json", "w"), indent=1, default=str); print(json.dumps(out, indent=1, default=str)[:6000])
