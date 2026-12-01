"""Numbers for Figs. 1, 5, 6 and the text (post-processing; no searches). Writes WORK/paper/paper_numbers.json.
  pfam          Pfam annotation of novel groups >= 20 S50, by fold and within no-precedent groups. pfam_dominant: one Pfam family on >= 50% of the
                group's S50-representative domains in UniProtKB (step 6); no_pfam_any: no Pfam match on any such domain, among groups with
                >= 2 domains in UniProtKB (so 'not in UniProtKB' is not counted as 'no Pfam')
  kingdoms      superkingdom composition (Archaea / Bacteria / Eukaryota shares of classified domains; paper/group_kingdoms.tsv)
  exemplars     per displayed cluster: size, superkingdom shares, superkingdom of its representative, and the highest-pLDDT S50 representative
                (60-400 aa) of its majority superkingdom
Usage: paper_numbers.py CONFIG GROUP [GROUP ...]"""

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))  # repository root
from reproduce.paths import SAN_PLM  # noqa: E402  (set in .env)
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); from s6_tiers import no_precedent, tf
CFG = json.load(open(sys.argv[1])); P, PAR = CFG["paths"], CFG["params"]; W = Path(P["work"]); O = W / "paper"; G = [int(x) for x in sys.argv[2:]]
UP = f"{SAN_PLM}/ted_v6/unassigned_protocol_v1/"; TED = f"{SAN_PLM}/ted_v6/"; V3 = UP + "natcomms_v3_2026-11-08/"
out = {}
ga = pd.read_parquet(W / "s6_annotate/groups_annot.parquet"); n = ga[(ga.status == "novel") & (ga.s50 >= 20)].copy()
n["np_"] = no_precedent(n); n["pd"] = tf(n.pfam_dominant); n["nf"] = tf(n.novel_fold)
def pf(s):
    u = s[s.in_uniprot >= 2]
    return {"groups": len(s), "pfam_dominant": round(float(s.pd.mean()), 4), "no_pfam_dominant": round(1 - float(s.pd.mean()), 4),
            "groups_in_uniprot_ge2": len(u), "no_pfam_any": round(float((u.pfam_frac == 0).mean()), 4) if len(u) else None,
            "median_pfam_frac": round(float(u.pfam_frac.median()), 4) if len(u) else None}
out["pfam"] = {"all_ge20": pf(n), "cath_fold_ge20": pf(n[~n.nf]), "novel_fold_ge20": pf(n[n.nf]),
               "no_precedent_ge20": pf(n[n.np_]), "no_precedent_cath_fold_ge20": pf(n[n.np_ & ~n.nf]), "no_precedent_novel_fold_ge20": pf(n[n.np_ & n.nf])}
k = pd.read_csv(O / "group_kingdoms.tsv", sep="\t").set_index("group")
sh = ["share_Archaea", "share_Bacteria", "share_Eukaryota"]
def kd(ids):
    t = k.reindex(ids).dropna(subset=["classified_domains"])
    maj = t[sh].idxmax(axis=1).str.replace("share_", "")
    return {"groups_with_classified_domains": len(t), "ge2_superkingdoms_5pct": round(float((t.n_sk_5pct >= 2).mean()), 4),
            "ge2_superkingdoms_5pct_n": int((t.n_sk_5pct >= 2).sum()), "all3_superkingdoms_5pct_n": int((t.n_sk_5pct >= 3).sum()),
            "majority": {m: round(float(v), 4) for m, v in maj.value_counts(normalize=True).items()},
            "majority_n": {m: int(v) for m, v in maj.value_counts().items()}}
out["kingdoms"] = {"novel_ge20": kd(n.group), "no_precedent_ge20": kd(n.group[n.np_]), "no_precedent_novel_fold_ge20": kd(n.group[n.np_ & n.nf])}
# exemplars
prow = np.load(O / "pool_store_rows.npy"); hr = np.load(TED + "unassigned_hdbscan_v1/rows.npy").astype(np.int64)
kn = np.array([l.strip() for l in open(UP + "step1/kingdom_names.txt")], object); kp = kn[np.load(UP + "step1/kingdom_code.npy")[np.searchsorted(hr, prow)]]
t = PAR["merge_threshold"]; lab = np.load(W / f"s2_merge/labels_t{t}.npy"); up = np.load(P["unit_rep_pos"]); clus = lab[np.searchsorted(np.unique(up), up)]
s50 = np.load(P["s50_rep_pos"]); pl = np.nan_to_num(np.load(V3 + "partition/props_plddt.npy", mmap_mode="r")[prow[s50]].astype(np.float32))
nres = np.load(V3 + "partition/props_nres.npy", mmap_mode="r")[prow[s50]]
hc = pd.read_parquet(W / "s4_homology/clusters_step4.parquet"); fg = pd.read_parquet(W / "s4_homology/final_groups.parquet").set_index("group")
gai = ga.set_index("group"); SK = ["Archaea", "Bacteria", "Eukaryota"]; need = {}; ex = {}
for g in G:
    mem = re.split(r"[ ,;|]+", fg.loc[g, "members"].strip()); cl = hc.set_index("name").loc[mem].sort_values("s50", ascending=False)
    rows = []
    for name, r in cl.head(2).iterrows():
        kk = pd.Series(kp[clus == r.cluster]); kk = kk[kk.isin(SK)].value_counts(normalize=True)
        maj = kk.index[0]
        sr = np.flatnonzero(clus[s50] == r.cluster); c = sr[(kp[s50[sr]] == maj) & (nres[sr] >= 60) & (nres[sr] <= 400)]
        j = c[np.argmax(pl[c])] if len(c) else None
        rows.append({"name": name, "s50": int(r.s50), "domains": int(r.domains), "kingdoms": {a: round(float(b), 3) for a, b in kk.items()},
                     "majority": maj, "rep_pos": int(r.rep_pos), "rep_kingdom": kp[int(r.rep_pos)],
                     "best_majority_pos": int(s50[j]) if j is not None else None, "best_majority_plddt": float(pl[j]) if j is not None else None,
                     "best_majority_nres": int(nres[j]) if j is not None else None})
        need[int(r.rep_pos)] = None
        if j is not None: need[int(s50[j])] = None
    a = gai.loc[g]
    ex[g] = {"clusters_top2": rows, "median_nres": float(a.median_nres), "median_plddt": float(a.median_plddt), "median_sse": float(a.median_sse),
             "domains": int(a.domains), "clusters": int(a.clusters), "s50": int(a.s50)}
import gzip
with gzip.open(P["pool_ids"], "rt") as fh:
    for i, l in enumerate(fh):
        if i in need: need[i] = l.rstrip("\n")
for g in ex:
    for r in ex[g]["clusters_top2"]:
        r["rep_id"] = need[r["rep_pos"]]; r["best_majority_id"] = need.get(r["best_majority_pos"])
out["exemplars"] = ex
json.dump(out, open(O / "paper_numbers.json", "w"), indent=1, default=str); print(json.dumps(out, indent=1, default=str))
