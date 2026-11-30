import pandas as pd, numpy as np
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 40)
t = pd.read_csv("annot_tiers.tsv", sep="\t"); print(t.set_index(["min_s50", "set"]).T.to_string())
g = pd.read_parquet("groups_annot.parquet"); g = g[g.status == "novel"].copy()
B = lambda c: g[c].astype("boolean").fillna(False).astype(bool)
cov = {db: B(db + "_covered") for db in ["tednf", "cath4", "ecod", "pdb"]}
tm = {db: g[db + "_tm"].astype(float).where(cov[db]) for db in cov}
tml = B("tm_like"); g3d = B("g3d_dominant")
for k in [2, 5, 10, 20]:
    s = g.s50 >= k; nf = g.novel_fold.astype(bool)
    print(f"--- >= {k}: n={int(s.sum())}")
    for db in cov:
        print(f"  {db}: covered {cov[db][s].mean():.1%}  TM>=0.6 {(tm[db][s]>=0.6).mean():.1%}  >=0.7 {(tm[db][s]>=0.7).mean():.1%} | novel_fold {cov[db][s&nf].mean():.1%}  known_fold {cov[db][s&~nf].mean():.1%}")
    ep7 = (tm["ecod"] >= 0.7) | (tm["pdb"] >= 0.7)
    none = ~(cov["ecod"] | cov["pdb"] | cov["cath4"] | g3d)
    print(f"  ecod|pdb TM>=0.7: {ep7[s].mean():.1%}; tm_like {tml[s].mean():.1%}; pfam_dom {B('pfam_dominant')[s].mean():.1%}")
    print(f"  no ecod/pdb/cath4/g3d cover: {int(none[s].sum())}; not tm_like {int((none&~tml)[s].sum())}; +plddt>=70 {int((none&~tml&(g.median_plddt>=70))[s].sum())}; of which single-cluster {int((none&~tml&(g.median_plddt>=70)&(g.clusters==1))[s].sum())}")
    print(f"  no ecod|pdb TM>=0.7 & not tm_like: {int((~ep7&~tml)[s].sum())}")
c = ["group", "clusters", "s50", "novel_fold", "median_nres", "median_plddt", "tm_frac", "top_pfam", "top_pfam_share", "pfam_frac", "ecod_best", "ecod_tm", "pdb_best", "pdb_tm", "tednf_best", "n_superkingdoms"]
print(g.sort_values("s50", ascending=False).head(10)[c].to_string())
print(g.sort_values("clusters", ascending=False).head(3)[c].to_string())
