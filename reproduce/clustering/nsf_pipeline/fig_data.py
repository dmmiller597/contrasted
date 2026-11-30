"""Collect the numbers for the results figure / table from a finished run. Usage: fig_data.py CONFIG OUT.json"""
import json, sys
from pathlib import Path
import pandas as pd
CFG = json.load(open(sys.argv[1])); W = Path(CFG["paths"]["work"])
out = {"report": pd.read_csv(W / "s5_report/report_tiers.tsv", sep="\t").to_dict("records"),
       "annot": pd.read_csv(W / "s6_annotate/annot_tiers.tsv", sep="\t").to_dict("records"),
       "s1": json.load(open(W / "s1_pairs/stats.json")), "s2": json.load(open(W / "s2_merge/summary.json")),
       "s3": json.load(open(W / "s3_cathfold/stats.json")), "s4c": json.load(open(W / "s4_homology/s4c_stats.json")),
       "s4d": json.load(open(W / "s4_homology/step4_stats.json")), "s6": json.load(open(W / "s6_annotate/annot_stats.json"))}
g = pd.read_parquet(W / "s6_annotate/groups_annot.parquet"); g = g[g.status == "novel"].copy()
B = lambda c: g[c].astype("boolean").fillna(False).astype(bool)
g["precedent"] = B("ecod_covered") | B("pdb_covered") | B("cath4_covered")   # structural only (s6_tiers.py)
g["no_precedent"] = ~g.precedent & ~B("tm_like")
cov = []
for k in [2, 5, 10, 20]:
    s = g.s50 >= k
    for fold, m in [("all", s), ("known_fold", s & ~g.novel_fold), ("novel_fold", s & g.novel_fold)]:
        r = {"min_s50": k, "fold": fold, "n": int(m.sum())}
        for c in ["tednf_covered", "cath4_covered", "ecod_covered", "pdb_covered", "g3d_dominant", "pfam_dominant", "tm_like", "precedent", "no_precedent"]:
            r[c] = float(B(c)[m].mean()) if m.any() else None
        for db in ["ecod", "pdb"]:
            r[f"{db}_tm07"] = float(((g[f"{db}_tm"].astype(float) >= 0.7) & B(f"{db}_covered"))[m].mean())
        cov.append(r)
out["coverage"] = cov
c = ["group", "clusters", "s50", "domains", "novel_fold", "median_nres", "median_plddt", "median_sse", "tm_frac", "top_pfam", "top_pfam_share",
     "pfam_frac", "ecod_best", "ecod_tm", "pdb_best", "pdb_tm", "tednf_best", "tednf_tm", "n_superkingdoms", "n_phyla", "n_genera", "superkingdoms", "precedent", "no_precedent"]
for name, sub in [("largest_novel", g), ("largest_no_precedent", g[g.no_precedent])]:
    out[name] = sub.sort_values("s50", ascending=False).head(15)[c].astype(object).where(lambda d: d.notna(), None).to_dict("records")
out["s50_hist"] = {k: g[g.no_precedent & (g.s50 >= 5)].s50.describe().to_dict() for k in ["no_precedent_ge5"]}
json.dump(out, open(sys.argv[2], "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("ok", len(json.dumps(out, default=str)))
