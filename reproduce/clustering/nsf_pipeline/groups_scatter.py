"""Fig. 6b data: every novel group with >= 20 S50 clusters, its outcome and its best TM-score to a structure library, normalised by the
novel domain (qTM; the normalisation used by the precedent rule), over all step-6 hits of its clusters' representatives to ECOD F40, PDB and
CATH class 4 (0 if none). Writes WORK/paper/groups_scatter.tsv. Usage: groups_scatter.py CONFIG"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); from s6_tiers import precedent, tf
CFG = json.load(open(sys.argv[1])); W = Path(CFG["paths"]["work"]); O = W / "paper"
ga = pd.read_parquet(W / "s6_annotate/groups_annot.parquet"); g = ga[(ga.status == "novel") & (ga.s50 >= 20)].copy()
p = precedent(g); tm = tf(g.tm_like)
g["outcome"] = np.select([p, tm, tf(g.novel_fold)], ["structural_precedent", "membrane_like", "no_precedent_novel_fold"], "no_precedent_cath_fold")
hc = pd.read_parquet(W / "s4_homology/clusters_step4.parquet"); hc = hc[hc.status == "unassigned"]; gk = dict(zip(hc.cluster, hc.group.astype(int)))
best = []
for db in ["ecod", "pdb", "cath4"]:
    x = pd.read_parquet(W / f"s6_annotate/struct_{db}.parquet", columns=["cluster", "qtm", "qcov", "target"])
    x["group"] = x.cluster.map(gk); x = x[x.group.isin(g.group)]
    b = x.sort_values("qtm", ascending=False).drop_duplicates("group")[["group", "qtm", "qcov", "target"]].assign(lib=db)
    best.append(b)
b = pd.concat(best).sort_values("qtm", ascending=False).drop_duplicates("group").set_index("group")
g = g.set_index("group"); g["best_qtm"] = b.qtm.reindex(g.index).fillna(0.0); g["best_qcov"] = b.qcov.reindex(g.index)
g["best_lib"] = b.lib.reindex(g.index); g["best_target"] = b.target.reindex(g.index)
out = g.reset_index()[["group", "s50", "domains", "clusters", "outcome", "best_qtm", "best_qcov", "best_lib", "best_target", "ecod_best", "top_pfam"]]
out.to_csv(O / "groups_scatter.tsv", sep="\t", index=False)
print(out.outcome.value_counts().to_string()); print(out.groupby("outcome").best_qtm.describe().round(3).to_string())
print("no-precedent groups with best qTM >= 0.5 (coverage < 0.7):", int(((out.outcome.str.startswith("no_prec")) & (out.best_qtm >= 0.5)).sum()))
