"""v11 section 5 summary (PRESPEC_novel_utility.md, Amendments 1-3).

Clustered conservation: Benjamini-Hochberg over testable tasks of each set separately (novel; validation), q < 0.01 on p_clustered.
Candidate site: clustered AND patch_ok (largest conserved patch with >= 3 residues in the two least-buried quintiles).
Validation (eligible validation tasks):
  per-domain AUROC of ScoreCons for annotated site residues (median, IQR), over eligible tasks with >= 1 site
  candidate-site hit rate: sum over testable tasks of [candidate site holds a site residue] / number of testable tasks, against the random
  rate sum of P(burial-matched random set of the patch's size holds one) over the same tasks (tasks without a candidate site add 0 to both)
  success criterion (fixed in the pre-spec): median AUROC >= 0.70 AND hit rate >= 2 x random rate
Novel groups: shares eligible / testable / clustered / candidate site, overall and by structural tier (group_tiers.tsv) and Pfam coverage
class (pfam_units.tsv); headline = dark or sparse groups with a candidate site.
Writes WORK/v11/summary/conservation_tasks.tsv and conservation_summary.json. Usage: conservation_summary.py CONFIG
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CFG = json.load(open(sys.argv[1])); W = Path(CFG["paths"]["work"]); V = W / "v11"; O = V / "summary"; O.mkdir(exist_ok=True)
rows = []
for f in glob.glob(str(V / "conservation/results/*.json")):
    r = json.load(open(f)); r.pop("patch", None); rows.append(r)
t = pd.DataFrame(rows)
for c in ("eligible", "testable", "patch_ok", "patch_hit"):
    t[c] = t.get(c, False).fillna(False).astype(bool)


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)


t["q_clustered"] = np.nan
for s in ("novel", "validation"):
    m = (t.set == s) & t.testable & t.p_clustered.notna()
    t.loc[m, "q_clustered"] = bh(t.loc[m, "p_clustered"])
t["clustered"] = t.q_clustered < 0.01
t["candidate_site"] = t.clustered & t.patch_ok
out = {"tasks": t.groupby(["set", "status"]).size().rename("n").reset_index().to_dict("records")}

v = t[t.set == "validation"]; ve = v[v.eligible]; vt = v[v.testable]
au = ve.auroc[(ve.n_sites >= 1) & ve.auroc.notna()]
hit = (vt.candidate_site & vt.patch_hit).sum(); rnd = (vt.random_patch_hit_p.fillna(0) * vt.candidate_site).sum()
val = {"tasks": len(v), "eligible": len(ve), "testable": len(vt), "clustered": int(vt.clustered.sum()), "candidate_site": int(vt.candidate_site.sum()),
       "auroc_n": int(len(au)), "auroc_median": float(au.median()), "auroc_q1": float(au.quantile(.25)), "auroc_q3": float(au.quantile(.75)),
       "candidate_hit_rate": float(hit / len(vt)) if len(vt) else None, "random_hit_rate": float(rnd / len(vt)) if len(vt) else None}
val["hit_ratio"] = val["candidate_hit_rate"] / val["random_hit_rate"] if val["random_hit_rate"] else None
# secondary, not part of the criterion: the conserved patch regardless of clustering
pt = vt[vt.patch_size.fillna(0) > 0]
val["patch_any_hit_rate"] = float(pt.patch_hit.mean()) if len(pt) else None
val["patch_any_random_rate"] = float(pt.random_patch_hit_p.mean()) if len(pt) else None
val["criterion_pass"] = bool(val["auroc_median"] >= 0.70 and val["hit_ratio"] is not None and val["hit_ratio"] >= 2)
out["validation"] = val

n = t[t.set == "novel"].copy(); n["group"] = n.group.astype(int)
gt = pd.read_csv(O / "group_tiers.tsv", sep="\t").set_index("group")
pu = pd.read_csv(O / "pfam_units.tsv", sep="\t"); pu = pu[pu.set == "novel"].assign(group=lambda x: x.unit.str[1:].astype(int)).set_index("group")
n["tier"] = n.group.map(gt.tier); n["coverage"] = n.group.map(pu.coverage).fillna("no_scan")
n["s50"] = n.group.map(gt.s50)


def rates(x):
    return {"groups": len(x), "eligible": int(x.eligible.sum()), "testable": int(x.testable.sum()), "clustered": int(x.clustered.sum()),
            "candidate_site": int(x.candidate_site.sum()), "median_aligned": float(x.n_aligned.median())}


out["novel"] = {"all": rates(n), "by_tier": {k: rates(g) for k, g in n.groupby("tier")}, "by_coverage": {k: rates(g) for k, g in n.groupby("coverage")}}
dk = n[n.coverage.isin(["dark", "sparse"])]
out["novel"]["headline_dark_or_sparse_with_candidate_site"] = int(dk.candidate_site.sum())
out["novel"]["dark_never_seen_with_candidate_site"] = int((dk.candidate_site & (dk.tier == "never")).sum())
t.to_csv(O / "conservation_tasks.tsv", sep="\t", index=False)
json.dump(out, open(O / "conservation_summary.json", "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
