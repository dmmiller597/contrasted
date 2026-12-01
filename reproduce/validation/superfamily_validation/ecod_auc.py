#!/usr/bin/env python3
"""E4 follow-up: does the homologue-vs-analogue AUC (Fig. 2c headline, TM 0.5-0.6 band, S20 test queries) hold when the
analogues are also non-homologous in ECOD?

Pairs: a1_pairs_with_distances.tsv.gz (same file and stratified AUC code as the VfHaAuc macros). ECOD H-group per CATH
domain from the natcomms_v7 CATH-ECOD overlap map (largest-cover ECOD domain; >= 50% of CATH residues).
Analogue subsets: ECOD same H-group as the query (ECOD calls them homologues), different H same X, different X, unmapped.
For each subset, homologues are kept and only the analogues are restricted; queries must keep both kinds.
AUC for ContrasTED distance (lower = homologue), Foldseek log bits and max TM-score; topology bootstrap 95% CI.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "reproduce/validation/homology"))
import within_fold as a1  # noqa: E402

p = pd.read_csv(ROOT / "outputs/analysis/reference_evidence/within_fold_homology/a1_pairs_with_distances.tsv.gz", sep="\t")
e = pd.read_csv(ROOT / "outputs/analysis/superfamily_validation/ecod_homology/ecod_all.tsv", sep="\t", header=None, names=["dom", "sf", "uid", "h", "cover"])
e = e.sort_values("cover", ascending=False).drop_duplicates("dom")
H = dict(zip(e.dom, e.h.astype(str)))
p = p[(p.split == "test") & (p.max_tm >= 0.5) & (p.max_tm < 0.6)].copy()
qh, rh = p["query"].map(H), p.reference.map(H)
X = lambda s: s.str.split(".").str[0]  # noqa: E731
p["ecod"] = np.select([qh.isna() | rh.isna(), qh == rh, X(qh) == X(rh)], ["unmapped", "same_H", "diff_H_same_X"], "diff_X")


def auc(t, label):
    both = t.groupby("query")["homologous"].agg(lambda h: 0 < h.sum() < len(h))
    t = t[t["query"].map(both)]
    out = {"subset": label, "queries": int(t["query"].nunique()), "homologue_pairs": int(t.homologous.sum()), "analogue_pairs": int((t.homologous == 0).sum())}
    for name, score in (("contrasted", -t.d_trained.to_numpy()), ("foldseek_bits", t.log_bits.fillna(-1).to_numpy()), ("max_tm", t.max_tm.to_numpy()),
                        ("prostt5_frozen", -t.d_frozen.to_numpy())):
        terms = a1.auc_terms(t, score)
        v = terms[1].sum() / terms[2].sum()
        lo, hi = a1.topology_bootstrap(t, terms, lambda k, terms=terms: terms[1][k].sum() / terms[2][k].sum())
        out[name] = round(float(v), 3)
        out[name + "_ci"] = [round(float(lo), 3), round(float(hi), 3)]
    return out


hom = p[p.homologous == 1]
rows = [auc(p, "all (published)")]
print("analogue pairs by ECOD relation:", p[p.homologous == 0].ecod.value_counts().to_dict())
print("homologue pairs by ECOD relation:", hom.ecod.value_counts().to_dict())
for s in ("same_H", "diff_H_same_X", "diff_X"):
    rows.append(auc(pd.concat([hom, p[(p.homologous == 0) & (p.ecod == s)]]), f"analogues {s}"))
rows.append(auc(pd.concat([hom, p[(p.homologous == 0) & p.ecod.isin(["diff_H_same_X", "diff_X"])]]), "analogues diff_H (any X)"))
r = pd.DataFrame(rows)
print(r.to_string(index=False))
r.to_csv(ROOT / "outputs/analysis/superfamily_validation/ecod_homology/auc_by_ecod.tsv", sep="\t", index=False)
json.dump(rows, open(ROOT / "outputs/analysis/superfamily_validation/ecod_homology/auc_by_ecod.json", "w"), indent=1)
