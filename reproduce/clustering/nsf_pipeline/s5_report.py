"""Step 6 (pipeline file s5): report, in sequence-diversity tiers (>= k S50 clusters):
  known    clusters assigned to a known CATH superfamily (profile hit + fold match); containment-only assignments split
           into cluster-within-known-domain (chopping difference) and known-domain-within-cluster (multi-domain type)
  related  clusters with a profile hit to a known superfamily but no fold match, plus merged groups linked to a known or
           related cluster
  novel    putative novel superfamilies (merged groups), split known fold / novel fold; one-way merging for comparison
Annotations (external databases, transmembrane, quality, taxa) are added by a separate step.
Writes WORK/s5_report/{report_tiers.tsv, report.json}.
Usage: s5_report.py CONFIG
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

CFG = json.load(open(sys.argv[1])); P, PAR = CFG["paths"], CFG["params"]; CV = PAR["homology_coverage"]
W = Path(P["work"]); O = W / "s5_report"; O.mkdir(parents=True, exist_ok=True)
tiers = [PAR["report_min_s50"], *PAR["report_tiers"]]


def main() -> None:
    t = PAR["merge_threshold"]
    s2 = json.load(open(W / "s2_merge/summary.json"))
    hc = pd.read_parquet(W / "s4_homology/clusters_step4.parquet"); g = pd.read_parquet(W / "s4_homology/final_groups.parquet")
    kn = hc[hc.status == "known"]; rc = hc[hc.status == "related"]; nh = hc[hc.status == "no_hmm"]
    nov = g[g.status == "novel"]; rg = g[g.status == "related"]
    ow = hc[hc.status == "unassigned"].groupby("group_oneway").agg(s50=("s50", "sum"), kl=("known_link", "any"))
    rows = []
    for k in tiers:
        n = nov[nov.s50 >= k]
        rows.append({"min_s50": k, "stage2_clusters": s2[str(t)]["tiers_by_s50"][str(k)]["clusters"],
                     "known": int((kn.s50 >= k).sum()),
                     "known_cluster_within_known": int(((kn.s50 >= k) & (kn.symmetric == False) & (kn.qcov >= CV)).sum()),
                     "known_known_within_cluster": int(((kn.s50 >= k) & (kn.symmetric == False) & (kn.qcov < CV)).sum()),
                     "related_known_within_cluster": int(((rc.s50 >= k) & (rc.symmetric == False) & (rc.qcov < CV)).sum()),
                     "related_profile": int((rc.s50 >= k).sum()), "related_via_link": int((rg.s50 >= k).sum()),
                     "novel_superfamilies": len(n), "novel_known_fold": int((~n.novel_fold).sum()), "novel_fold": int(n.novel_fold.sum()),
                     "novel_domains": int(n.domains.sum()), "novel_oneway_merging": int(((ow.s50 >= k) & ~ow.kl).sum()),
                     "no_hmm": int((nh.s50 >= k).sum())})
    tab = pd.DataFrame(rows); tab.to_csv(O / "report_tiers.tsv", sep="\t", index=False)
    rep = {"merge_threshold": t, "tiers": rows, "stage2_sensitivity": {k: v["tiers_by_s50"] for k, v in s2.items()},
           "s1": json.load(open(W / "s1_pairs/stats.json")), "s3": json.load(open(W / "s3_cathfold/stats.json")),
           "s4c": json.load(open(W / "s4_homology/s4c_stats.json")), "s4d": json.load(open(W / "s4_homology/step4_stats.json"))}
    json.dump(rep, open(O / "report.json", "w"), indent=1)
    print(tab.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
