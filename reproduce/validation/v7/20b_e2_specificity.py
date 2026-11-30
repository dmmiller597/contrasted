#!/usr/bin/env python3
"""E2 specificity control: among exhaustive Foldseek hits that pass TM >= 0.5 and coverage >= 0.6, how often is the best-scoring one in the assigned SF, and how often is some OTHER SF
of the same topology also structurally supported? usage: 20b_e2_specificity.py ALIGN_DIR OUT.tsv"""
import csv, sys
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from v7lib import U, log

al, out = Path(sys.argv[1]), sys.argv[2]
M = U / "natcomms_v2_2026-11-07/midnight"
s = pd.read_csv(M / "sample.tsv", sep="\t", usecols=["domain", "accession", "class", "contrasted_h"])
labels = dict(l.split()[:2] for l in open("/SAN/orengolab/cath_plm/contrasted/ted_v6/unassigned_protocol_v1/ted_label_audit_2026-10-27/cath-domain-sf-list-c123-v4_4.txt") if l.strip())
assigned = s.set_index("domain")["contrasted_h"].to_dict()
topo = lambda x: ".".join(x.split(".")[:3])
best = {}  # query -> (bits, sf) of best structurally-passing hit
other_topo = defaultdict(set); same = set(); anyp = set()
with open(al / "hits_exhaustive.m8") as fh:
    for r in csv.reader(fh, delimiter="\t"):
        q, t = r[0], r[1]
        if q not in assigned:
            continue
        if min(float(r[6]), float(r[7])) < 0.5 or min(float(r[8]), float(r[9])) < 0.6:
            continue
        sf = labels.get(t, ""); bits = float(r[10]); anyp.add(q)
        if sf == assigned[q]:
            same.add(q)
        elif sf and topo(sf) == topo(assigned[q]):
            other_topo[q].add(sf)
        if q not in best or bits > best[q][0]:
            best[q] = (bits, sf)
props = pd.read_csv(al / "sample_nsse.tsv", sep="\t", na_values=["-"])
s = s.merge(props, on="domain", how="left")
s["glob"] = (s.nsse >= 6) & (s.nres >= 50) & (s.plddt >= 70)
s["pass_any"] = s.domain.isin(anyp); s["pass_same_sf"] = s.domain.isin(same)
s["pass_other_sf_same_topology"] = s.domain.map(lambda d: len(other_topo.get(d, ())) > 0)
s["n_other_sf_same_topology"] = s.domain.map(lambda d: len(other_topo.get(d, ())))
s["best_is_assigned"] = [best.get(d, (0, ""))[1] == a for d, a in zip(s.domain, s.contrasted_h)]
g = s[s["class"].isin(["co_tonly", "chft_tonly", "agreed"])].groupby(["class", "glob"]).agg(
    n=("domain", "size"), pass_same_sf=("pass_same_sf", "mean"), pass_other_sf_same_topology=("pass_other_sf_same_topology", "mean"),
    best_passing_hit_is_assigned_sf=("best_is_assigned", "mean"), median_other_sfs=("n_other_sf_same_topology", "median")).reset_index()
g.to_csv(out, sep="\t", index=False); print(g.round(4).to_string(index=False))
