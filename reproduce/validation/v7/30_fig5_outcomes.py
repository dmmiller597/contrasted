#!/usr/bin/env python3
"""Fig. 5a: one outcome per TED v1.1 domain without a superfamily, crossed with its TED v1.1 label (Foldseek topology, Foldclass topology, none),
and a typical member of each outcome for the structure gallery.

Outcome, first match wins: ContrasTED superfamily (bucket 1); Foldseek-only superfamily (2); candidate novel fold (27); near miss (ContrasTED distance
0.25-0.30); short (< 6 SSEs); fold only (TED v1.1 or HomCheck topology, buckets 3-5); low confidence or non-globular (10-12, 22, 23); matches a known
structure (20, 21, 24-26). Typical member: among 20,000 random members with pLDDT >= 70 (low-confidence class: any pLDDT), the one closest to the class
medians of residues, SSEs and pLDDT (rank-normalised). Seed 20261114.
usage: 30_fig5_outcomes.py OUTDIR
"""
import json
import sys

import numpy as np
import pandas as pd

V3 = "/SAN/orengolab/cath_plm/contrasted/ted_v6/unassigned_protocol_v1/natcomms_v3_2026-11-08/"
A = "/SAN/orengolab/cath_plm/contrasted/ted_v6/unassigned_protocol_v1/assignment_audit_2026-11-05/aligned_296M/"
out = sys.argv[1]
b = np.load(V3 + "partition_v11/domain_bucket.npy")
unc = np.flatnonzero(b != 0)
b = b[unc]
v = np.load(A + "v11_state.npy", mmap_mode="r")[unc]
d = np.load(V3 + "arrays/dist_contrasted.npy", mmap_mode="r")[unc].astype(np.float32)
ns = np.load(V3 + "partition/props_nsse.npy", mmap_mode="r")[unc]
nr = np.load(V3 + "partition/props_nres.npy", mmap_mode="r")[unc]
pl = np.nan_to_num(np.load(V3 + "partition/props_plddt.npy", mmap_mode="r")[unc].astype(np.float32), nan=0)
names = ["ContrasTED superfamily", "Foldseek superfamily", "Candidate novel fold", "Near miss", "Short", "Fold only", "Low confidence or non-globular",
         "Matches known structure"]
o = np.full(len(b), -1, np.int8)
rules = [b == 1, b == 2, b == 27, (d >= 0.25) & (d < 0.30), (ns >= 0) & (ns < 6), np.isin(b, [3, 4, 5]), np.isin(b, [10, 11, 12, 22, 23]),
         np.isin(b, [20, 21, 24, 25, 26])]
for k, m in enumerate(rules):
    o[(o < 0) & m] = k
assert (o >= 0).all(), np.unique(b[o < 0])
src = np.where(v == 2, 0, np.where(v == 3, 1, 2))  # Foldseek topology, Foldclass topology, no label
ct = pd.crosstab(pd.Series(src, name="source").map({0: "Foldseek topology", 1: "Foldclass topology", 2: "No label"}),
                 pd.Series(o, name="outcome").map(dict(enumerate(names))))
ct.to_csv(out + "/outcome_crosstab.tsv", sep="\t")
print(ct.to_string()); print("total", int(ct.values.sum()))
rng = np.random.default_rng(20261114)
pick = {}
for k, nm in enumerate(names):
    idx = np.flatnonzero(o == k)
    if k != 6:
        idx = idx[pl[idx] >= 70]
    s = rng.choice(idx, min(20000, len(idx)), replace=False)
    feats = np.column_stack([nr[s], ns[s], pl[s]]).astype(float)
    r = np.argsort(np.argsort(feats, axis=0), axis=0) / len(s)
    j = s[np.argmin(np.abs(r - 0.5).sum(1))]
    pick[nm] = {"row": int(unc[j]), "nres": int(nr[j]), "nsse": int(ns[j]), "plddt": float(pl[j]), "d": float(d[j]), "bucket": int(b[j])}
json.dump(pick, open(out + "/typical.json", "w"), indent=1)
print(json.dumps(pick, indent=1))
