#!/usr/bin/env python3
"""Fig. 5b non-globular tile: a wider candidate pool than 35_fig5_gallery_candidates.py (Robin, numpy only).

Same eligibility, sample and ranking as the `nonglob` key of 35_fig5_gallery_candidates.py (outcome 6, partition bucket 10 = fails TED's globularity
filter, mean pLDDT >= 70; 20,000 random members, seed 20261114; ranked by summed distance from the class medians of rank-normalised length, SSE count
and mean pLDDT), but writes the 200 closest members instead of 8. The globularity ranking is then done locally from the TED API (normalised radius of
gyration, packing density) and CA contacts, so the chosen example stays typical in size, SSEs and confidence while being clearly non-globular.

usage: 38_fig5_nonglob_pool.py OUTDIR      -> OUTDIR/nonglob_pool.tsv (rank, store_row, id, nres, nsse, plddt)
"""
import sys

import numpy as np

T = "/SAN/orengolab/cath_plm/contrasted/ted_v6/"
V3 = T + "unassigned_protocol_v1/natcomms_v3_2026-11-08/"
N_KEEP = 200
out = sys.argv[1]

b_all = np.load(V3 + "partition_v11/domain_bucket.npy")
unc = np.flatnonzero(b_all != 0)
b = b_all[unc]
d = np.load(V3 + "arrays/dist_contrasted.npy", mmap_mode="r")[unc].astype(np.float32)
ns = np.load(V3 + "partition/props_nsse.npy", mmap_mode="r")[unc]
nr = np.load(V3 + "partition/props_nres.npy", mmap_mode="r")[unc]
pl = np.nan_to_num(np.load(V3 + "partition/props_plddt.npy", mmap_mode="r")[unc].astype(np.float32), nan=0)

# outcomes exactly as in 30_fig5_outcomes.py / 35_fig5_gallery_candidates.py (first match wins)
o = np.full(len(b), -1, np.int8)
rules = [b == 1, b == 2, b == 27, (d >= 0.25) & (d < 0.30), (ns >= 0) & (ns < 6), np.isin(b, [3, 4, 5]), np.isin(b, [10, 11, 12, 22, 23]),
         np.isin(b, [20, 21, 24, 25, 26])]
for k, m in enumerate(rules):
    o[(o < 0) & m] = k
assert (o >= 0).all()

# reproduce the RNG stream of 35_fig5_gallery_candidates.py: its keys are drawn in this order, and only `nonglob` is kept here
pos = np.full(len(b_all), -1, np.int64)
pos[unc] = np.arange(len(unc))
elig_order = [
    ("lowconf", (o == 6) & np.isin(b, [11, 12]) & (pl < 70)),
    ("nonglob", (o == 6) & (b == 10) & (pl >= 70)),
]
rng = np.random.default_rng(20261114)
for key, m in elig_order:
    idx = np.flatnonzero(m)
    s = rng.choice(idx, min(20000, len(idx)), replace=False)
    if key != "nonglob":
        continue
    feats = np.column_stack([nr[s], ns[s], pl[s]]).astype(float)
    rk = np.argsort(np.argsort(feats, axis=0), axis=0) / len(s)
    sel = s[np.argsort(np.abs(rk - 0.5).sum(1))[:N_KEEP]]
    print("nonglob eligible", len(idx), flush=True)

want = {int(unc[j]): j for j in sel}
ids = {}
with open(T + "projected_s20_seed40/ids.txt") as f:
    for i, line in enumerate(f):
        if i in want:
            ids[i] = line.strip()

with open(out + "/nonglob_pool.tsv", "w") as f:
    f.write("rank\tstore_row\tid\tnres\tnsse\tplddt\n")
    for r, j in enumerate(sel):
        row = int(unc[j])
        f.write(f"{r}\t{row}\t{ids[row]}\t{int(nr[j])}\t{int(ns[j])}\t{pl[j]:.1f}\n")
print("wrote", out + "/nonglob_pool.tsv")
