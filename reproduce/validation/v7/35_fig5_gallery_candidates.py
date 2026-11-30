#!/usr/bin/env python3
"""Fig. 5b gallery, second pass: composition of the low-confidence/non-globular outcome and ranked candidates per outcome (Robin, numpy only).

Outcomes as in 30_fig5_outcomes.py. Writes, to OUTDIR:
  class6_composition.tsv   outcome 6 (low confidence or non-globular) by partition bucket, with domains of mean pLDDT < 70
  candidates.tsv           per gallery key, the 8 members closest to the class medians of length, SSEs and mean pLDDT (rank-normalised; 20,000
                           random members, seed 20261114), with store row, domain id, bucket, pass-2 representative and its best PDB / library hit.
Gallery keys and eligibility:
  lowconf     outcome 6, partition bucket 11 or 12 (TED confidence filters), mean pLDDT < 70
  nonglob     outcome 6, partition bucket 10 (fails globularity with >= 6 SSEs), mean pLDDT >= 70
  match_pdb   outcome 7, bucket 20 (PDB chain match), mean pLDDT >= 70, member is its own pass-2 representative
  match_lib   outcome 7, bucket 21 (structure-library match), mean pLDDT >= 70, member is its own pass-2 representative
  foldonly, short, novel   as in 30_fig5_outcomes.py (mean pLDDT >= 70)
usage: 35_fig5_gallery_candidates.py OUTDIR
"""
import gzip
import sys

import numpy as np

T = "/SAN/orengolab/cath_plm/contrasted/ted_v6/"
V3 = T + "unassigned_protocol_v1/natcomms_v3_2026-11-08/"
R = T + "unassigned_protocol_v1/protocol_replication_2026-11-05/search/"
out = sys.argv[1]
b_all = np.load(V3 + "partition_v11/domain_bucket.npy")
unc = np.flatnonzero(b_all != 0)
b = b_all[unc]
d = np.load(V3 + "arrays/dist_contrasted.npy", mmap_mode="r")[unc].astype(np.float32)
ns = np.load(V3 + "partition/props_nsse.npy", mmap_mode="r")[unc]
nr = np.load(V3 + "partition/props_nres.npy", mmap_mode="r")[unc]
pl = np.nan_to_num(np.load(V3 + "partition/props_plddt.npy", mmap_mode="r")[unc].astype(np.float32), nan=0)
o = np.full(len(b), -1, np.int8)
rules = [b == 1, b == 2, b == 27, (d >= 0.25) & (d < 0.30), (ns >= 0) & (ns < 6), np.isin(b, [3, 4, 5]), np.isin(b, [10, 11, 12, 22, 23]),
         np.isin(b, [20, 21, 24, 25, 26])]
for k, m in enumerate(rules):
    o[(o < 0) & m] = k
assert (o >= 0).all()

with open(out + "/class6_composition.tsv", "w") as f:
    f.write("bucket\tdomains\tplddt_lt70\tmedian_plddt\tmedian_nsse\n")
    for bk in (10, 11, 12, 22, 23):
        m = (o == 6) & (b == bk)
        f.write(f"{bk}\t{int(m.sum())}\t{int((m & (pl < 70)).sum())}\t{float(np.median(pl[m])):.1f}\t{float(np.median(ns[m])):.0f}\n")
    m = o == 6
    f.write(f"all\t{int(m.sum())}\t{int((m & (pl < 70)).sum())}\t{float(np.median(pl[m])):.1f}\t{float(np.median(ns[m])):.0f}\n")
print(open(out + "/class6_composition.tsv").read(), flush=True)

# pass-2 membership of pool domains (code >= 20): store_row -> pass2 rep, library target
rep_of, lib_of = {}, {}
rows_by_code = {20: [], 21: []}
with gzip.open(V3 + "partition_v11/pass2_membership.tsv.gz", "rt") as f:
    next(f)
    for line in f:
        p = line.rstrip("\n").split("\t")
        c = int(p[2])
        if c in (20, 21):
            rows_by_code[c].append(int(p[1]))
            rep_of[int(p[1])] = p[0]
            lib_of[int(p[1])] = p[5]
print("membership read", {k: len(v) for k, v in rows_by_code.items()}, flush=True)

store_to_unc = {}  # filled lazily below
pos = np.full(len(b_all), -1, np.int64)
pos[unc] = np.arange(len(unc))

elig = {
    "lowconf": (o == 6) & np.isin(b, [11, 12]) & (pl < 70),
    "nonglob": (o == 6) & (b == 10) & (pl >= 70),
    "foldonly": (o == 5) & (pl >= 70),
    "short": (o == 4) & (pl >= 70),
    "novel": (o == 2) & (pl >= 70),
}
for key, c in (("match_pdb", 20), ("match_lib", 21)):
    m = np.zeros(len(b), bool)
    r = np.asarray(rows_by_code[c], np.int64)
    m[pos[r]] = True
    elig[key] = m & (o == 7) & (pl >= 70)

rng = np.random.default_rng(20261114)
picks = {}
for key, m in elig.items():
    idx = np.flatnonzero(m)
    s = rng.choice(idx, min(20000, len(idx)), replace=False) if key not in ("match_pdb", "match_lib") else rng.choice(idx, min(200000, len(idx)), replace=False)
    feats = np.column_stack([nr[s], ns[s], pl[s]]).astype(float)
    rk = np.argsort(np.argsort(feats, axis=0), axis=0) / len(s)
    order = np.argsort(np.abs(rk - 0.5).sum(1))
    picks[key] = (s[order[:400]], len(idx))  # trimmed below once ids are known
    print(key, "eligible", len(idx), flush=True)

want = {int(unc[j]) for v, _ in picks.values() for j in v}
ids = {}
with open(T + "projected_s20_seed40/ids.txt") as f:
    for i, line in enumerate(f):
        if i in want:
            ids[i] = line.strip()
print("ids", len(ids), flush=True)

# PDB hits of pass-2 reps: best qTM per rep among the wanted reps
reps_wanted = {rep_of.get(int(unc[j])) for v, _ in picks.values() for j in v} - {None}
best_pdb = {}
with open(R + "pdb.m8") as f:
    for line in f:
        q, t, ql, tl, tm, _ = line.split("\t", 5)
        if q in reps_wanted:
            tm = float(tm)
            if tm > best_pdb.get(q, ("", 0.0))[1]:
                best_pdb[q] = (t, tm)
print("pdb reps", len(best_pdb), flush=True)

with open(out + "/candidates.tsv", "w") as f:
    f.write("key\trank\tstore_row\tid\tbucket\tnres\tnsse\tplddt\td\teligible\tpass2\tpdb_hit\tpdb_qtm\tlib_target\n")
    for key, (sel, n_el) in picks.items():
        k = 0
        for j in sel:
            row = int(unc[j])
            rep = rep_of.get(row, "")
            if key in ("match_pdb", "match_lib") and rep != ids[row]:
                continue  # need the domain's own hit
            if key == "match_pdb" and rep not in best_pdb:
                continue
            hit, tm = best_pdb.get(rep, ("", 0.0))
            f.write(f"{key}\t{k}\t{row}\t{ids[row]}\t{int(b[j])}\t{int(nr[j])}\t{int(ns[j])}\t{pl[j]:.1f}\t{d[j]:.3f}\t{n_el}\t{rep}\t{hit}\t{tm:.3f}\t"
                    f"{lib_of.get(row, '')}\n")
            k += 1
            if k == 8:
                break
print(open(out + "/candidates.tsv").read())
