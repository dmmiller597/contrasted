#!/usr/bin/env python3
"""E4 surrogate: ContrasTED and Foldseek assignments for ECOD F40 domains released after CATH v4.4 (2023-09-13), scored against ECOD H-groups through the CATH-ECOD map.

usage: CUDA_VISIBLE_DEVICES=k 22_e4_embed_score.py OUTDIR
Reads e4/new_aa.fasta, e4/new_3di.fasta (names '<uid>_<chain>'), e4/new_uids.tsv, e4/hits_fs.m8 (optional: Foldseek vs CATH S95 with the TED v6 settings), ecod/cath_ecod_map.tsv.
Outputs: e4_items.tsv, e4_summary.tsv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
import embedlib7 as el
from v7lib import OUT, P, SEED, log

outd = Path(sys.argv[1]); outd.mkdir(exist_ok=True)
E = OUT / "e4"


def fasta(path):
    d, cur = {}, None
    for line in open(path):
        if line[0] == ">":
            cur = line[1:].split()[0]
        else:
            d[cur] = d.get(cur, "") + line.strip()
    return d


aa, di = fasta(E / "new_aa.fasta"), fasta(E / "new_3di.fasta")
uid = pd.Series({k: str(int(k.split("_")[0])) for k in aa})
single = uid[~uid.duplicated(keep=False)]
ids = [k for k in single.index if k in di and len(aa[k]) == len(di[k]) and 16 <= len(aa[k]) <= 1000]
log(f"records {len(aa):,}; single-chain domains {len(single):,}; embeddable {len(ids):,}")
tok, model, head = el.load("cuda")
Z = []
for s in range(0, len(ids), 5000):
    ch = ids[s : s + 5000]
    _, z = el.project(model, tok, head, {i: aa[i] for i in ch}, {i: di[i] for i in ch})
    Z.append(z)
    log(f"{s + len(ch):,}/{len(ids):,}")
Z = torch.from_numpy(np.concatenate(Z))
G = torch.load(P / "ted_v6/s95_c123_knn_s20/index.pt", map_location="cpu")
Eg = G["embeddings"].float(); Eg = Eg / Eg.norm(dim=1, keepdim=True)
gl = np.load(P / "ted_v6/s95_c123_knn_s20/target_lengths.npy").astype(float)
sf_of = dict(l.split()[:2] for l in open("/SAN/orengolab/cath_plm/contrasted/ted_v6/unassigned_protocol_v1/ted_label_audit_2026-10-27/cath-domain-sf-list-c123-v4_4.txt") if l.strip())
gsf = np.array([sf_of.get(i, "") for i in G["ids"]])
dn, jn = [], []
for a in range(0, len(Z), 4096):
    v, j = (Z[a : a + 4096] @ Eg.T).max(1)
    dn.append(1 - v.numpy()); jn.append(j.numpy())
dn, jn = np.concatenate(dn), np.concatenate(jn)
ln = np.array([len(aa[i]) for i in ids], float)
ratio = np.minimum(ln, gl[jn]) / np.maximum(ln, gl[jn])
items = pd.DataFrame({"name": ids, "uid": [single[i] for i in ids], "len": ln, "ct_d": dn, "ct_sf": gsf[jn], "ct_ratio": ratio})
items["ct_assigned"] = (items.ct_d <= 0.25) & (items.ct_ratio >= 0.6)
nu = pd.read_csv(E / "new_uids.tsv", sep="\t", dtype=str)
items = items.merge(nu[["uid", "pdb", "h_id", "h_name", "t_name"]], on="uid", how="left")

# Foldseek arm: HomCheck gate on TED v6 settings; hits file from 23_e4_foldseek.sh
fsp = E / "hits_fs.m8"
if fsp.exists() and fsp.stat().st_size:
    h = pd.read_csv(fsp, sep="\t", header=None, names="query target evalue qtm ttm qcov tcov bits".split(), dtype={"query": str, "target": str})
    h = h.sort_values(["query", "bits"], ascending=[True, False]).drop_duplicates("query")
    h["fs_sf"] = h["target"].map(sf_of)
    h["fs_assigned"] = (h.evalue <= 0.01) & (np.minimum(h.qtm, h.ttm) >= 0.5) & (np.minimum(h.qcov, h.tcov) >= 0.6)
    items = items.merge(h[["query", "fs_sf", "fs_assigned", "evalue"]].rename(columns={"query": "name", "evalue": "fs_evalue"}), on="name", how="left")
    items["fs_assigned"] = items["fs_assigned"].fillna(False)
else:
    items["fs_sf"], items["fs_assigned"] = "", False

M = pd.read_csv(OUT / "ecod/cath_ecod_map.tsv", sep="\t", dtype={"sf": str, "ecod_h": str})
mappable = set(M.loc[M.mappable, "sf"])
share = {(r.sf, r.ecod_h): r.share for r in M.itertuples()}
h_in_map = set(M.loc[M.mappable, "ecod_h"][M.loc[M.mappable, "share"] >= 0.10])  # ECOD H-groups that some mappable CATH SF covers
items["h_has_cath"] = items["h_id"].isin(h_in_map)
rng = np.random.default_rng(SEED)
topo = lambda s: ".".join(s.split(".")[:3])
bytopo = {}
for s in mappable:
    bytopo.setdefault(topo(s), []).append(s)
for arm in ("ct", "fs"):
    sf = items[f"{arm}_sf"].fillna("")
    asg = items[f"{arm}_assigned"].astype(bool)
    ok = [(share.get((s, h), 0.0) >= 0.10) if (a and s in mappable) else np.nan for s, h, a in zip(sf, items["h_id"], asg, strict=True)]
    items[f"{arm}_compat"] = ok
    dec = []
    for s, h, a in zip(sf, items["h_id"], asg, strict=True):
        c = [t for t in bytopo.get(topo(s), []) if t != s] if (a and s in mappable) else []
        dec.append((share.get((c[rng.integers(len(c))], h), 0.0) >= 0.10) if c else np.nan)
    items[f"{arm}_decoy_compat"] = dec
items.to_csv(outd / "e4_items.tsv", sep="\t", index=False)

rows = []
for arm, label in (("ct", "ContrasTED"), ("fs", "Foldseek (TED v6 gate)")):
    for grp, m in (("all", items.h_id.notna()), ("ECOD H has CATH counterpart", items.h_has_cath), ("ECOD H without CATH counterpart", ~items.h_has_cath & items.h_id.notna())):
        d = items[m]
        a = d[f"{arm}_assigned"].astype(bool)
        c = d.loc[a, f"{arm}_compat"].dropna().astype(float)
        dc = d.loc[a, f"{arm}_decoy_compat"].dropna().astype(float)
        rows.append({"method": label, "group": grp, "n_domains": len(d), "coverage": a.mean(), "n_assigned": int(a.sum()), "n_evaluable_assigned": len(c),
                     "concordance": c.mean() if len(c) else np.nan, "decoy_compat": dc.mean() if len(dc) else np.nan})
res = pd.DataFrame(rows)
res.to_csv(outd / "e4_summary.tsv", sep="\t", index=False)
pd.set_option("display.width", 220)
print(res.round(4).to_string(index=False))
