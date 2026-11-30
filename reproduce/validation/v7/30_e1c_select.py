#!/usr/bin/env python3
"""E1c curator packet, step 1 (Robin): 300 gains + 150 decoys + 30 agreed controls with their CATH reference domains (PRESPEC E1c).

Gains (300): hc 3 globular-like x 4 bands (50 each), hc 3 single-helix (30), hc 3 other non-globular (30), hc 5 globular-like (40).
Decoys (150): further hc 3 / hc 5 gains (same strata proportions) shown with the nearest S95 domain of a DIFFERENT superfamily of the same CATH topology (hard decoy).
Controls (30): agreed (hc 1, TED v1.1 H) domains with their nearest reference of the assigned superfamily.
usage: 30_e1c_select.py   -> e1c/items.tsv (blinded sheet) and e1c/key.tsv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
from v7lib import OUT, P, SEED, log

E = OUT / "e1c"; E.mkdir(exist_ok=True)
rng = np.random.default_rng(SEED + 3)
fr = pd.read_csv(OUT / "frame.tsv", sep="\t", dtype={"sf_c": str, "sf_h": str, "acc": str})
fr["sh"] = fr["sf_c"].fillna("").str.startswith("1.20.5.")
used = set()


def take(df, n):
    df = df[~df["id"].isin(used)]
    s = df.sample(n=min(n, len(df)), random_state=int(rng.integers(1 << 30)))
    used.update(s["id"])
    return s


gains = []
for b in range(4):
    gains.append(take(fr[(fr.cls == "gain_co") & fr.glob & (fr.band == b)], 50).assign(stratum=f"co_glob_band{b}"))
gains.append(take(fr[(fr.cls == "gain_co") & ~fr.glob & fr.sh], 30).assign(stratum="co_single_helix"))
gains.append(take(fr[(fr.cls == "gain_co") & ~fr.glob & ~fr.sh], 30).assign(stratum="co_other_nonglobular"))
gains.append(take(fr[(fr.cls == "gain_ct") & fr.glob], 40).assign(stratum="ct_glob"))
gains = pd.concat(gains).assign(kind="gain")
dec = []
for b in range(4):
    dec.append(take(fr[(fr.cls == "gain_co") & fr.glob & (fr.band == b)], 25).assign(stratum=f"co_glob_band{b}"))
dec.append(take(fr[(fr.cls == "gain_co") & ~fr.glob & fr.sh], 15).assign(stratum="co_single_helix"))
dec.append(take(fr[(fr.cls == "gain_co") & ~fr.glob & ~fr.sh], 15).assign(stratum="co_other_nonglobular"))
dec.append(take(fr[(fr.cls == "gain_ct") & fr.glob], 20).assign(stratum="ct_glob"))
dec = pd.concat(dec).assign(kind="decoy")
ctl = take(fr[(fr.cls == "ctrl_agreed") & fr.glob], 30).assign(stratum="agreed_control", kind="control")
items = pd.concat([gains, dec, ctl], ignore_index=True)
log(f"items {len(items)}: " + str(items.kind.value_counts().to_dict()))

G = torch.load(P / "ted_v6/s95_c123_knn_s20/index.pt", map_location="cpu")
Eg = G["embeddings"].float(); Eg = Eg / Eg.norm(dim=1, keepdim=True)
sf_of = dict(l.split()[:2] for l in open("/SAN/orengolab/cath_plm/contrasted/ted_v6/unassigned_protocol_v1/ted_label_audit_2026-10-27/cath-domain-sf-list-c123-v4_4.txt") if l.strip())
gsf = np.array([sf_of.get(i, "") for i in G["ids"]]); gid = np.array(G["ids"])
topo = np.array([".".join(s.split(".")[:3]) for s in gsf])
store = np.load(P / "ted_v6/projected_s20_seed40/embeddings.npy", mmap_mode="r")
rows = items["row"].to_numpy(); order = np.argsort(rows)
Z = np.empty((len(items), 128), np.float32); Z[order] = np.asarray(store[rows[order]], dtype=np.float32)
Z = torch.from_numpy(Z); Z = Z / Z.norm(dim=1, keepdim=True)
ref, ref_sf, ref_d = [], [], []
for i, r in enumerate(items.itertuples()):
    X = r.sf_c if r.kind != "control" else r.sf_h
    s = (Z[i] @ Eg.T).numpy()
    if r.kind == "decoy":
        m = (topo == ".".join(X.split("."))[:0] + ".".join(X.split(".")[:3])) & (gsf != X) & (gsf != "")
    else:
        m = gsf == X
    if not m.any():
        ref.append(""); ref_sf.append(""); ref_d.append(np.nan); continue
    j = np.flatnonzero(m)[np.argmax(s[m])]
    ref.append(gid[j]); ref_sf.append(gsf[j]); ref_d.append(1 - s[j])
items["ref_domain"], items["ref_sf"], items["ref_d"] = ref, ref_sf, ref_d
items = items[items["ref_domain"] != ""].reset_index(drop=True)
items["item"] = [f"I{k:03d}" for k in rng.permutation(len(items))]
items.sort_values("item").to_csv(E / "key.tsv", sep="\t", index=False)
sheet = items.sort_values("item")[["item", "id", "ref_domain"]].rename(columns={"id": "query_ted_domain", "ref_domain": "reference_cath_domain"})
sheet["claimed_cath_superfamily"] = items.sort_values("item")["ref_sf"].values
sheet["verdict"] = ""; sheet["confidence"] = ""; sheet["notes"] = ""
sheet.to_csv(E / "items.tsv", sep="\t", index=False)
log(f"written {len(sheet)} items; decoys with a same-topology other-SF reference: {int((items.kind == 'decoy').sum())}")
