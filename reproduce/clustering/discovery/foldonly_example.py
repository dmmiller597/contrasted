"""Fig. 5b example for 'Fold label only' after the census reorder (2026-11-23): the outcome now holds only fold-labelled domains that pass the pool
filters (all HomCheck T-seeds). Rule as the other Fig. 5b tiles: among 20,000 random members (seed 20261114), the members closest to the outcome's
medians of length, SSEs and mean pLDDT (rank-normalised), with each one's HomCheck rank-1 Foldseek CATH S95 hit (t_seeds.tsv.gz).
Masks as paper_data.py. Writes WORK/paper/foldonly_candidates.tsv. Usage: foldonly_example.py CONFIG
"""

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))  # repository root
from reproduce.paths import SAN_PLM  # noqa: E402  (set in .env)
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CFG = json.load(open(sys.argv[1])); W = Path(CFG["paths"]["work"]); O = W / "paper"
TED = f"{SAN_PLM}/ted_v6/"; UP = TED + "unassigned_protocol_v1/"; V3 = UP + "natcomms_v3_2026-11-08/"
b = np.load(V3 + "partition_v11/domain_bucket.npy"); N = len(b)
nsse = np.load(V3 + "partition/props_nsse.npy", mmap_mode="r"); nres = np.load(V3 + "partition/props_nres.npy", mmap_mode="r")
plp = np.load(V3 + "partition/props_plddt.npy", mmap_mode="r")
prow = np.load(O / "pool_store_rows.npy"); in_pool = np.zeros(N, bool); in_pool[prow] = True
hr = np.load(TED + "unassigned_hdbscan_v1/rows.npy").astype(np.int64)
is_t = np.zeros(N, bool); is_t[hr] = np.load(TED + "unassigned_hdbscan_v1/is_tseed.npy")
q = {k: np.load(UP + f"step1/{k}.npy") for k in ["consensus", "plddt", "packing_density", "norm_rg"]}
cp = np.unique(q["consensus"][np.searchsorted(hr, prow)])
fail = np.zeros(N, bool); fail[hr] = ~(np.isin(q["consensus"], cp) & (q["plddt"] > 70) & (q["packing_density"] > 10.333) & (q["norm_rg"] < 0.356))
uni = b != 0; short = (np.asarray(nsse) >= 0) & (np.asarray(nsse) < 6)
fo = uni & (b != 1) & (b != 2) & ~in_pool & ~short & ~fail & (np.isin(b, [3, 4, 5]) | is_t)
idx = np.flatnonzero(fo); print("fold label only", len(idx))
rng = np.random.default_rng(20261114)
s = np.sort(rng.choice(idx, min(20000, len(idx)), replace=False))
feats = np.column_stack([np.asarray(nres[s]), np.asarray(nsse[s]), np.nan_to_num(np.asarray(plp[s], np.float32))]).astype(float)
rk = np.argsort(np.argsort(feats, axis=0), axis=0) / len(s)
order = np.argsort(np.abs(rk - 0.5).sum(1))[:8]
pick = s[order]; want = {int(r): k for k, r in enumerate(pick)}; ids = {}
with open(TED + "projected_s20_seed40/ids.txt") as f:
    for i, line in enumerate(f):
        if i in want:
            ids[i] = line.rstrip("\n")
t = pd.read_csv(TED + "assignments/homcheck_c_fs/t_seeds.tsv.gz", sep="\t").set_index("query_id")
rows = []
for k, r in enumerate(pick):
    i = ids[int(r)]; h = t.loc[i]
    rows.append({"rank": k, "store_row": int(r), "id": i, "bucket": int(b[r]), "nres": int(nres[r]), "nsse": int(nsse[r]), "plddt": round(float(plp[r]), 1),
                 "cath_hit": h.foldseek_neighbor, "cath_sf": h.veto_h, "evalue": h.evalue, "qtm": h.qtmscore, "qcov": h.qcov, "tcov": h.tcov})
d = pd.DataFrame(rows); d.to_csv(O / "foldonly_candidates.tsv", sep="\t", index=False)
print("medians: nres", float(np.median(nres[s])), "nsse", float(np.median(nsse[s])), "plddt", float(np.median(np.asarray(plp[s], np.float32))))
print(d.to_string(index=False))
