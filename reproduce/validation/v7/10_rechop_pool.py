#!/usr/bin/env python3
"""E8 pool: short unclassified domains (nsse < 6, no TED v1.1 superfamily) whose neighbouring TED domain in the same protein has a superfamily.

Neighbour = row r-1 or r+1 inside the same protein run (store rows of one protein are contiguous; TED numbering follows chain order, checked against chopping later).
Neighbour SF X = sf_h if bucket 0 (TED v1.1 H) else sf_c if bucket 1 (gain). 100,000 pool domains sampled (rng key v7rechop); control fragments are other pool
domains from different proteins with length within +-20% (nearest in length after a random shuffle).
Outputs (OUT/): rechop_pool.tsv (row, nbr_row, side, nbr_kind, X, nres_f, nres_n, nsse_f, ...), rechop_ids.txt (every id to extract).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from v7lib import A, IDS, OUT, load_arrays, log

N_POOL = 100_000
rng = np.random.default_rng(int.from_bytes(b"v7rechop", "big") % 2**32)
g = load_arrays()
bucket, nsse, nres = (np.asarray(g[k]) for k in ("bucket", "nsse", "nres"))
sf_h, sf_c = np.asarray(g["sf_h"]), np.asarray(g["sf_c"])
starts = np.load(A / "prot_run_starts.npy")
n = len(bucket)
prot = np.searchsorted(starts, np.arange(n), side="right") - 1
short = (bucket != 0) & (nsse >= 0) & (nsse < 6) & (nres >= 16)
has_sf = (bucket == 0) | (bucket == 1)


def nbr_ok(shift):
    r = np.arange(n)
    q = r + shift
    ok = (q >= 0) & (q < n)
    ok[ok] &= prot[q[ok]] == prot[r[ok]]
    ok[ok] &= has_sf[q[ok]]
    return ok


left, right = nbr_ok(-1), nbr_ok(1)
cand = np.flatnonzero(short & (left | right))
log(f"short unclassified {short.sum():,}; with an SF-carrying neighbour {len(cand):,}")
pick = np.sort(rng.choice(cand, size=min(N_POOL, len(cand)), replace=False))
side = np.where(left[pick] & right[pick], rng.integers(0, 2, len(pick)) * 2 - 1, np.where(left[pick], -1, 1))
nb = pick + side
pool = pd.DataFrame({"row": pick, "nbr_row": nb, "side": side, "protein": prot[pick]})
pool["nbr_kind"] = np.where(bucket[nb] == 0, "v11_H", "gain")
pool["X"] = [g["codes"][sf_h[b]] if bucket[b] == 0 else g["codes"][sf_c[b]] for b in nb]
pool["nres_f"], pool["nsse_f"], pool["nres_n"] = nres[pick], nsse[pick], nres[nb]
# control fragment: a different pool member of similar length from another protein
order = rng.permutation(len(pool))
ln = pool["nres_f"].to_numpy()[order]
srt = np.argsort(ln, kind="stable")
pos = np.empty(len(order), int)
pos[srt] = np.arange(len(order))
ctrl = np.full(len(pool), -1)
for i in range(len(pool)):
    for off in (1, -1, 2, -2, 3, -3):  # nearest in length among the shuffled pool
        j = pos[i] + off
        if 0 <= j < len(order):
            k = order[srt[j]]
            o = order[i]
            if pool["protein"].iat[k] != pool["protein"].iat[o] and abs(ln[srt[j]] - ln[i]) <= 0.2 * ln[i]:
                ctrl[o] = k
                break
pool["ctrl_idx"] = ctrl
pool["ctrl_row"] = np.where(ctrl >= 0, pool["row"].to_numpy()[np.maximum(ctrl, 0)], -1)
pool.to_csv(OUT / "rechop_pool.tsv", sep="\t", index=False)
need = set(pool["row"]) | set(pool["nbr_row"]) | set(pool["ctrl_row"][pool["ctrl_row"] >= 0])
log(f"pool {len(pool):,}; control found for {(ctrl >= 0).mean():.3f}; rows needing sequences {len(need):,}")
ids = {}
with open(IDS, "rb") as fh:
    for i, line in enumerate(fh):
        if i in need:
            ids[i] = line.rstrip().decode()
        if i % 50_000_000 == 0:
            log(f"scan {i:,}")
pd.Series(ids, name="id").rename_axis("row").to_csv(OUT / "rechop_rowid.tsv", sep="\t")
(OUT / "rechop_ids.txt").write_text("\n".join(ids.values()) + "\n")
log("done")
