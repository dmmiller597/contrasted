#!/usr/bin/env python3
"""E8 scoring: does merging a short unclassified domain with its chain neighbour bring it into the neighbour's superfamily, beyond what a random fragment would do?

For each pool item (fragment F, neighbour N with superfamily X): merged construct R = N+F (chain order) and control C = N+F' (F' = random short unclassified domain of similar length from another protein).
Success = nearest S95 reference of the merged construct is in X, d <= 0.25, length ratio >= 0.6, AND the merged construct is at least 0.03 closer to its nearest X member than N alone.
Primary quantity = success(R) - success(C), paired by neighbour; bootstrap over proteins. usage: 12_rechop_score.py OUTDIR
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
from v7lib import OUT, P, log

torch.set_num_threads(32)

outd = Path(sys.argv[1]); outd.mkdir(exist_ok=True)
pool = pd.read_csv(OUT / "rechop_pool.tsv", sep="\t")
G = torch.load(P / "ted_v6/s95_c123_knn_s20/index.pt", map_location="cpu")
Eg = G["embeddings"].float()
Eg = Eg / Eg.norm(dim=1, keepdim=True)
gl = np.load(P / "ted_v6/s95_c123_knn_s20/target_lengths.npy").astype(float)
sf_of = {}
for line in open("/SAN/orengolab/cath_plm/contrasted/ted_v6/unassigned_protocol_v1/ted_label_audit_2026-10-27/cath-domain-sf-list-c123-v4_4.txt"):
    a = line.split()
    if len(a) >= 2:
        sf_of[a[0]] = a[1]
gsf = np.array([sf_of.get(i, "") for i in G["ids"]])
members = {}
for i, s in enumerate(gsf):
    members.setdefault(s, []).append(i)
members = {k: np.asarray(v) for k, v in members.items()}
log(f"gallery {len(gsf):,} domains, {len(members):,} SFs")

emb, ids = [], []
for k in range(8):
    z = np.load(OUT / f"e8/emb_{k}.npz")
    ids.extend(z["id"].tolist()); emb.append(z["z"])
Z = torch.from_numpy(np.concatenate(emb).astype(np.float32))
Z = Z / Z.norm(dim=1, keepdim=True)
log(f"constructs {len(ids):,}")
tag = np.array([i.split("|")[0] for i in ids]); row = np.array([int(i.split("|")[1]) for i in ids])
pidx = {r: i for i, r in enumerate(pool["row"])}

store = np.load(P / "ted_v6/projected_s20_seed40/embeddings.npy", mmap_mode="r")
nb_rows = pool["nbr_row"].to_numpy()
order = np.argsort(nb_rows)
Nb = np.empty((len(pool), 128), np.float32)
Nb[order] = np.asarray(store[nb_rows[order]], dtype=np.float32)
Nb = torch.from_numpy(Nb); Nb = Nb / Nb.norm(dim=1, keepdim=True)


def nearest(Q, qlen=None):
    out_d, out_i = [], []
    for a in range(0, len(Q), 4096):
        s = Q[a : a + 4096] @ Eg.T
        v, j = s.max(1)
        out_d.append(1 - v.numpy()); out_i.append(j.numpy())
    return np.concatenate(out_d), np.concatenate(out_i)


def d_to_sf(Q, sfs):
    """Cosine distance from each row of Q to the nearest S95 member of its own superfamily label, batched per superfamily."""
    d = np.full(len(Q), np.nan)
    sfs = np.asarray(sfs)
    for sf in np.unique(sfs):
        m = members.get(sf)
        if m is None:
            continue
        ix = np.flatnonzero(sfs == sf)
        d[ix] = 1 - (Q[torch.from_numpy(ix)] @ Eg[m].T).max(1).values.numpy()
    return d


X = pool["X"].to_numpy()
d_nb_X = d_to_sf(Nb, X)
d_nb, j_nb = nearest(Nb)
pool["nbr_d_X"] = d_nb_X
pool["nbr_nn_is_X"] = (gsf[j_nb] == X) & (d_nb <= 0.25)
log(f"neighbour alone: NN in X and d<=0.25 for {pool['nbr_nn_is_X'].mean():.3f}")

res = []
for t in ("R", "C"):
    m = tag == t
    ii = np.array([pidx[r] for r in row[m]])
    Q = Z[torch.from_numpy(np.flatnonzero(m))]
    d_nn, j = nearest(Q)
    d_X = d_to_sf(Q, X[ii])
    # merged length: neighbour + fragment (control uses the control fragment's length)
    lf = pool["nres_f"].to_numpy()
    if t == "C":
        cr = pool["ctrl_idx"].to_numpy()[ii]
        lfrag = lf[cr]
    else:
        lfrag = lf[ii]
    ln = pool["nres_n"].to_numpy()[ii] + lfrag
    ratio = np.minimum(ln, gl[j]) / np.maximum(ln, gl[j])
    ok_assign = (gsf[j] == X[ii]) & (d_nn <= 0.25) & (ratio >= 0.6)
    closer = (d_X - d_nb_X[ii]) <= -0.03
    df = pd.DataFrame({"idx": ii, "kind": t, "d_nn": d_nn, "d_X": d_X, "assign_X": ok_assign, "closer": closer, "success": ok_assign & closer})
    res.append(df)
r = pd.concat(res)
r.to_csv(outd / "rechop_items.tsv", sep="\t", index=False)
R, C = (r[r.kind == k].set_index("idx") for k in ("R", "C"))
common = R.index.intersection(C.index)
pp = pool.iloc[common].copy()
for col in ("assign_X", "closer", "success"):
    pp[f"R_{col}"], pp[f"C_{col}"] = R.loc[common, col].to_numpy(), C.loc[common, col].to_numpy()
pp["baseline_nbr_assign"] = pp["nbr_nn_is_X"]
pp.to_csv(outd / "rechop_pairs.tsv", sep="\t", index=False)
rng = np.random.default_rng(20261112)


def summarize(df, label):
    prot = df["protein"].to_numpy()
    u, inv = np.unique(prot, return_inverse=True)
    out = {"group": label, "n": len(df)}
    for col in ("assign_X", "closer", "success"):
        a, b = df[f"R_{col}"].to_numpy(float), df[f"C_{col}"].to_numpy(float)
        sa, sb = np.bincount(inv, a), np.bincount(inv, b)
        cnt = np.bincount(inv).astype(float)
        idx = rng.integers(0, len(u), size=(2000, len(u)))
        diff = (sa[idx].sum(1) - sb[idx].sum(1)) / cnt[idx].sum(1)
        out.update({f"{col}_real": a.mean(), f"{col}_ctrl": b.mean(), f"{col}_excess": a.mean() - b.mean(), f"{col}_lo": np.quantile(diff, 0.025), f"{col}_hi": np.quantile(diff, 0.975)})
    return out


rows = [summarize(pp, "all")]
for k, g in pp.groupby("nbr_kind"):
    rows.append(summarize(g, f"neighbour={k}"))
pp["nsse_bin"] = pd.cut(pp["nsse_f"], [-1, 2, 5], labels=["0-2", "3-5"])
for k, g in pp.groupby("nsse_bin", observed=True):
    rows.append(summarize(g, f"fragment_nsse={k}"))
pp["len_bin"] = pd.cut(pp["nres_f"], [0, 30, 50, 80, 1000], labels=["<30", "30-49", "50-79", "80+"])
for k, g in pp.groupby("len_bin", observed=True):
    rows.append(summarize(g, f"fragment_len={k}"))
res_df = pd.DataFrame(rows)
res_df.to_csv(outd / "rechop_summary.tsv", sep="\t", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(res_df.round(4).to_string(index=False))
print("neighbour alone assigned to X (d<=0.25):", round(float(pool["nbr_nn_is_X"].mean()), 4))
