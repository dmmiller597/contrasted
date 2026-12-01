"""Step 1b: fold-matched unit pairs -> integer pairs with ContrasTED distances.

Input: Foldseek search output of unit representatives against each other, already filtered to fold matches
(max(qTM, tTM) >= fold_tm and coverage >= fold_cov of both; one gzipped TSV per search chunk: q, t, E, bits, qTM, tTM,
qcov, tcov). Each chunk is converted once (cached as npz, so chunks can be converted as soon as the search writes them);
then all chunks are merged, unordered pairs deduplicated (best TM kept), and the ContrasTED cosine distance between the
two unit centroids computed on the GPU. All pairs are written to pairs.npz (a < b, int32; tm float16; d float32).

Usage: s1_pairs.py CONFIG [--convert-only]
"""
from __future__ import annotations

import glob
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

CFG = json.load(open(sys.argv[1]))
P, PAR = CFG["paths"], CFG["params"]
OUT = Path(P["work"]) / "s1_pairs"; OUT.mkdir(parents=True, exist_ok=True)
t0 = time.time()
log = lambda m: print(f"[s1 {time.time() - t0:7.0f}s] {m}", flush=True)
_names = None


def _init():
    global _names
    import pandas as pd
    _names = pd.Index([l.rstrip("\n") for l in open(P["unit_reps"])])


def convert(path: str) -> str:
    """One search chunk -> npz of (a, b, tm) unit indices, a < b."""
    import pandas as pd
    dst = OUT / (Path(path).name.split(".")[0] + ".npz")
    if dst.exists():
        return str(dst)
    A, B, T = [], [], []
    for x in pd.read_csv(path, sep="\t", header=None, usecols=[0, 1, 4, 5, 6, 7], names=["q", "t", "qtm", "ttm", "qc", "tc"],
                         dtype={"q": str, "t": str, "qtm": np.float32, "ttm": np.float32, "qc": np.float32, "tc": np.float32},
                         chunksize=20_000_000):
        tm = np.maximum(x.qtm.values, x.ttm.values)
        ok = (tm >= PAR["fold_tm"]) & (x.qc.values >= PAR["fold_cov"]) & (x.tc.values >= PAR["fold_cov"])
        u = _names.get_indexer(x.q.values); v = _names.get_indexer(x.t.values)
        ok &= (u >= 0) & (v >= 0) & (u != v)
        A.append(np.minimum(u, v)[ok].astype(np.int32)); B.append(np.maximum(u, v)[ok].astype(np.int32)); T.append(tm[ok].astype(np.float16))
    tmp = dst.with_suffix(".tmp.npz")
    np.savez(tmp, a=np.concatenate(A), b=np.concatenate(B), tm=np.concatenate(T)); tmp.rename(dst)
    return str(dst)


def main() -> None:
    chunks = sorted(glob.glob(f"{P['fold_pairs_dir']}/chunk_*.tsv.gz"))
    log(f"{len(chunks)} search chunks")
    with ProcessPoolExecutor(max_workers=min(8, len(chunks)), initializer=_init) as ex:
        done = list(ex.map(convert, chunks))
    log("chunks converted")
    if "--convert-only" in sys.argv:
        return
    uniq = OUT / "unique.npz"
    if uniq.exists():
        z = np.load(uniq); a, b, tm = z["a"], z["b"], z["tm"]
    else:
        a = np.concatenate([np.load(f)["a"] for f in done]); b = np.concatenate([np.load(f)["b"] for f in done])
        tm = np.concatenate([np.load(f)["tm"] for f in done])
        n_units = sum(1 for _ in open(P["unit_reps"]))
        key = a.astype(np.int64) * n_units + b
        order = np.lexsort((-tm.astype(np.float32), key)); key, a, b, tm = key[order], a[order], b[order], tm[order]
        first = np.r_[True, key[1:] != key[:-1]]; a, b, tm = a[first], b[first], tm[first]; del key, order, first
        np.savez(OUT / "unique.tmp.npz", a=a, b=b, tm=tm); (OUT / "unique.tmp.npz").rename(uniq)
    log(f"unique fold-matched unit pairs: {len(a):,}")
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda:0")
    S = np.load(P["unit_sums"]).astype(np.float32); S /= np.linalg.norm(S, axis=1, keepdims=True)
    C = torch.from_numpy(S).to(dev); del S
    d = np.empty(len(a), np.float32); step = 10_000_000  # ~5 GB of gathered rows per batch
    for s in range(0, len(a), step):
        ia = torch.from_numpy(a[s:s + step].astype(np.int64)).to(dev); ib = torch.from_numpy(b[s:s + step].astype(np.int64)).to(dev)
        d[s:s + step] = (1 - (C[ia] * C[ib]).sum(1)).cpu().numpy()
    # all fold-matched pairs are kept: step 2 uses those within the merge threshold, step 4 uses all of them as fold matches
    np.savez(OUT / "pairs.tmp.npz", a=a, b=b, tm=tm, d=d); (OUT / "pairs.tmp.npz").rename(OUT / "pairs.npz")
    stats = {"chunks": len(chunks), "unique_fold_pairs": int(len(a)),
             **{f"pairs_d_le_{t}": int((d <= t).sum()) for t in sorted({PAR["merge_threshold"], *PAR["sensitivity_thresholds"]})}}
    json.dump(stats, open(OUT / "stats.json", "w"), indent=1)
    log(f"DONE {stats}")


if __name__ == "__main__":
    main()
