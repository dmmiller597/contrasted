"""Step 3: structural match of putative superfamilies to CATH S95 (containment rule).

For every cluster with >= hmm_min_s50 S50 clusters (main threshold), up to three diverse representative units are
searched against CATH S95 with Foldseek (no coverage prefilter): the unit with the most domains, then farthest-point
picks in ContrasTED space among the cluster's `rep_pool` largest units.
Fold match (comparison with known references): >= 70% of either domain aligned with TM >= 0.5 normalised by that domain,
    (qcov >= fold_cov and qTM >= fold_tm) or (tcov >= fold_cov and tTM >= fold_tm).
`symmetric` records whether the hit also passes the merge-mode rule (>= 70% of both, max TM >= 0.5).
Outputs (WORK/s3_cathfold):
  hits.parquet         every passing hit (cluster, unit, target, sf, qtm, ttm, qcov, tcov, evalue, alnlen, symmetric)
  cath_fold.parquet    one row per (cluster, sf) fold match: best_tm, any_symmetric, max_alnlen
  clusters_s3.parquet  cluster, n_reps, n_fold_sfs, novel_fold
  reps.parquet         cluster, unit (the representatives searched)
Usage: s3_cathfold.py CONFIG
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

CFG = json.load(open(sys.argv[1]))
P, PAR, T, R = CFG["paths"], CFG["params"], CFG["tools"], CFG["resources"]
W = Path(P["work"]); OUT = W / "s3_cathfold"; OUT.mkdir(parents=True, exist_ok=True)
SHM = Path(R["shm"]) / "s3"; SHM.mkdir(parents=True, exist_ok=True)
FS = T["foldseek"]; TH = os.environ.get("NSF_THREADS", str(R["threads"])); t0 = time.time()
TM, COV = PAR["fold_tm"], PAR["fold_cov"]
N_REPS, POOL, CHUNK = PAR.get("s3_reps", 3), PAR.get("s3_rep_pool", 20), PAR.get("s3_chunk", 300000)
log = lambda m: print(f"[s3 {time.time() - t0:7.0f}s] {m}", flush=True)
sh = lambda *a: subprocess.run([str(x) for x in a], check=True)
COLS = "query,target,qtmscore,ttmscore,qstart,qend,qlen,tstart,tend,tlen,evalue,alnlen"


def eligible(cl: pd.DataFrame) -> pd.DataFrame:
    e = cl[cl.s50 >= PAR["hmm_min_s50"]].sort_values(["s50", "cluster"], ascending=[False, True])
    if os.environ.get("NSF_LIMIT"):  # smoke tests only: the largest N putative superfamilies
        e = e.head(int(os.environ["NSF_LIMIT"]))
    return e


def diverse_reps(u: pd.DataFrame, sums: np.ndarray) -> pd.DataFrame:
    """u: cluster, unit, domains (only the rep_pool largest units per cluster, largest first)."""
    out_c, out_u = [], []
    for c, g in u.groupby("cluster", sort=False):
        units = g.unit.values
        if len(units) <= 1:
            out_c.append(c); out_u.append(units[0]); continue
        x = sums[units].astype(np.float32); x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
        pick = [0]; dmin = 1 - x @ x[0]
        while len(pick) < min(N_REPS, len(units)):
            j = int(np.argmax(dmin)); pick.append(j); dmin = np.minimum(dmin, 1 - x @ x[j])
        out_c += [c] * len(pick); out_u += [int(units[j]) for j in pick]
    return pd.DataFrame({"cluster": out_c, "unit": out_u})


def main() -> None:
    t = PAR["merge_threshold"]
    cl = pd.read_parquet(W / f"s2_merge/clusters_t{t}.parquet"); lab = np.load(W / f"s2_merge/labels_t{t}.npy")
    unit_pos = np.load(P["unit_rep_pos"]); reps = np.unique(unit_pos)
    dom_per_u = np.bincount(np.searchsorted(reps, unit_pos), minlength=len(reps))
    e = eligible(cl); elig = set(e.cluster.tolist())
    u = pd.DataFrame({"cluster": lab, "domains": dom_per_u, "unit": np.arange(len(lab))})
    u = u[u.cluster.isin(elig)].sort_values(["cluster", "domains", "unit"], ascending=[True, False, True]).groupby("cluster").head(POOL)
    sums = np.load(P["unit_sums"], mmap_mode="r")
    assert sums.shape[0] == len(lab), "unit sums do not match the unit order"
    rp = diverse_reps(u, sums); rp.to_parquet(OUT / "reps.parquet")
    log(f"{len(elig):,} clusters with >= {PAR['hmm_min_s50']} S50 clusters; {len(rp):,} representatives")
    names = [l.rstrip("\n") for l in open(P["unit_reps"])]
    assert len(names) == len(lab)
    key = {}
    for l in open(P["unit_structdb"] + ".lookup"):
        k, nm, _ = l.split("\t", 2); key[nm.removesuffix(".pdb").removesuffix(".cif")] = k
    qk = sorted({key[names[i]] for i in rp.unit}, key=int)
    sf = dict(l.split()[:2] for l in open(P["cath_sf_list"]) if l.strip() and not l.startswith("#"))
    unit_of = {names[i]: i for i in rp.unit.unique()}
    clus_of = rp.groupby("unit").cluster.apply(list).to_dict()   # a unit belongs to exactly one cluster
    parts = []
    for k0 in range(0, len(qk), CHUNK):
        part = OUT / f"hits_part{k0 // CHUNK}.parquet"
        if part.exists():
            parts.append(part); continue
        subprocess.run(["rm", "-rf", str(SHM)]); SHM.mkdir(parents=True)
        open(SHM / "keys.txt", "w").write("\n".join(qk[k0:k0 + CHUNK]) + "\n")
        for suf in ["", "_ss", "_ca", "_h"]:
            sh(FS, "createsubdb", SHM / "keys.txt", P["unit_structdb"] + suf, SHM / f"q{suf}", "--subdb-mode", "1", "-v", "1")
        sh(FS, "search", SHM / "q", P["cath_structdb"], SHM / "aln", SHM / "tmp", "-s", PAR.get("s3_sensitivity", 9.5), "-e", "10",
           "--max-seqs", "2000", "-a", "--threads", TH, "-v", "1")
        sh(FS, "convertalis", SHM / "q", P["cath_structdb"], SHM / "aln", SHM / "aln.m8", "--format-output", COLS, "--threads", TH, "-v", "1")
        # keep only hits passing the containment rule (the rule is fixed; any later floor only removes rows)
        sh("bash", "-c", f"awk -F'\\t' 'BEGIN{{OFS=\"\\t\"}} {{qc=($6-$5+1)/$7; tc=($9-$8+1)/$10; "
                         f"if ((qc>={COV} && $3>={TM}) || (tc>={COV} && $4>={TM})) print $1,$2,$3,$4,qc,tc,$11,$12}}' "
                         f"{SHM}/aln.m8 > {SHM}/pass.tsv")
        x = pd.read_csv(SHM / "pass.tsv", sep="\t", header=None, names=["q", "t", "qtm", "ttm", "qcov", "tcov", "evalue", "alnlen"])
        x["unit"] = x.q.str.replace(r"\.(pdb|cif)$", "", regex=True).map(unit_of)
        x["sf"] = x.t.str.replace(r"\.(pdb|cif)$", "", regex=True).map(sf)
        if len(x):
            assert x.sf.notna().mean() > 0.99, f"CATH target names not mapping to superfamilies ({x.sf.notna().mean():.2%})"
            assert x.unit.notna().mean() > 0.99, "query names not mapping to units"
        x = x[x.unit.notna() & x.sf.notna()].copy(); x["unit"] = x.unit.astype(np.int64)
        x["cluster"] = x.unit.map(lambda v: clus_of[v][0])
        x["symmetric"] = (np.maximum(x.qtm, x.ttm) >= TM) & (np.minimum(x.qcov, x.tcov) >= COV)
        x.drop(columns=["q"]).to_parquet(str(part) + ".tmp"); os.rename(str(part) + ".tmp", part)
        parts.append(part); log(f"chunk {k0 // CHUNK}: {len(qk[k0:k0 + CHUNK]):,} queries, {len(x):,} passing hits")
    x = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    x.to_parquet(OUT / "hits.parquet")
    x["best_tm"] = np.maximum(x.qtm, x.ttm)
    fold = x.groupby(["cluster", "sf"]).agg(best_tm=("best_tm", "max"), any_symmetric=("symmetric", "any"),
                                            max_alnlen=("alnlen", "max")).reset_index()
    fold.to_parquet(OUT / "cath_fold.parquet")
    c3 = pd.DataFrame({"cluster": sorted(elig)})
    c3["n_reps"] = c3.cluster.map(rp.groupby("cluster").size()).fillna(0).astype(int)
    c3["n_fold_sfs"] = c3.cluster.map(fold.groupby("cluster").size()).fillna(0).astype(int)
    c3["novel_fold"] = c3.n_fold_sfs == 0
    c3["fold_symmetric"] = c3.cluster.isin(set(fold.cluster[fold.any_symmetric]))
    c3.to_parquet(OUT / "clusters_s3.parquet")
    stats = {"clusters": len(c3), "representatives": len(rp), "with_fold_match": int((~c3.novel_fold).sum()),
             "with_symmetric_fold_match": int(c3.fold_symmetric.sum()), "candidate_novel_folds": int(c3.novel_fold.sum()),
             "cluster_sf_pairs": len(fold), "passing_hits": len(x)}
    json.dump(stats, open(OUT / "stats.json", "w"), indent=1)
    for p in parts:
        p.unlink()
    subprocess.run(["rm", "-rf", str(SHM)])
    log(f"DONE {stats}")


if __name__ == "__main__":
    main()
