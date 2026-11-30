"""Step 5 (pipeline file s4d): merge unassigned putative superfamilies by profile homology.

Queries are the unassigned clusters; targets are all cluster HMMs (s4_omp.py clusters).
  merge link   between two UNASSIGNED clusters: probability >= homology_probability over >= homology_coverage of BOTH HMMs,
               in BOTH directions (reciprocal), and the clusters share a fold
  known link   from an unassigned cluster to a KNOWN or RELATED cluster: probability >= homology_probability over
               >= homology_coverage of EITHER HMM (one direction suffices), and the clusters share a fold
Shared fold between clusters: a step-1 fold-matched unit pair (>= 70% of both domains, TM >= 0.5) or, when step 1 has no
such pair (its hit list per query is capped), the same rule checked directly between the clusters' step-3 representatives.
Final groups are connected components over merge links. A group with any known link is `related`; otherwise `novel`.
A merged group is a novel fold only if none of its clusters matched a CATH fold in step 3.
The one-way alternative (merge links in either direction) is computed for comparison only.
Writes WORK/s4_homology/{clusters_step4.parquet, final_groups.parquet, step4_stats.json}.
Usage: s4d_merge.py CONFIG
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
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

CFG = json.load(open(sys.argv[1]))
P, PAR, T, R = CFG["paths"], CFG["params"], CFG["tools"], CFG["resources"]
W = Path(P["work"]); O = W / "s4_homology"; SHM = Path(R["shm"]) / "s4" / "rescue"
PR, CV, TM, FC = PAR["homology_probability"], PAR["homology_coverage"], PAR["fold_tm"], PAR["fold_cov"]
TH = os.environ.get("NSF_THREADS", str(R["threads"])); t0 = time.time()
log = lambda m: print(f"[s4d {time.time() - t0:7.0f}s] {m}", flush=True)
sh = lambda *a: subprocess.run([str(x) for x in a], check=True)


def fold_pairs_step1(lab: np.ndarray, want: np.ndarray, U: int) -> set:
    """Which of the candidate cluster pairs (keys min*U+max) have a step-1 fold-matched unit pair."""
    z = np.load(W / "s1_pairs/pairs.npz"); a, b = z["a"], z["b"]; found = []
    for i in range(0, len(a), 100_000_000):
        ca, cb = lab[a[i:i + 100_000_000]].astype(np.int64), lab[b[i:i + 100_000_000]].astype(np.int64)
        k = np.minimum(ca, cb) * U + np.maximum(ca, cb)
        found.append(np.unique(k[np.isin(k, want)]))
    return set(np.concatenate(found).tolist()) if found else set()


def fold_pairs_reps(pairs: list[tuple[int, int]]) -> tuple[set, set]:
    """Fold match checked directly between step-3 representatives. Returns (pairs passing the merge rule: >= 70% of both,
    max TM >= 0.5; pairs passing the containment rule: >= 70% of either domain with TM >= 0.5 normalised by it)."""
    if not pairs:
        return set(), set()
    rp = pd.read_parquet(W / "s3_cathfold/reps.parquet")
    involved = {c for p in pairs for c in p}; rp = rp[rp.cluster.isin(involved)]
    names = [l.rstrip("\n") for l in open(P["unit_reps"])]
    key = {}
    for l in open(P["unit_structdb"] + ".lookup"):
        k, nm, _ = l.split("\t", 2); key[nm.removesuffix(".pdb").removesuffix(".cif")] = k
    subprocess.run(["rm", "-rf", str(SHM)]); SHM.mkdir(parents=True)
    open(SHM / "keys.txt", "w").write("\n".join(sorted({key[names[u]] for u in rp.unit}, key=int)) + "\n")
    for suf in ["", "_ss", "_ca", "_h"]:
        sh(T["foldseek"], "createsubdb", SHM / "keys.txt", P["unit_structdb"] + suf, SHM / f"r{suf}", "--subdb-mode", "1", "-v", "1")
    sh(T["foldseek"], "search", SHM / "r", SHM / "r", SHM / "aln", SHM / "tmp", "-s", "9.5", "-e", "10", "--max-seqs", "4000", "-a",
       "--threads", TH, "-v", "1")
    sh(T["foldseek"], "convertalis", SHM / "r", SHM / "r", SHM / "aln", SHM / "aln.m8", "--format-output",
       "query,target,qtmscore,ttmscore,qstart,qend,qlen,tstart,tend,tlen", "--threads", TH, "-v", "1")
    x = pd.read_csv(SHM / "aln.m8", sep="\t", header=None, names=["q", "t", "qtm", "ttm", "qs", "qe", "ql", "ts", "te", "tl"])
    qc, tc = (x.qe - x.qs + 1) / x.ql, (x.te - x.ts + 1) / x.tl
    x["both"] = (np.maximum(x.qtm, x.ttm) >= TM) & (np.minimum(qc, tc) >= FC)
    x = x[((qc >= FC) & (x.qtm >= TM)) | ((tc >= FC) & (x.ttm >= TM))]
    cl_of = {names[u]: c for u, c in zip(rp.unit, rp.cluster)}
    strip = lambda s: s.str.replace(r"\.(pdb|cif)$", "", regex=True)
    ca, cb = strip(x.q).map(cl_of), strip(x.t).map(cl_of)
    ok_c = {(min(a, b), max(a, b)) for a, b in zip(ca, cb) if pd.notna(a) and pd.notna(b) and a != b}
    ok_b = {(min(a, b), max(a, b)) for a, b, f in zip(ca, cb, x.both) if f and pd.notna(a) and pd.notna(b) and a != b}
    subprocess.run(["rm", "-rf", str(SHM)])
    want = set(pairs)
    return ok_b & want, ok_c & want


def main() -> None:
    t = PAR["merge_threshold"]
    lab = np.load(W / f"s2_merge/labels_t{t}.npy"); U = int(lab.max()) + 1
    hc = pd.read_parquet(O / "clusters_s4c.parquet"); st = dict(zip(hc.name, hc.status)); c_of = dict(zip(hc.name, hc.cluster))
    x = pd.read_csv(O / "hits_clusters.tsv.gz", sep="\t")
    x = x[(x.prob >= PR) & (x["query"] != x.target)]
    qc = (x.qend - x.qstart + 1) / x.qlen; tc = (x.tend - x.tstart + 1) / x.tlen
    x = x.assign(both=np.minimum(qc, tc) >= CV, either=np.maximum(qc, tc) >= CV)
    x["qs"] = x["query"].map(st); x["ts"] = x.target.map(st)
    assert (x.qs == "unassigned").all(), "cluster-search queries must all be unassigned"
    assert x.ts.notna().mean() > 0.99, "cluster-search target names not mapping"
    uu = x[(x.ts == "unassigned") & x.both]
    dir_pairs = set(zip(uu["query"], uu.target))
    recip = {tuple(sorted(p)) for p in dir_pairs if (p[1], p[0]) in dir_pairs}
    oneway = {tuple(sorted(p)) for p in dir_pairs}
    kl = x[x.ts.isin(["known", "related"]) & x.either]
    kpairs = set(zip(kl["query"], kl.target))
    log(f"links before fold check: reciprocal {len(recip):,}, one-way {len(oneway):,}, to known/related {len(kpairs):,}")
    ckey = lambda a, b: min(c_of[a], c_of[b]) * U + max(c_of[a], c_of[b])
    cand = {ckey(a, b): (a, b) for a, b in list(oneway) + list(kpairs)}
    have = fold_pairs_step1(lab, np.fromiter(cand, np.int64), U)
    miss = [(min(c_of[a], c_of[b]), max(c_of[a], c_of[b])) for k, (a, b) in cand.items() if k not in have]
    log(f"step-1 fold match for {len(have):,} of {len(cand):,} linked cluster pairs; checking {len(miss):,} on representatives")
    rb, rc = fold_pairs_reps(miss)
    fold_merge = have | {a * U + b for a, b in rb}          # merges: both domains (as step 1)
    fold_known = have | {a * U + b for a, b in rc}          # links to known/related clusters: containment
    log(f"representatives confirm {len(rb):,} more (merge rule), {len(rc):,} more (containment rule)")
    recip_f = [p for p in recip if ckey(*p) in fold_merge]; oneway_f = [p for p in oneway if ckey(*p) in fold_merge]
    kl_f = [(a, b) for a, b in kpairs if ckey(a, b) in fold_known]; known_f = {a for a, _ in kl_f}
    sf_by = dict(zip(hc.name, hc.sf)); link_sfs = {}
    for a, b in kl_f:
        link_sfs.setdefault(a, set()).add(f"{b}:{sf_by.get(b)}")
    un = hc[hc.status == "unassigned"].reset_index(drop=True); idx = {n: i for i, n in enumerate(un.name)}

    def components(edges):
        if not edges:
            return np.arange(len(un))
        r = [idx[a] for a, _ in edges]; c = [idx[b] for _, b in edges]
        return connected_components(coo_matrix((np.ones(len(r)), (r, c)), shape=(len(un), len(un))), directed=False)[1]
    un["group"] = components(recip_f); un["group_oneway"] = components(oneway_f); un["known_link"] = un.name.isin(known_f)
    un["known_link_to"] = un.name.map(lambda n: " ".join(sorted(link_sfs.get(n, ()))))
    grp = un.groupby("group").agg(clusters=("cluster", "size"), units=("units", "sum"), domains=("domains", "sum"), s50=("s50", "sum"),
                                  rep_cluster=("cluster", "first"), novel_fold=("novel_fold", "all"), known_link=("known_link", "any"),
                                  known_link_to=("known_link_to", lambda s: " ".join(sorted(set(" ".join(s).split())))),
                                  members=("name", lambda s: " ".join(s)))
    grp["status"] = np.where(grp.known_link, "related", "novel")
    grp.reset_index().to_parquet(O / "final_groups.parquet")
    hc = hc.merge(un[["name", "group", "group_oneway", "known_link"]], on="name", how="left")
    hc.to_parquet(O / "clusters_step4.parquet")
    g1 = un.groupby("group_oneway").known_link.any()
    stats = {"unassigned_clusters": len(un), "merge_links_reciprocal": len(recip_f), "merge_links_oneway": len(oneway_f),
             "clusters_with_known_link": len(known_f), "fold_rescued_merge": len(rb), "fold_rescued_known": len(rc),
             "groups": len(grp), "novel_groups": int((grp.status == "novel").sum()), "related_groups": int((grp.status == "related").sum()),
             "novel_fold_groups": int(((grp.status == "novel") & grp.novel_fold).sum()),
             "largest_group_clusters": int(grp.clusters.max()) if len(grp) else 0,
             "oneway_groups": int(un.group_oneway.nunique()), "oneway_novel_groups": int((~g1).sum()),
             "oneway_largest_group_clusters": int(un.group_oneway.value_counts().max()) if len(un) else 0}
    json.dump(stats, open(O / "step4_stats.json", "w"), indent=1); log(f"DONE {stats}")


if __name__ == "__main__":
    main()
