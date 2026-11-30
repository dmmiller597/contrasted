"""Step 4c: classify every putative superfamily against CATH (before any merging).

Comparison with known references uses the containment coverage mode:
  profile hit  HHblits probability >= homology_probability over >= homology_coverage of EITHER HMM (cluster vs TEDLH)
  fold match   step 3 (>= fold_cov of either domain, TM >= fold_tm normalised by that domain)
Status per cluster:
  known      profile hit AND fold match to the same superfamily; assigned to the one with the highest probability
  related    profile hit, but no fold match to any profile-hit superfamily (homologous to a known superfamily)
  unassigned no profile hit; goes on to the merge step (no_hmm: MSA failed, so profile homology could not be tested)
`symmetric` flags whether the deciding profile hit also covers >= homology_coverage of BOTH HMMs.
Writes WORK/s4_homology/clusters_s4c.parquet, s4c_stats.json and SHM/s4/unassigned.txt (query list for s4_omp clusters).
Usage: s4c_classify.py CONFIG
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CFG = json.load(open(sys.argv[1]))
P, PAR, R = CFG["paths"], CFG["params"], CFG["resources"]
W = Path(P["work"]); O = W / "s4_homology"; S = Path(R["shm"]) / "s4"
PR, CV = PAR["homology_probability"], PAR["homology_coverage"]


def sf_of_hit(targets: pd.Series, sf_of: dict) -> pd.Series:
    """CATH superfamily of a TEDLH hit. HHR names are HMM names, e.g. '3.40.50.720|3gqvA02|S779385|ca' (superfamily first);
    ffindex keys are '<cath domain>_<id>'. Both forms are handled; > 99% must map."""
    first = targets.str.split("|").str[0]
    sf = first.where(first.str.fullmatch(r"\d+\.\d+\.\d+\.\d+"), targets.str.split("_").str[0].map(sf_of))
    if len(sf):
        assert sf.notna().mean() > 0.99, f"TEDLH hit names not mapping to superfamilies ({sf.notna().mean():.2%}), e.g. {targets.iloc[0]}"
    return sf


def profile_hits(path: Path) -> pd.DataFrame:
    x = pd.read_csv(path, sep="\t")
    qc = (x.qend - x.qstart + 1) / x.qlen; tc = (x.tend - x.tstart + 1) / x.tlen
    x["contain"] = np.maximum(qc, tc) >= CV; x["symmetric"] = np.minimum(qc, tc) >= CV
    x["qcov"], x["tcov"], x["alnres"] = qc, tc, x.qend - x.qstart + 1
    return x[(x.prob >= PR) & x.contain]


def main() -> None:
    hc = pd.read_csv(O / "hmm_clusters.tsv", sep="\t")
    idx = S / "cdb" / "self_a3m.ffindex"
    if not idx.exists():   # /dev/shm cleared (e.g. reboot): use the persisted copy
        idx = O / "cluster_hmm_db" / "self_a3m.ffindex"
    have = {l.split("\t")[0].removesuffix(".a3m") for l in open(idx)}
    c3 = pd.read_parquet(W / "s3_cathfold/clusters_s3.parquet").set_index("cluster")
    fold = pd.read_parquet(W / "s3_cathfold/cath_fold.parquet")
    sf_of = dict(l.split()[:2] for l in open(P["cath_sf_list"]) if l.strip() and not l.startswith("#"))
    y = profile_hits(O / "hits_tedlh.tsv.gz"); y["sf"] = sf_of_hit(y.target, sf_of)
    # best hit per (cluster, SF); probability saturates at 100, so ties are broken by E-value, score, then symmetric coverage
    ORDER, ASC = ["prob", "evalue", "score", "symmetric"], [False, True, False, False]
    y = y.sort_values(["query", "sf", *ORDER], ascending=[True, True, *ASC], kind="mergesort").drop_duplicates(["query", "sf"])
    c_of = dict(zip(hc.name, hc.cluster)); y["cluster"] = y["query"].map(c_of)
    assert y.cluster.notna().all(), "profile-hit queries not in hmm_clusters.tsv"
    fset = set(zip(fold.cluster, fold.sf)); y["fold"] = [(c, s) in fset for c, s in zip(y.cluster, y.sf)]
    hc = hc.set_index("name"); hc["novel_fold"] = hc.cluster.map(c3.novel_fold)
    assert hc.novel_fold.notna().all(), "clusters missing from step 3"
    hc["has_hmm"] = hc.index.isin(have)
    kn = y[y.fold].sort_values(ORDER, ascending=ASC, kind="mergesort").drop_duplicates("query").set_index("query")
    rel = y[~y["query"].isin(kn.index)].sort_values(ORDER, ascending=ASC, kind="mergesort").drop_duplicates("query").set_index("query")
    hc["status"] = np.where(~hc.has_hmm, "no_hmm", "unassigned")
    hc.loc[hc.index.isin(rel.index), "status"] = "related"; hc.loc[hc.index.isin(kn.index), "status"] = "known"
    best = pd.concat([kn, rel])
    for col in ["sf", "target", "prob", "evalue", "score", "qcov", "tcov", "alnres", "qlen", "tlen", "symmetric"]:
        hc[col] = best[col].reindex(hc.index)          # the deciding hit, for audit
    hc["profile_sfs"] = y.groupby("query").sf.apply(lambda s: " ".join(sorted(s))).reindex(hc.index)
    hc = hc.reset_index()
    hc.to_parquet(O / "clusters_s4c.parquet")
    open(S / "unassigned.txt", "w").write("".join(n + "\n" for n in hc.name[hc.status == "unassigned"]))
    st = {s: int((hc.status == s).sum()) for s in ["known", "related", "unassigned", "no_hmm"]}
    st["known_symmetric"] = int(((hc.status == "known") & (hc.symmetric == True)).sum())
    st["related_symmetric"] = int(((hc.status == "related") & (hc.symmetric == True)).sum())
    st["related_with_novel_fold"] = int(((hc.status == "related") & hc.novel_fold).sum())
    json.dump(st, open(O / "s4c_stats.json", "w"), indent=1); print("[s4c]", st, flush=True)


if __name__ == "__main__":
    main()
