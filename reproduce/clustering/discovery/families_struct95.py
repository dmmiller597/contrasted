"""v11 section 1 (PRESPEC_novel_utility.md): step-3 representatives of clusters in novel groups (>= 5 S50) against ECOD F40 and PDB chains with
the step-3 CATH settings (Foldseek -s 9.5 -e 10 --max-seqs 2000 -a, no coverage prefilter). Keeps hits passing the step-3 containment rule
(>= fold_cov of either domain, TM >= fold_tm normalised by that domain) and flags `covered` (qcov >= fold_cov and qTM >= fold_tm).
Writes WORK/v11/struct95_<db>.parquet (cluster, unit, target, qtm, ttm, qcov, tcov, evalue, alnlen, covered). Resumable per chunk.
Usage: families_struct95.py CONFIG
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

CFG = json.load(open(sys.argv[1])); P, PAR, T, R, AN = CFG["paths"], CFG["params"], CFG["tools"], CFG["resources"], CFG["annotation"]
W = Path(P["work"]); O = W / "v11"; O.mkdir(exist_ok=True); SH = Path(R["shm"]) / "v11_struct"
FS = T["foldseek"]; TH = os.environ.get("NSF_THREADS", "96"); TM, COV = PAR["fold_tm"], PAR["fold_cov"]
COLS = "query,target,qtmscore,ttmscore,qstart,qend,qlen,tstart,tend,tlen,evalue,alnlen"
CHUNK = 300_000; t0 = time.time()
log = lambda m: print(f"[v11s {time.time() - t0:7.0f}s] {m}", flush=True)
sh = lambda *a: subprocess.run([str(x) for x in a], check=True)

ga = pd.read_parquet(W / "s6_annotate/groups_annot.parquet")
hc = pd.read_parquet(W / "s4_homology/clusters_step4.parquet"); un = hc[hc.status == "unassigned"].copy(); un["group"] = un.group.astype(int)
nov = set(ga.group[(ga.status == "novel") & (ga.s50 >= PAR["report_tiers"][0])])
qcl = set(un.cluster[un.group.isin(nov)])
rp = pd.read_parquet(W / "s3_cathfold/reps.parquet"); rp = rp[rp.cluster.isin(qcl)]
names = [l.rstrip("\n") for l in open(P["unit_reps"])]
key = {}
for l in open(P["unit_structdb"] + ".lookup"):
    k, nm, _ = l.split("\t", 2); key[nm.removesuffix(".pdb").removesuffix(".cif")] = k
unit_of = {names[u]: int(u) for u in rp.unit}; clus_of = dict(zip(rp.unit, rp.cluster))
qk = sorted({key[names[u]] for u in rp.unit}, key=int)
log(f"{len(nov):,} novel groups >= {PAR['report_tiers'][0]} S50; {len(qcl):,} clusters; {len(qk):,} representatives")
for db in ("ecod", "pdb"):
    out = O / f"struct95_{db}.parquet"
    if out.exists():
        log(f"{db}: done"); continue
    tdb = AN["dbs"][db]["db"]; parts = []
    for c0 in range(0, len(qk), CHUNK):
        part = O / f"struct95_{db}_part{c0 // CHUNK}.parquet"
        if part.exists():
            parts.append(part); continue
        subprocess.run(["rm", "-rf", str(SH)]); SH.mkdir(parents=True)
        open(SH / "keys.txt", "w").write("\n".join(qk[c0:c0 + CHUNK]) + "\n")
        for suf in ["", "_ss", "_ca", "_h"]:
            sh(FS, "createsubdb", SH / "keys.txt", P["unit_structdb"] + suf, SH / f"q{suf}", "--subdb-mode", "1", "-v", "1")
        sh(FS, "search", SH / "q", tdb, SH / "aln", SH / "tmp", "-s", "9.5", "-e", "10", "--max-seqs", "2000", "-a", "--threads", TH, "-v", "1")
        sh(FS, "convertalis", SH / "q", tdb, SH / "aln", SH / "aln.m8", "--format-output", COLS, "--threads", TH, "-v", "1")
        sh("bash", "-c", f"awk -F'\\t' 'BEGIN{{OFS=\"\\t\"}} {{qc=($6-$5+1)/$7; tc=($9-$8+1)/$10; "
                         f"if ((qc>={COV} && $3>={TM}) || (tc>={COV} && $4>={TM})) print $1,$2,$3,$4,qc,tc,$11,$12}}' {SH}/aln.m8 > {SH}/pass.tsv")
        x = pd.read_csv(SH / "pass.tsv", sep="\t", header=None, names=["q", "target", "qtm", "ttm", "qcov", "tcov", "evalue", "alnlen"],
                        dtype={"q": str, "target": str})
        strip = lambda s: s.str.replace(r"\.(pdb|cif|gz)$", "", regex=True)
        x["unit"] = strip(x.q).map(unit_of); x["target"] = strip(x.target)
        assert x.unit.notna().all(), "query names not mapping to units"
        x = x.drop(columns="q").astype({"unit": np.int64}); x["cluster"] = x.unit.map(clus_of)
        x["covered"] = (x.qcov >= COV) & (x.qtm >= TM)
        x.to_parquet(str(part) + ".tmp"); os.rename(str(part) + ".tmp", part); parts.append(part)
        log(f"{db} chunk {c0 // CHUNK}: {len(x):,} passing hits")
    x = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    x.to_parquet(str(out) + ".tmp"); os.rename(str(out) + ".tmp", out)
    for p in parts:
        p.unlink()
    log(f"{db}: {len(x):,} hits, {x.cluster.nunique():,} clusters")
subprocess.run(["rm", "-rf", str(SH)])
log("DONE")
