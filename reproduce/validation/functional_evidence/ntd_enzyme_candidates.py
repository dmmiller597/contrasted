#!/usr/bin/env python3
"""Fig. 4 illustration, option 2: NTD pathogen domains assigned by ContrasTED alone whose nearest same-superfamily reviewed domain has annotated catalytic residues.

Query: NTD domains (ntd_domains.tsv) with bucket 1 (ContrasTED gain), hc 3 (ContrasTED-only), mean pLDDT >= 85, >= 100 residues, >= 6 SSEs.
Reference pool: domains of reviewed proteins (dom_table) with >= 2 Swiss-Prot ACT_SITE residues in the domain, superfamily from TED v1.1.
For each query, nearest pool domain of the query's ContrasTED superfamily in the production embedding space (cosine).
usage: ntd_enzyme_candidates.py OUT.tsv
"""
import gzip
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from domain_data import OUT, P, log

E = np.load(P / "ted_v6/projected_s20_seed40/embeddings.npy", mmap_mode="r")
ntd = pd.read_csv(OUT / "ntd_domains.tsv", sep="\t", dtype={"sf_c": str, "acc": str})
q = ntd[(ntd.bucket == 1) & (ntd.hc == 3) & (ntd.plddt >= 85) & (ntd.nres >= 100) & (ntd.nsse >= 6)].copy()
log(f"queries {len(q):,}")
dom = pd.read_csv(OUT / "pairs/dom_table.tsv", sep="\t", dtype={"sf": str, "acc": str})
ds = pd.read_csv(OUT / "pairs/dom_sites.tsv", sep="\t")
act = ds[ds.kind == "ACT_SITE"].groupby("id")["idx"].apply(lambda s: ",".join(map(str, sorted(set(s)))))
nact = ds[ds.kind == "ACT_SITE"].groupby("id")["idx"].nunique()
pool = dom[dom.id.isin(nact[nact >= 2].index)].copy()
pool["act_idx"] = pool.id.map(act)
log(f"pool {len(pool):,} domains in {pool.sf.nunique():,} superfamilies")
EC = re.compile(r"EC=([0-9.\-n]+)")
ec, name, acc = {}, {}, None
with gzip.open(P / "data/external_2026-10/uniprot_sprot.dat.gz", "rt") as fh:
    for line in fh:
        if line.startswith("AC   ") and acc is None:
            acc = line[5:].split(";")[0].strip()
        elif line.startswith("DE   ") and acc:
            if acc not in name and "Full=" in line:
                name[acc] = line.split("Full=")[1].split("{")[0].strip().rstrip(";")
            for e in EC.findall(line):
                ec.setdefault(acc, set()).add(e)
        elif line.startswith("//"):
            acc = None
rows = []
q = q[q.sf_c.isin(set(pool.sf))]
log(f"queries in pool superfamilies {len(q):,}")
for sf, qs in q.groupby("sf_c"):
    ps = pool[pool.sf == sf]
    pe = np.asarray(E[np.sort(ps.row.to_numpy())], dtype=np.float32)
    order = np.argsort(ps.row.to_numpy())
    ps = ps.iloc[order]
    pe /= np.linalg.norm(pe, axis=1, keepdims=True)
    qr = qs.row.to_numpy()
    o = np.argsort(qr)
    qe = np.asarray(E[qr[o]], dtype=np.float32)
    qe /= np.linalg.norm(qe, axis=1, keepdims=True)
    sim = qe @ pe.T
    best = sim.argmax(1)
    for k, i in enumerate(o):
        r = qs.iloc[i]
        p = ps.iloc[best[k]]
        rows.append(dict(ntd_id=r.id, ntd_acc=r.acc, taxid=r.tax, sp=r.sp, sf=sf, d_assign=r.d, plddt=r.plddt, nres=r.nres, ref_id=p.id, ref_acc=p.acc,
                         ref_name=name.get(p.acc, ""), ref_ec=";".join(sorted(ec.get(p.acc, set()))), ref_act_idx=p.act_idx, ref_plddt=p.plddt, d_ref=1 - float(sim[k, best[k]])))
res = pd.DataFrame(rows).sort_values("d_ref")
res.to_csv(sys.argv[1], sep="\t", index=False)
log(f"wrote {len(res):,} candidates")
print(res.head(40).to_string(index=False))
