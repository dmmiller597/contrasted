#!/usr/bin/env python3
"""E9: rule-selected hero case (PRESPEC E9).

Pool: ContrasTED gains (bucket 1) of the 5,599 Open Targets tier-1 proteins with mean pLDDT >= 85, >= 80 residues, no Pfam / CATH-Gene3D / SMART / PROSITE-profile signature covering >= 50% of the domain,
and >= 1 humsavar LP/P missense inside the domain. Each candidate is aligned (exhaustive Foldseek AA+3Di) to the site-carrying reference pool (pairs/e1b_pool, SF-labelled, Swiss-Prot ACT_SITE/BINDING residues).
Criteria: best same-SF relative (by bits) has identity < 15% over >= 60% of the domain; >= 1 LP/P position aligned to a site residue in >= 2 same-SF relatives from different proteins.
Choice: most such variant positions; ties lowest ContrasTED d. If the pool is empty, relax identity to < 20% (recorded); if still empty report the nearest candidate and the failed criterion.
usage: 26_e9_hero.py prep | analyse
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from pos7 import aligned_pairs
from v7lib import FS, OUT, log

E = OUT / "e9"; E.mkdir(exist_ok=True)
D = OUT / "pairs"
dom = pd.read_csv(D / "dom_table.tsv", sep="\t", dtype={"acc": str, "sf": str}, keep_default_na=False)
sp = pd.read_csv(OUT / "sp_frame.tsv", sep="\t", usecols=["id", "sf_c", "d"], dtype={"sf_c": str}, keep_default_na=False)
dom = dom.merge(sp[["id", "sf_c"]], on="id", how="left")
otp = {l.strip() for l in open(Path(__file__).parent / "OTPs_T1_JSU.txt") if l.strip()}
ann = pd.read_csv(OUT / "e6/domain_annot.tsv", sep="\t", dtype={"id": str}).drop_duplicates("id")
dv = pd.read_csv(D / "dom_vars.tsv", sep="\t")
lpp = dv[dv["cat"] == "LP/P"].groupby("id")["idx"].apply(set).to_dict()
sites = pd.read_csv(D / "dom_sites.tsv", sep="\t").groupby("id")["idx"].apply(set).to_dict()
c = dom[(dom["bucket"] == 1) & dom["acc"].isin(otp) & (dom["plddt"] >= 85) & (dom["nres"] >= 80)].merge(ann[["id", "annotated", "cov"]], on="id", how="left")
c["no_interpro"] = ~c["annotated"].fillna(False).astype(bool)
c["n_lpp"] = c["id"].map(lambda i: len(lpp.get(i, ())))
log(f"gains in OTP proteins: {len(dom[(dom.bucket == 1) & dom.acc.isin(otp)]):,}; pLDDT>=85 & >=80 res: {len(c):,}; no InterPro domain coverage: {int(c.no_interpro.sum()):,}; with LP/P: {int((c.no_interpro & (c.n_lpp > 0)).sum()):,}")
cand = c[c["no_interpro"] & (c["n_lpp"] > 0)]
if sys.argv[1] == "prep":
    ids = set(cand["id"])
    for m in ("aa", "3di"):
        with open(OUT / f"seqs/all_{m}.fasta") as fh, open(E / f"cand_{m}.fasta", "w") as out:
            keep = False
            for line in fh:
                if line[0] == ">":
                    keep = line[1:].strip() in ids
                if keep:
                    out.write(line)
    subprocess.run(["bash", str(OUT / "code/mkdb.sh"), str(E / "cand_aa.fasta"), str(E / "cand_3di.fasta"), str(E / "cand")], check=True)
    tmp = E / "tmp"; subprocess.run(["rm", "-rf", str(tmp)])
    subprocess.run([str(FS), "search", str(E / "cand"), str(D / "e1b_pool"), str(E / "aln"), str(tmp), "--exhaustive-search", "1", "-e", "10", "--max-seqs", "100000", "-a", "--threads", "128"], check=True)
    subprocess.run([str(FS), "convertalis", str(E / "cand"), str(D / "e1b_pool"), str(E / "aln"), str(E / "hits.m8"), "--format-output", "query,target,fident,alnlen,evalue,bits,qstart,qend,tstart,tend,qaln,taln", "--threads", "32"], check=True)
    subprocess.run(["rm", "-rf", str(tmp)])
    cand.to_csv(E / "candidates.tsv", sep="\t", index=False)
    log(f"{len(cand):,} candidates searched")
    sys.exit()

h = pd.read_csv(E / "hits.m8", sep="\t", header=None, dtype={0: str, 1: str}, names="query target fident alnlen evalue bits qstart qend tstart tend qaln taln".split())
dm = dom.set_index("id")
h["t_sf"], h["t_acc"] = h["target"].map(dm["sf"]), h["target"].map(dm["acc"])
cm = cand.set_index("id")
h["q_sf"], h["q_acc"], h["nres"] = h["query"].map(cm["sf_c"]), h["query"].map(cm["acc"]), h["query"].map(cm["nres"])
h = h[(h["t_sf"] == h["q_sf"]) & (h["t_acc"] != h["q_acc"])]
rows = []
for q, g in h.groupby("query"):
    best = g.sort_values("bits", ascending=False).iloc[0]
    cov_best = best["alnlen"] / best["nres"]
    hits_at_site, rel_accs = {}, {}
    for r in g.itertuples():
        ts = sites.get(r.target, set())
        for a, b in aligned_pairs(r.qstart, r.qaln, r.tstart, r.taln):
            if a in lpp.get(q, set()) and b in ts:
                hits_at_site.setdefault(a, set()).add(r.t_acc)
    good = {a: s for a, s in hits_at_site.items() if len(s) >= 2}
    rows.append({"id": q, "acc": cm.at[q, "acc"], "sf": cm.at[q, "sf_c"], "d": float(sp.set_index("id").at[q, "d"]) if q in set(sp.id) else np.nan, "nres": int(cm.at[q, "nres"]), "plddt": cm.at[q, "plddt"],
                 "n_relatives": g["target"].nunique(), "best_fident": best["fident"], "best_cov": cov_best, "n_lpp": len(lpp.get(q, ())), "n_lpp_at_site_ge1": len(hits_at_site), "n_lpp_at_site_ge2": len(good),
                 "positions_ge2": ",".join(map(str, sorted(good)))})
r = pd.DataFrame(rows)
r.to_csv(E / "e9_candidates_scored.tsv", sep="\t", index=False)
for ident in (0.15, 0.20):
    ok = r[(r["best_fident"] < ident) & (r["best_cov"] >= 0.6) & (r["n_lpp_at_site_ge2"] >= 1)].sort_values(["n_lpp_at_site_ge2", "d"], ascending=[False, True])
    log(f"identity < {ident:.2f}: {len(ok)} candidates meet all criteria")
    if len(ok):
        ok.to_csv(E / f"e9_hero_identity_lt_{int(ident * 100)}.tsv", sep="\t", index=False)
        print(ok.head(8).to_string(index=False))
        break
else:
    print(r.sort_values(["n_lpp_at_site_ge2", "n_lpp_at_site_ge1"], ascending=False).head(8).to_string(index=False))
