#!/usr/bin/env python3
"""E3 (v15, post hoc): human reviewed proteins that gain their first superfamily from ContrasTED and carry a
humsavar LP/P missense variant inside the gained domain at a position that is a functional site in relatives.

Pool: E6 first-SF human reviewed proteins (no TED v1.1 superfamily on any domain, >= 1 ContrasTED gain); their
gained domains (bucket 1) with >= 1 LP/P position. Each domain is aligned (exhaustive Foldseek AA+3Di) to the
site-carrying Swiss-Prot reference pool (pairs/e1b_pool, ACT_SITE/BINDING residues). For each LP/P position: the
number of same-superfamily relative proteins aligned there and how many have an annotated site at the aligned
residue. Selection is post hoc (exemplary cases), so no frozen identity bound; all candidates are written out.
Runs on Robin from the v7 code directory (imports v7lib/pos7).  usage: human_first_sf.py prep | analyse
"""
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from reproduce.validation.functional_evidence.residue_mapping import aligned_pairs, parse_chopping
from reproduce.validation.functional_evidence.domain_data import FS, OUT, log

E = OUT.parent / "natcomms_v15_2026-11-25" / "e3"
E.mkdir(parents=True, exist_ok=True)
D = OUT / "pairs"
dom = pd.read_csv(D / "dom_table.tsv", sep="\t", dtype={"acc": str, "sf": str}, keep_default_na=False)
sp = pd.read_csv(OUT / "sp_frame.tsv", sep="\t", usecols=["id", "sf_c", "d"], dtype={"sf_c": str}, keep_default_na=False)
dom = dom.merge(sp[["id", "sf_c"]].drop_duplicates("id"), on="id", how="left")
prot = pd.read_csv(OUT / "e6/protein_table.tsv", sep="\t", dtype={"acc": str})
first = set(prot[(prot["group"] == "human_reviewed") & prot["first_sf"].astype(bool)]["acc"])
ann = pd.read_csv(OUT / "e6/domain_annot.tsv", sep="\t", dtype={"id": str}).drop_duplicates("id")
dv = pd.read_csv(D / "dom_vars.tsv", sep="\t")
lpp = dv[dv["cat"] == "LP/P"].groupby("id")["idx"].apply(set).to_dict()
sites = pd.read_csv(D / "dom_sites.tsv", sep="\t")
site_kind = {(r.id, r.idx): r.kind for r in sites.itertuples()}
sites = sites.groupby("id")["idx"].apply(set).to_dict()

c = dom[(dom["bucket"] == 1) & dom["acc"].isin(first)].merge(ann[["id", "cov", "annotated"]], on="id", how="left")
c["n_lpp"] = c["id"].map(lambda i: len(lpp.get(i, ())))
log(f"first-SF human proteins {len(first):,}; their gained domains in dom_table {len(c):,}; with LP/P {int((c.n_lpp > 0).sum()):,}")
cand = c[c["n_lpp"] > 0]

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
    tmp = E / "tmp"
    subprocess.run(["rm", "-rf", str(tmp)])
    subprocess.run([str(FS), "search", str(E / "cand"), str(D / "e1b_pool"), str(E / "aln"), str(tmp), "--exhaustive-search", "1", "-e", "10",
                    "--max-seqs", "100000", "-a", "--threads", "64"], check=True)
    subprocess.run([str(FS), "convertalis", str(E / "cand"), str(D / "e1b_pool"), str(E / "aln"), str(E / "hits.m8"), "--format-output",
                    "query,target,fident,alnlen,evalue,bits,qstart,qend,tstart,tend,qaln,taln", "--threads", "32"], check=True)
    subprocess.run(["rm", "-rf", str(tmp)])
    cand.to_csv(E / "candidates.tsv", sep="\t", index=False)
    log(f"{len(cand):,} candidates searched")
    sys.exit()

# humsavar details: acc, protein position -> (change, disease, gene)
VAR = re.compile(r"^(\S+)\s+(\S+)\s+(VAR_\d+)\s+p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})\s+(LP/P|LB/B|US)\s+(\S+)\s*(.*)$")
hv = {}
for line in open(OUT / "code/humsavar.txt"):
    m = VAR.match(line.rstrip())
    if m and m.group(7) == "LP/P":
        hv.setdefault((m.group(2), int(m.group(5))), []).append((m.group(1), f"{m.group(4)}{m.group(5)}{m.group(6)}", m.group(9).strip()))
ent = pd.read_csv(OUT / "sprot/entries.tsv", sep="\t", dtype=str, keep_default_na=False).drop_duplicates("acc").set_index("acc")

h = pd.read_csv(E / "hits.m8", sep="\t", header=None, dtype={0: str, 1: str},
                names="query target fident alnlen evalue bits qstart qend tstart tend qaln taln".split())
dm = dom.drop_duplicates("id").set_index("id")
h["t_sf"], h["t_acc"] = h["target"].map(dm["sf"]), h["target"].map(dm["acc"])
cm = cand.set_index("id")
h["q_sf"], h["q_acc"] = h["query"].map(cm["sf_c"]), h["query"].map(cm["acc"])
h = h[(h["t_sf"] == h["q_sf"]) & (h["t_acc"] != h["q_acc"]) & (h["evalue"] <= 1e-3)]
dmap = sp.drop_duplicates("id").set_index("id")["d"]
rows = []
for q, g in h.groupby("query"):
    segs = parse_chopping(cm.at[q, "chopping"])
    aligned, at_site, kinds, rel_res, q_res = {}, {}, {}, {}, {}
    for r in g.sort_values("bits", ascending=False).drop_duplicates("t_acc").itertuples():
        ts = sites.get(r.target, set())
        qi, ti = r.qstart - 1, r.tstart - 1
        for qc, tc in zip(r.qaln, r.taln, strict=True):
            if qc != "-" and tc != "-" and qi in lpp.get(q, set()):
                aligned.setdefault(qi, set()).add(r.t_acc)
                q_res[qi] = qc
                if ti in ts:
                    at_site.setdefault(qi, set()).add(r.t_acc)
                    kinds.setdefault(qi, set()).add(site_kind.get((r.target, ti), ""))
                    rel_res.setdefault(qi, []).append(tc)
            qi += qc != "-"
            ti += tc != "-"
    best = g.sort_values("bits", ascending=False).iloc[0]
    for pos in sorted(lpp.get(q, ())):
        # domain index (0-based) -> protein residue (1-based)
        flat = [p for a, b in segs for p in range(a, b + 1)]
        pres = flat[pos] if pos < len(flat) else -1
        v = hv.get((cm.at[q, "acc"], pres), [])
        n_al, n_site = len(aligned.get(pos, ())), len(at_site.get(pos, ()))
        rr = rel_res.get(pos, [])
        top = pd.Series(rr).value_counts().index[0] if rr else ""
        rows.append({"id": q, "acc": cm.at[q, "acc"], "gene": v[0][0] if v else "", "name": ent["name"].get(cm.at[q, "acc"], "") if "name" in ent.columns else "",
                     "sf": cm.at[q, "sf_c"], "d": float(dmap.get(q, np.nan)), "nres": int(cm.at[q, "nres"]), "plddt": cm.at[q, "plddt"],
                     "interpro_cov": cm.at[q, "cov"], "n_relatives": g["t_acc"].nunique(), "best_fident": best["fident"], "best_rel": best["t_acc"],
                     "dom_pos": pos, "prot_pos": pres, "query_res": q_res.get(pos, ""), "change": ";".join(x[1] for x in v), "disease": " | ".join(sorted({x[2] for x in v})),
                     "n_aligned": n_al, "n_site": n_site, "site_frac": n_site / n_al if n_al else np.nan, "site_kinds": ",".join(sorted(kinds.get(pos, ()))),
                     "rel_site_res": top, "rel_site_res_frac": (rr.count(top) / len(rr)) if rr else np.nan})
r = pd.DataFrame(rows)
r.to_csv(E / "e3_positions.tsv", sep="\t", index=False)
log(f"scored {r['id'].nunique():,} domains, {len(r):,} LP/P positions; with >= 1 relative at a site: {int((r.n_site > 0).sum()):,}")
top = r[(r["n_site"] >= 3)].sort_values(["site_frac", "n_site"], ascending=False)
print(top.head(40).to_string(index=False))
