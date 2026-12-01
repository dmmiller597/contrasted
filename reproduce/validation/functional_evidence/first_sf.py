#!/usr/bin/env python3
"""E6: proteins that receive a first superfamily (reviewed human, and the 42 NTD species), with uncharacterised / unannotated breakdowns (PRESPEC E6).

first_sf = >= 1 TED domain, none with a TED v1.1 superfamily (bucket 0), >= 1 ContrasTED gain (bucket 1).
annotated domain = a Pfam (PF), CATH-Gene3D (G3DSA), SMART (SM) or PROSITE-profile (PS5) signature covers >= 50% of the domain's residues (InterPro 110.0 protein2ipr).
uncharacterised = name matches Uncharacterized|Putative uncharacterized|hypothetical|UPF\\d|DUF\\d, or (TrEMBL only) annotation score <= 2.
Outputs (OUT/e6/): protein_table.tsv, domain_annot.tsv, summary.tsv.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from residue_mapping import parse_chopping
from domain_data import OUT, log

E = OUT / "e6"
E.mkdir(exist_ok=True)
sp = pd.read_csv(OUT / "sp_frame.tsv", sep="\t", dtype={"acc": str})
ntd = pd.read_csv(OUT / "ntd_domains.tsv", sep="\t", dtype={"acc": str})
ch = pd.read_csv(OUT / "chopping.tsv", sep="\t", dtype={"id": str}).drop_duplicates("id").set_index("id")["chopping"].to_dict()
hum = sp[sp["tax"] == 9606][["id", "acc", "bucket", "nres"]].assign(group="human_reviewed", species="Homo sapiens")
nt = ntd[["id", "acc", "bucket", "nres", "sp"]].rename(columns={"sp": "species"}).assign(group="ntd")
nt["species"] = nt["species"].astype(str)
dom = pd.concat([hum, nt], ignore_index=True)
dom["segs"] = dom["id"].map(lambda i: parse_chopping(ch.get(i, "")))
log(f"domains: human {len(hum):,}, NTD {len(nt):,}")

# InterPro signature coverage per domain
sig = pd.read_csv(OUT / "interpro_sigs.tsv", sep="\t", header=None, names=["acc", "sig", "start", "end"], dtype={"acc": str})
byacc = {a: list(zip(g["start"], g["end"], strict=True)) for a, g in sig.groupby("acc")}
log(f"signatures: {len(sig):,} for {len(byacc):,} proteins")
cov = []
for r in dom.itertuples():
    iv = byacc.get(r.acc)
    if not iv or not r.segs:
        cov.append(0.0)
        continue
    n = sum(b - a + 1 for a, b in r.segs)
    covered = 0
    for a, b in r.segs:
        arr = np.zeros(b - a + 1, bool)
        for s, e in iv:
            lo, hi = max(a, s), min(b, e)
            if lo <= hi:
                arr[lo - a : hi - a + 1] = True
        covered += int(arr.sum())
    cov.append(covered / n)
dom["cov"] = cov
dom["annotated"] = dom["cov"] >= 0.5
dom[["id", "acc", "group", "species", "bucket", "nres", "cov", "annotated"]].to_csv(E / "domain_annot.tsv", sep="\t", index=False)

# names
UNC = re.compile(r"Uncharacterized|Putative uncharacterized|hypothetical|UPF\d|DUF\d", re.I)
ent = pd.read_csv(OUT / "sprot/entries.tsv", sep="\t", dtype=str, keep_default_na=False).set_index("acc")
names = {}
for f in sorted((Path(__file__).parent / "uniprot_ntd").glob("*.tsv")) if (Path(__file__).parent / "uniprot_ntd").exists() else []:
    t = pd.read_csv(f, sep="\t", dtype=str, keep_default_na=False)
    t.columns = ["acc", "reviewed", "name", "score", "pe"]
    for r in t.itertuples():
        names[r.acc] = (r.name, r.score, r.pe)


def unchar(acc):
    if acc in ent.index:
        n = ent.at[acc, "name"]
        return bool(UNC.search(n)), (ent.at[acc, "pe"] if "pe" in ent.columns else "")
    n, score, pe = names.get(acc, ("", "", ""))
    return bool(UNC.search(n)) or (score.isdigit() and int(score) <= 2), pe


g = dom.groupby(["group", "species", "acc"]).agg(n_dom=("id", "size"), n_h=("bucket", lambda b: int((b == 0).sum())), n_gain=("bucket", lambda b: int((b == 1).sum())),
                                                  n_ann=("annotated", "sum")).reset_index()
g["first_sf"] = (g["n_h"] == 0) & (g["n_gain"] >= 1)
g["no_annotation"] = g["n_ann"] == 0
uc = [unchar(a) for a in g["acc"]]
g["uncharacterised"] = [u[0] for u in uc]
g["pe"] = [u[1] for u in uc]
g["name_known"] = [a in ent.index or a in names for a in g["acc"]]
g.to_csv(E / "protein_table.tsv", sep="\t", index=False)
rows = []
for (grp, sp_), s in g.groupby(["group", "species"]):
    rows.append({"group": grp, "species": sp_, "proteins": len(s), "first_sf": int(s.first_sf.sum()), "first_sf_uncharacterised": int((s.first_sf & s.uncharacterised).sum()),
                 "first_sf_no_annotation": int((s.first_sf & s.no_annotation).sum()), "no_annotation": int(s.no_annotation.sum()),
                 "uncharacterised": int(s.uncharacterised.sum()), "no_hit_proteins": int((s.n_h == 0).sum()), "names_found": int(s.name_known.sum())})
pd.DataFrame(rows).to_csv(E / "summary.tsv", sep="\t", index=False)
tot = pd.DataFrame(rows).groupby("group").sum(numeric_only=True)
log("\n" + tot.to_string())
