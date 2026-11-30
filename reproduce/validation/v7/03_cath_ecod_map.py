#!/usr/bin/env python3
"""E1a map M: CATH v4.4 S100 domains (class 1-3) against PDB-derived ECOD v295.2 domains by residue overlap.

An ECOD domain overlaps a CATH domain if it covers >= 50% of the CATH domain's C-alpha residues (chain + integer residue number; insertion codes ignored).
Outputs (OUT/ecod/): cath_ecod_overlap.tsv (cath_domain, sf, ecod_uid, ecod_h, cover), cath_ecod_map.tsv (sf, h, n_overlap, n_sf_domains, share, mappable),
ecod_uid_h.tsv (uid, h_id, h_name, t_name, is_pdb), summary.txt.
"""
import re
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from v7lib import OUT, P, log

D = OUT / "ecod"
D.mkdir(exist_ok=True)
ECOD = P / "data/external_2026-10/ecod.latest.domains.txt"
CATH = Path("/SAN/orengolab/functional-families/cath_v4_4_0.dompdb_s100/pdb")
SFL = Path("/SAN/orengolab/cath_plm/contrasted/ted_v6/unassigned_protocol_v1/ted_label_audit_2026-10-27/cath-domain-sf-list-c123-v4_4.txt")
SEG = re.compile(r"^([^:]+):(-?\d+)[A-Za-z]?(?:-(-?\d+)[A-Za-z]?)?$")

ec = pd.read_csv(ECOD, sep="\t", comment="#", header=0, dtype=str, keep_default_na=False)
ec["h_id"] = ec["f_id"].str.split(".").str[:2].str.join(".")
ec["is_pdb"] = ec["pdb"].str.len() == 4
ec[["uid", "ecod_domain_id", "h_id", "h_name", "t_name", "x_name", "is_pdb"]].to_csv(D / "ecod_uid_h.tsv", sep="\t", index=False)
log(f"ECOD: {len(ec):,} domains, {ec.is_pdb.sum():,} PDB-derived, {ec.h_id.nunique():,} H-groups")

by_pdb = defaultdict(list)
for r in ec[ec.is_pdb].itertuples():
    segs = []
    for s in r.pdb_range.split(","):
        m = SEG.match(s.strip())
        if m:
            lo = int(m.group(2))
            segs.append((m.group(1), lo, int(m.group(3)) if m.group(3) else lo))
    if segs:
        by_pdb[r.pdb.lower()].append((r.uid, r.h_id, segs))

sf_of = {}
for line in open(SFL):
    a = line.split()
    if len(a) >= 2:
        sf_of[a[0]] = a[1]


def one(dom):
    pdb = dom[:4].lower()
    cand = by_pdb.get(pdb)
    if not cand:
        return []
    res = set()
    with open(CATH / f"{dom}.pdb") as fh:
        for line in fh:
            if line.startswith("ATOM") and line[12:16] == " CA ":
                try:
                    res.add((line[21].strip(), int(line[22:26])))
                except ValueError:
                    pass
    if not res:
        return []
    out = []
    for uid, h, segs in cand:
        n = sum(1 for (c, i) in res if any(c == sc and lo <= i <= hi for sc, lo, hi in segs))
        if n / len(res) >= 0.5:
            out.append((dom, sf_of[dom], uid, h, round(n / len(res), 3)))
    return out


doms = sorted(sf_of)
log(f"{len(doms):,} CATH domains")
with Pool(48) as pool:
    rows = [r for chunk in pool.imap(one, doms, chunksize=200) for r in chunk]
ov = pd.DataFrame(rows, columns=["cath_domain", "sf", "ecod_uid", "ecod_h", "cover"])
ov.to_csv(D / "cath_ecod_overlap.tsv", sep="\t", index=False)
# one ECOD H per CATH domain: take every distinct H that overlaps (a domain can span two H-groups)
dh = ov.drop_duplicates(["cath_domain", "ecod_h"])
nsf = dh.groupby("sf")["cath_domain"].nunique().rename("n_overlap_domains")
pairs = dh.groupby(["sf", "ecod_h"])["cath_domain"].nunique().rename("n_overlap").reset_index().join(nsf, on="sf")
pairs["share"] = pairs["n_overlap"] / pairs["n_overlap_domains"]
pairs["mappable"] = pairs["n_overlap_domains"] >= 5
pairs.to_csv(D / "cath_ecod_map.tsv", sep="\t", index=False)
nsf_all = len(set(sf_of.values()))
msg = (f"CATH domains with an overlapping ECOD domain: {dh.cath_domain.nunique():,} of {len(doms):,}; "
       f"SFs with >=1: {dh.sf.nunique():,} of {nsf_all:,}; mappable (>=5 domains): {int((nsf >= 5).sum()):,}")
(D / "summary.txt").write_text(msg + "\n")
log(msg)
