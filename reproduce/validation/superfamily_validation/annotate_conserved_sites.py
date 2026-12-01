#!/usr/bin/env python3
"""E1 (v15, post hoc case studies): annotate the 384 Pfam-dark or sparse candidate groups that have a candidate
conserved site, so that exemplary cases can be chosen.

Per group (anchor = representative of the largest cluster, the structure the conservation was mapped onto):
  - patch composition (largest conserved 3D patch from the v11 conservation run; 0-based anchor indices);
  - polar/charged patch residues that could act in catalysis or binding (D E H K R C Y S T N Q W);
  - candidate metal site: >= 3 patch residues from H/C/D/E whose ligand atoms are mutually within 7 A
    (one atom per residue; cysteine pairs closer than 2.5 A, i.e. disulfides, excluded);
  - disulfides among patch cysteines;
  - pockets (pocketeer, defaults): best overlap of a pocket with the patch, its volume and score;
  - SSE count is not recomputed here (taken from the group table where available).
Inputs: outputs/analysis/superfamily_validation/conserved_sites/e1_384.tsv, patches.json ({task: [indices]}), pdb/<anchor>.pdb (TED API).
Output: outputs/analysis/superfamily_validation/conserved_sites/e1_annotated.tsv.  Run with a Python that has pocketeer, biotite, pandas.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pocketeer

E = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs/analysis/superfamily_validation/conserved_sites")
tab = pd.read_csv(E / "e1_384.tsv", sep="\t")
patches = json.load(open(E / "patches.json"))
POLAR = set("DEHKRCYSTNQW")
THREE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L",
         "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}
LIG = {"HIS": ("ND1", "NE2"), "CYS": ("SG",), "ASP": ("OD1", "OD2"), "GLU": ("OE1", "OE2")}


def residues(arr):
    """Ordered residues of the domain file: list of (chain, resid, resname, {atom: coord})."""
    out, key = [], None
    for a in arr:
        k = (a.chain_id, int(a.res_id), a.ins_code)
        if k != key:
            out.append((a.chain_id, int(a.res_id), a.res_name, {}))
            key = k
        out[-1][3][a.atom_name] = a.coord
    return out


rows = []
for r in tab.itertuples():
    f = E / "pdb" / f"{r.anchor}.pdb"
    rec = {"task": r.task, "group": r.group}
    if not f.exists() or r.task not in patches:
        rec["e1_status"] = "missing"
        rows.append(rec)
        continue
    arr = pocketeer.load_structure(str(f))
    res = residues(arr)
    idx = [i for i in patches[r.task] if i < len(res)]
    pres = [res[i] for i in idx]
    seq = "".join(THREE.get(x[2], "X") for x in pres)
    rec.update(e1_status="ok", n_res=len(res), patch_n=len(idx), patch_seq=seq, patch_resids=",".join(f"{x[2]}{x[1]}" for x in pres),
               patch_polar=sum(c in POLAR for c in seq), patch_DEH=sum(c in "DEH" for c in seq), patch_C=seq.count("C"),
               patch_aromatic=sum(c in "FWY" for c in seq), patch_G=seq.count("G"))
    # disulfides among patch cysteines
    cys = [x for x in pres if x[2] == "CYS" and "SG" in x[3]]
    ss = [(a, b) for a, b in itertools.combinations(cys, 2) if np.linalg.norm(a[3]["SG"] - b[3]["SG"]) < 2.5]
    rec["patch_disulfides"] = len(ss)
    ss_res = {x[1] for p in ss for x in p}
    # candidate metal site
    lig = [(x[1], x[2], [x[3][n] for n in LIG[x[2]] if n in x[3]]) for x in pres if x[2] in LIG and x[1] not in ss_res]
    best = []
    for k in (4, 3):
        for comb in itertools.combinations(lig, k):
            ok = all(min(np.linalg.norm(p - q) for p in a[2] for q in b[2]) <= 7.0 for a, b in itertools.combinations(comb, 2))
            if ok:
                best = comb
                break
        if best:
            break
    rec["metal_like"] = "".join(THREE[x[1]] for x in best)
    rec["metal_resids"] = ",".join(f"{x[1]}{x[0]}" for x in best)
    # pockets
    try:
        pk = pocketeer.find_pockets(arr)
    except Exception:
        pk = []
    pset = {(x[0], x[1]) for x in pres}
    bo, bv, bs, bn = 0, np.nan, np.nan, 0
    for p in pk:
        rs = {(c, int(i)) for c, i, _ in p.residues}
        ov = len(rs & pset)
        if ov > bo:
            bo, bv, bs, bn = ov, p.volume, p.score, len(rs)
    rec.update(pocket_overlap=bo, pocket_volume=bv, pocket_score=bs, pocket_nres=bn, n_pockets=len(pk))
    # mean pLDDT (B-factor column) of the anchor
    ca_b = [float(line[60:66]) for line in open(f) if line.startswith("ATOM") and line[12:16].strip() == "CA"]
    rec["anchor_plddt"] = float(np.mean(ca_b)) if ca_b else np.nan
    rows.append(rec)

a = pd.DataFrame(rows)
out = tab.merge(a, on=["task", "group"], how="left")
out.to_csv(E / "e1_annotated.tsv", sep="\t", index=False)
print(out.e1_status.value_counts().to_dict())
