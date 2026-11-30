#!/usr/bin/env python3
"""Burial (contact number) per residue from TED domain PDBs: number of other residues with a C-alpha within 10 A. Residue index = order of CA records (= domain sequence index).
usage: 19_burial.py PDB_DIR OUT.tsv"""
import sys
from pathlib import Path
import numpy as np

d, out = Path(sys.argv[1]), sys.argv[2]
rows = []
for f in sorted(d.glob("*.pdb")):
    ca = [(float(l[30:38]), float(l[38:46]), float(l[46:54])) for l in open(f) if l.startswith("ATOM") and l[12:16] == " CA "]
    if len(ca) < 10:
        continue
    x = np.array(ca); dm = np.linalg.norm(x[:, None] - x[None], axis=2)
    cn = (dm < 10.0).sum(1) - 1
    rows += [(f.stem, i, int(c)) for i, c in enumerate(cn)]
open(out, "w").write("id\tidx\tcn\n" + "".join(f"{a}\t{b}\t{c}\n" for a, b, c in rows))
print(len(rows), "residues in", len({r[0] for r in rows}), "domains")
