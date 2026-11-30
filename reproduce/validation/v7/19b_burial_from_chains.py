#!/usr/bin/env python3
"""Burial (contact number) per domain residue from full-chain AlphaFold models, cropped to TED domain boundaries.

Same definition as 19_burial.py: number of other domain residues with a C-alpha within 10 A, residue index = position in the domain's CA order
(residues of the chopping segments in residue-number order). Full chains are AFDB v6 models (UP000005640_9606_HUMAN_v6.tar), because v4 files are no
longer served; residue numbering follows the UniProt sequence, as TED's chopping does.

usage: 19b_burial_from_chains.py DOM_CHOP.tsv(id, acc, chopping) PDB_GZ_DIR OUT.tsv
"""
import gzip
import sys
from pathlib import Path

import numpy as np

chop_path, pdb_dir, out = sys.argv[1], Path(sys.argv[2]), sys.argv[3]


def ca_coords(acc: str) -> dict[int, tuple[float, float, float]]:
    f = pdb_dir / f"AF-{acc}-F1-model_v6.pdb.gz"
    if not f.exists():
        return {}
    ca = {}
    with gzip.open(f, "rt") as fh:
        for line in fh:
            if line.startswith("ATOM") and line[12:16] == " CA ":
                ca[int(line[22:26])] = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
    return ca


rows, missing, done = [], 0, 0
cache_acc, cache = None, {}
for line in sorted(open(chop_path), key=lambda s: s.split("\t")[1]):
    dom_id, acc, chopping = line.rstrip("\n").split("\t")
    if acc != cache_acc:
        cache_acc, cache = acc, ca_coords(acc)
    resn = sorted({r for seg in chopping.split("_") for r in range(int(seg.split("-")[0]), int(seg.split("-")[1]) + 1)})
    pts = [cache[r] for r in resn if r in cache]
    if not cache or len(pts) != len(resn) or len(pts) < 10:
        missing += 1
        continue
    x = np.array(pts)
    cn = (np.linalg.norm(x[:, None] - x[None], axis=2) < 10.0).sum(1) - 1
    rows += [f"{dom_id}\t{i}\t{int(c)}\n" for i, c in enumerate(cn)]
    done += 1
open(out, "w").write("id\tidx\tcn\n" + "".join(rows))
print(f"{done} domains, {len(rows)} residues; {missing} domains skipped (no model or residue mismatch)")
