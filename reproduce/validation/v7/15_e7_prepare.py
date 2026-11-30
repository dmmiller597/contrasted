#!/usr/bin/env python3
"""E7 inputs: AA and 3Di FASTA of the 942,145 NTD domains and the 38,540 reviewed human domains."""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from v7lib import OUT, log

E = OUT / "e7"; E.mkdir(exist_ok=True)
nd = pd.read_csv(OUT / "ntd_domains.tsv", sep="\t", usecols=["id"], dtype=str)
sp = pd.read_csv(OUT / "sp_frame.tsv", sep="\t", usecols=["id", "tax"], dtype={"id": str})
hum = sp.loc[sp["tax"] == 9606, "id"]
want = {"ntd_q": set(nd["id"]), "human_ref": set(hum)}
files = {m: OUT / f"seqs/all_{m}.fasta" for m in ("aa", "3di")}
outs = {k: {m: open(E / f"{k}_{m}.fasta", "w") for m in files} for k in want}
for m, path in files.items():
    cur = None
    with open(path) as fh:
        for line in fh:
            if line[0] == ">":
                cur = line[1:].strip()
                targets = [k for k, s in want.items() if cur in s]
                hdr = line
            else:
                for k in targets:
                    outs[k][m].write(hdr + line)
for k in outs:
    for f in outs[k].values():
        f.close()
log("done: " + ", ".join(f"{k} {len(v):,}" for k, v in want.items()))
