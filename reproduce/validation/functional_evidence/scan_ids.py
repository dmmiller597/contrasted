#!/usr/bin/env python3
"""One pass over the store id list: training-set rows and every row of a reviewed (Swiss-Prot) protein.

Outputs (OUT/): train_rows.npy; sp_rows.npy (store rows of Swiss-Prot proteins); sp_ids.txt.gz-free TSV sp_domains.tsv (row, id, acc).
Requires parse_sprot.py first.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from domain_data import IDS, OUT, P, log

train = {l.strip().encode() for l in open(P / "data/ted_s40_reps_ids.txt")}
sp = {l.split("\t", 1)[0].encode() for l in open(OUT / "sprot/entries.tsv")}
sp.discard(b"acc")
log(f"{len(train):,} training ids, {len(sp):,} reviewed accessions")
tr, rows_sp = [], []
with open(IDS, "rb") as fh, open(OUT / "sp_domains.tsv", "w") as out:
    out.write("row\tid\tacc\n")
    for i, line in enumerate(fh):
        line = line.rstrip()
        if line in train:
            tr.append(i)
        acc = line[3 : line.index(b"-F1")]
        if acc in sp:
            rows_sp.append(i)
            out.write(f"{i}\t{line.decode()}\t{acc.decode()}\n")
        if i % 20_000_000 == 0:
            log(f"{i:,} rows; train {len(tr):,}; sp {len(rows_sp):,}")
np.save(OUT / "train_rows.npy", np.asarray(tr, np.int64))
np.save(OUT / "sp_rows.npy", np.asarray(rows_sp, np.int64))
log(f"done: {i + 1:,} rows, train {len(tr):,}, sp {len(rows_sp):,}")
