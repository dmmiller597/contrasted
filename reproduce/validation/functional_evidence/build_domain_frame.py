#!/usr/bin/env python3
"""E0: stratified frame of TED domains (PRESPEC E0) and the Swiss-Prot frame.

Cells = class x distance band x globular-like. Sampling without replacement, numpy default_rng(SEED) per cell (PRESPEC said keyed BLAKE2b bottom-k;
recorded as a deviation: equivalent in distribution, simpler). Weights = cell population / cell sample.
Outputs (OUT/): frame.tsv, frame_cells.tsv, crosstab_bucket_hc.tsv, sp_frame.tsv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from domain_data import IDS, OUT, SEED, band_index, globular, load_arrays, log

g = load_arrays()
bucket, hc = np.asarray(g["bucket"]), np.asarray(g["hc"])
d = np.asarray(g["d"], dtype=np.float32)
glob = globular(g["nsse"], g["nres"], g["plddt"])
band = band_index(d)
train = np.zeros(len(bucket), bool)
train[np.load(OUT / "train_rows.npy")] = True
log(f"arrays loaded: {len(bucket):,} rows, {train.sum():,} training rows")

ct = pd.crosstab(bucket, hc)
ct.to_csv(OUT / "crosstab_bucket_hc.tsv", sep="\t")

cls = np.full(len(bucket), "", dtype="U12")
cls[(bucket == 1) & (hc == 3)] = "gain_co"
cls[(bucket == 1) & (hc == 5)] = "gain_ct"
cls[(bucket == 1) & (hc == 1)] = "gain_ag"
cls[(bucket == 1) & ~np.isin(hc, (1, 3, 5))] = "gain_other"
cls[(bucket == 0) & (hc == 1)] = "ctrl_agreed"
cls[hc == 4] = "fs_only"
K = {  # (globular-like, other) sample size per cell
    "gain_co": (6000, 2000), "gain_ct": (6000, 2000), "gain_ag": (3000, 1000), "gain_other": (1000, 500),
    "ctrl_agreed": (2000, 2000), "fs_only": (2000, 2000),
}
rng = np.random.default_rng(SEED)
parts, cells = [], []
for c, (kg, ko) in K.items():
    for gl in (True, False):
        for b in range(5):
            m = (cls == c) & (glob == gl) & (band == b) & ~train
            pop = int(m.sum())
            if pop == 0:
                continue
            k = min(pop, kg if gl else ko)
            rows = np.sort(rng.choice(np.flatnonzero(m), size=k, replace=False))
            parts.append(pd.DataFrame({"row": rows, "cls": c, "band": b, "glob": gl, "weight": pop / k}))
            cells.append({"cls": c, "band": b, "glob": gl, "population": pop, "sampled": k})
fr = pd.concat(parts, ignore_index=True)
pd.DataFrame(cells).to_csv(OUT / "frame_cells.tsv", sep="\t", index=False)
log(f"frame: {len(fr):,} rows in {len(cells)} cells")

codes = g["codes"]
for k in ("bucket", "hc", "d", "sf_c", "sf_h", "tax", "nsse", "nres", "plddt"):
    fr[k] = np.asarray(g[k])[fr["row"].to_numpy()]
fr["sf_c"] = [codes[v] if v >= 0 else "" for v in fr["sf_c"]]
fr["sf_h"] = [codes[v] if v >= 0 else "" for v in fr["sf_h"]]
fr["d"] = fr["d"].astype(float).round(4)
fr["plddt"] = fr["plddt"].astype(float).round(2)

# ids for frame rows: one pass over the id list
want = set(fr["row"].tolist())
ids = {}
with open(IDS, "rb") as fh:
    for i, line in enumerate(fh):
        if i in want:
            ids[i] = line.rstrip().decode()
        if i % 50_000_000 == 0:
            log(f"scan {i:,}")
fr["id"] = fr["row"].map(ids)
fr["acc"] = fr["id"].str.extract(r"AF-(.+)-F1")[0]
fr.to_csv(OUT / "frame.tsv", sep="\t", index=False)
log(f"frame.tsv written ({fr['id'].isna().sum()} missing ids)")

# Swiss-Prot frame
sp = pd.read_csv(OUT / "sp_domains.tsv", sep="\t")
r = sp["row"].to_numpy()
for k in ("bucket", "hc", "d", "sf_c", "sf_h", "tax", "nsse", "nres", "plddt"):
    sp[k] = np.asarray(g[k])[r]
sp["sf_c"] = [codes[v] if v >= 0 else "" for v in sp["sf_c"]]
sp["sf_h"] = [codes[v] if v >= 0 else "" for v in sp["sf_h"]]
sp["d"] = sp["d"].astype(float).round(4)
sp["plddt"] = sp["plddt"].astype(float).round(2)
sp["train"] = train[r]
sp.to_csv(OUT / "sp_frame.tsv", sep="\t", index=False)
log(f"sp_frame.tsv: {len(sp):,} domains, gains {(sp.bucket == 1).sum():,}")
