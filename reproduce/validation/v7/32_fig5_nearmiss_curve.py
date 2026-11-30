#!/usr/bin/env python3
"""Fig. 5d: domains a looser ContrasTED cutoff would add, counted on the same partition as Fig. 5a.

Universe: the TED v1.1 domains without a superfamily (domain_bucket != 0). Excluded: domains with a ContrasTED (bucket 1) or Foldseek-only
(bucket 2) superfamily, which already have one. Every other domain counts, whatever its later outcome in Fig. 5a, because a looser cutoff would
reach it. Bins of 0.005 in ContrasTED 1-NN cosine distance from 0.25 to 0.45. The 0.25-0.30 count over domains that are not candidate novel folds
equals the Fig. 5a "Near miss" block (checked).
usage: 32_fig5_nearmiss_curve.py OUTDIR
"""
import sys

import numpy as np

V3 = "/SAN/orengolab/cath_plm/contrasted/ted_v6/unassigned_protocol_v1/natcomms_v3_2026-11-08/"
out = sys.argv[1]
b = np.load(V3 + "partition_v11/domain_bucket.npy")
keep = np.flatnonzero((b != 0) & (b != 1) & (b != 2))
d = np.load(V3 + "arrays/dist_contrasted.npy", mmap_mode="r")[keep].astype(np.float32)
nov = b[keep] == 27
edges = np.round(np.arange(0.25, 0.4501, 0.005), 3)
h_all, _ = np.histogram(d, edges)
h_nov, _ = np.histogram(d[nov], edges)
with open(out + "/nearmiss_curve.tsv", "w") as f:
    f.write("d_lo\td_hi\tdomains\tnovel_fold\n")
    for row in zip(edges[:-1], edges[1:], h_all, h_nov):
        f.write(f"{row[0]:.3f}\t{row[1]:.3f}\t{row[2]}\t{row[3]}\n")
near = int(((d >= 0.25) & (d < 0.30) & ~nov).sum())
print("pool", len(keep), "below 0.25", int((d < 0.25).sum()), "near miss (0.25-0.30, not novel)", near,
      "0.30-0.35", int(((d >= 0.30) & (d < 0.35)).sum()))
