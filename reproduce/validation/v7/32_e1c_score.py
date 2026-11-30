#!/usr/bin/env python3
"""E1c scoring (run when curators return packet/curator_sheet.tsv with verdicts in {same_SF, same_fold_only, different_fold, cannot_tell}).
Acceptance = verdict == same_SF. Reports acceptance by stratum for gains and controls, and the decoy acceptance rate (false-accept), with Wilson intervals; curators stay blind to kind."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[2] / "outputs/natcomms_v7/e1c"
sheet = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else R / "packet/curator_sheet.tsv", sep="\t", dtype=str, keep_default_na=False)
key = pd.read_csv(R / "key.tsv", sep="\t", dtype=str, keep_default_na=False)[["item", "kind", "stratum"]]
d = sheet.merge(key, on="item"); d = d[d["verdict"].isin(["same_SF", "same_fold_only", "different_fold", "cannot_tell"])]
d["accept"] = d["verdict"].eq("same_SF"); d["decidable"] = d["verdict"].ne("cannot_tell")
def wilson(k, n, z=1.96):
    if n == 0: return np.nan, np.nan, np.nan
    p = k / n; c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n); return p, c - h, c + h
rows = []
for (kind, st), g in d.groupby(["kind", "stratum"]):
    g2 = g[g.decidable]; p, lo, hi = wilson(int(g2.accept.sum()), len(g2)); rows.append({"kind": kind, "stratum": st, "n": len(g), "decidable": len(g2), "accept": p, "lo": lo, "hi": hi})
print(pd.DataFrame(rows).round(3).to_string(index=False))
