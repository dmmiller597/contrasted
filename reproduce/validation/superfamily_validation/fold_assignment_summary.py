#!/usr/bin/env python3
"""E2 (v15), Robin part: Pfam recount at any coverage, and structural simplicity of each unit's representative.

Units: novel groups (G<group>, >= 20 S50) and baseline known clusters (K<cluster>, >= 20 S50) exactly as in v11 pfam_units.
Pfam recount from v11 pfam_domain.tsv (scanned S50 reps; `relation` != "none" means at least one Pfam GA hit on the domain,
whatever its coverage; `families` != "" means a family covers >= 50% of the domain, the published rule):
  dark_strict  no scanned rep covered >= 50% (published "Pfam-dark")
  any_hit      at least one scanned rep has any Pfam hit
  share_any    share of scanned reps with any hit
  top20_*      the same over the 20 largest scanned reps (matches the size-matched comparison)
Representative: novel = conservation anchor (rep of the largest cluster); known = largest S50 rep of the cluster.
Its nsse / nres / plddt come from the natcomms_v3 partition property arrays (store order of projected_s20_seed40/ids.txt).
usage: fold_assignment_summary.py ANCHORS.tsv OUT.tsv      (ANCHORS.tsv: unit, rep_id for novel groups)
"""

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))  # repository root
from reproduce.paths import SAN_PLM  # noqa: E402  (set in .env)
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

P = Path(SAN_PLM)
U = P / "ted_v6/unassigned_protocol_v1"
W = U / "nsf_pipeline_2026-11-19"
V3 = U / "natcomms_v3_2026-11-08"
IDS = P / "ted_v6/projected_s20_seed40/ids.txt"

hc = pd.read_parquet(W / "s4_homology/clusters_step4.parquet")
un = hc[hc.status == "unassigned"].copy()
un["group"] = un.group.astype(int)
g_of = dict(zip(un.cluster, un.group))
pu = pd.read_csv(W / "v11/summary/pfam_units.tsv", sep="\t")
keep = set(pu[pu.s50 >= 20].unit)
dm = pd.read_csv(W / "v11/summary/pfam_domain.tsv", sep="\t", keep_default_na=False)
dm["unit"] = np.where(dm.set == "novel", dm.cluster.map(lambda c: f"G{int(g_of[c])}" if c in g_of else ""), "K" + dm.cluster.astype(str))
dm = dm[dm.unit.isin(keep)]
dm["cov"] = dm.families != ""
dm["any"] = dm.relation != "none"
dm = dm.sort_values(["unit", "s50_size"], ascending=[True, False])
rows = []
for u, g in dm.groupby("unit", sort=False):
    t = g.head(20)
    rows.append({"unit": u, "set": g.set.iloc[0], "reps": len(g), "dark_strict": not g["cov"].any(), "any_hit": bool(g["any"].any()),
                 "share_any": float(g["any"].mean()), "top20_dark_strict": not t["cov"].any(), "top20_any": bool(t["any"].any()),
                 "rep_known": g.id.iloc[0]})
r = pd.DataFrame(rows)
anc = pd.read_csv(sys.argv[1], sep="\t")
r = r.merge(anc, on="unit", how="left")
r["rep_id"] = r.rep_id.fillna(r.rep_known)
# store rows for representatives
with tempfile.NamedTemporaryFile("w", delete=False) as fh:
    fh.write("\n".join(sorted(set(r.rep_id))) + "\n")
    pat = fh.name
out = subprocess.run(f"grep -n -x -F -f {pat} {IDS}", shell=True, capture_output=True, text=True).stdout
row = {line.split(":", 1)[1]: int(line.split(":", 1)[0]) - 1 for line in out.splitlines()}
for k in ("nsse", "nres", "plddt"):
    a = np.load(V3 / f"partition/props_{k}.npy", mmap_mode="r")
    r[k] = r.rep_id.map(lambda i, a=a: float(a[row[i]]) if i in row else np.nan)
r.drop(columns="rep_known").to_csv(sys.argv[2], sep="\t", index=False)
print(r.groupby("set")[["dark_strict", "any_hit", "top20_dark_strict", "top20_any"]].mean().round(3))
print("reps without store row:", r.nsse.isna().sum())
