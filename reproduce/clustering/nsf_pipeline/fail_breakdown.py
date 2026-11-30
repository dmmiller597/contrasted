"""Why domains fail the pool's quality filters (Fig. 5d, v10): the census domains with outcome 'Failed quality filters' split by which
filter they fail (segmentation consensus, mean pLDDT > 70, globularity), plus their length and pLDDT distributions, and the same
distributions for the pool and for domains with a TED v1.1 superfamily (sampled). Masks reproduce paper_data.py exactly.
Writes WORK/paper/fail_breakdown.json and fail_props_sample.tsv. Usage: fail_breakdown.py CONFIG
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

CFG = json.load(open(sys.argv[1])); W = Path(CFG["paths"]["work"]); O = W / "paper"
TED = "/SAN/orengolab/cath_plm/contrasted/ted_v6/"; UP = TED + "unassigned_protocol_v1/"; V3 = UP + "natcomms_v3_2026-11-08/"
prow = np.load(O / "pool_store_rows.npy")
b = np.load(V3 + "partition_v11/domain_bucket.npy")
nsse = np.load(V3 + "partition/props_nsse.npy", mmap_mode="r")
N = len(b)
in_pool = np.zeros(N, bool); in_pool[prow] = True
hr = np.load(TED + "unassigned_hdbscan_v1/rows.npy").astype(np.int64)
is_t = np.zeros(N, bool); is_t[hr] = np.load(TED + "unassigned_hdbscan_v1/is_tseed.npy")
q = {k: np.load(UP + f"step1/{k}.npy") for k in ["consensus", "plddt", "packing_density", "norm_rg"]}
cons_pool = np.unique(q["consensus"][np.searchsorted(hr, prow)])
cons_bad = ~np.isin(q["consensus"], cons_pool); pl_bad = ~(q["plddt"] > 70); gl_bad = ~((q["packing_density"] > 10.333) & (q["norm_rg"] < 0.356))
fail = np.zeros(N, bool); fail[hr] = cons_bad | pl_bad | gl_bad
uni = b != 0
short_all = (nsse >= 0) & (nsse < 6)
failed = uni & (b != 1) & (b != 2) & ~in_pool & ~short_all & fail   # quality precedes the fold label (paper_data.py, 2026-11-23)
pos = np.searchsorted(hr, np.flatnonzero(failed))
c, p_, g = cons_bad[pos], pl_bad[pos], gl_bad[pos]
combo = {}
for kc in (0, 1):
    for kp in (0, 1):
        for kg in (0, 1):
            if kc or kp or kg:
                combo[f"consensus{kc}_plddt{kp}_globular{kg}"] = int(((c == kc) & (p_ == kp) & (g == kg)).sum())
res = {"failed": int(failed.sum()), "fail_consensus": int(c.sum()), "fail_plddt": int(p_.sum()), "fail_globularity": int(g.sum()), "combos": combo,
       "cons_pool_codes": cons_pool.tolist()}
# property samples: failed, pool (unclassified part), TED v1.1 superfamily domains
nres = np.load(V3 + "partition/props_nres.npy", mmap_mode="r"); plp = np.load(V3 + "partition/props_plddt.npy", mmap_mode="r")
rng = np.random.default_rng(20261122)
rows = []
for name, idx in (("failed", np.flatnonzero(failed)), ("pool", np.flatnonzero(in_pool & uni)), ("ted_superfamily", np.flatnonzero(b == 0))):
    s = np.sort(rng.choice(idx, size=min(200_000, len(idx)), replace=False))
    rows.append(pd.DataFrame({"set": name, "nres": np.asarray(nres[s]), "plddt": np.asarray(plp[s], dtype=np.float32), "nsse": np.asarray(nsse[s])}))
    res[f"n_{name}"] = int(len(idx))
pd.concat(rows).to_csv(O / "fail_props_sample.tsv", sep="\t", index=False)
(O / "fail_breakdown.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
