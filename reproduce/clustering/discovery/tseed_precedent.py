"""HomCheck topology-only domains (T-seeds) that pass the pool filters but were left out of the discovery pool: how many, and how many
already match a CATH S95 (PDB) domain under the structural-precedent rule of step 6 (qcov >= 0.7 and qTM >= 0.5, normalised by the TED domain)
and under the step-3 fold-match rule (containment either way). Post hoc (2026-11-23), no new searches: the HomCheck rank-1 Foldseek hit of each
T-seed is read from assignments/homcheck_c_fs/t_seeds.tsv.gz. Also counts the TED v1.1 fold-labelled domains that did enter the pool.
Quality masks as paper_data.py. Writes WORK/paper/tseed_precedent.json. Usage: tseed_precedent.py CONFIG
"""

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))  # repository root
from reproduce.paths import SAN_PLM  # noqa: E402  (set in .env)
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CFG = json.load(open(sys.argv[1])); W = Path(CFG["paths"]["work"]); O = W / "paper"
TED = f"{SAN_PLM}/ted_v6/"; UP = TED + "unassigned_protocol_v1/"; V3 = UP + "natcomms_v3_2026-11-08/"
b = np.load(V3 + "partition_v11/domain_bucket.npy"); N = len(b)
nsse = np.load(V3 + "partition/props_nsse.npy", mmap_mode="r")
hr = np.load(TED + "unassigned_hdbscan_v1/rows.npy").astype(np.int64); ist = np.load(TED + "unassigned_hdbscan_v1/is_tseed.npy")
q = {k: np.load(UP + f"step1/{k}.npy") for k in ["consensus", "plddt", "packing_density", "norm_rg"]}
prow = np.load(O / "pool_store_rows.npy"); cp = np.unique(q["consensus"][np.searchsorted(hr, prow)])
pq = np.isin(q["consensus"], cp) & (q["plddt"] > 70) & (q["packing_density"] > 10.333) & (q["norm_rg"] < 0.356)
rows = np.sort(hr[pq & ist])
assert not np.isin(rows, prow).any()
uni_r = b[rows] != 0
short_r = (np.asarray(nsse[rows]) >= 0) & (np.asarray(nsse[rows]) < 6)
res = {"tseeds": int(ist.sum()), "tseeds_pass_filters": int(len(rows)), "pass_with_ted_sf": int((~uni_r).sum()),
       "pass_unclassified": int(uni_r.sum()), "pass_unclassified_short": int((uni_r & short_r).sum()),
       "pass_unclassified_not_short": int((uni_r & ~short_r).sum())}
in_pool = np.zeros(N, bool); in_pool[prow] = True
res["pool_ted_topology"] = {"foldseek": int((in_pool & (b == 3)).sum()), "foldclass": int((in_pool & (b == 4)).sum())}
want = set(rows.tolist()); uni_set = set(rows[uni_r].tolist()); ids = {}
with open(TED + "projected_s20_seed40/ids.txt") as f:
    for i, line in enumerate(f):
        if i in want:
            ids[line.rstrip("\n")] = i in uni_set
assert len(ids) == len(rows)
t = pd.read_csv(TED + "assignments/homcheck_c_fs/t_seeds.tsv.gz", sep="\t", usecols=["query_id", "qtmscore", "ttmscore", "qcov", "tcov"])
t = t[t.query_id.isin(ids.keys())].copy(); t["uni"] = t.query_id.map(ids)
assert len(t) == len(rows)
for lab, g in (("all", t), ("unclassified", t[t.uni]), ("with_ted_sf", t[~t.uni])):
    cov = (g.qcov >= 0.7) & (g.qtmscore >= 0.5)
    fold = cov | ((g.tcov >= 0.7) & (g.ttmscore >= 0.5))
    res[f"precedent_rule_{lab}"] = {"n": int(len(g)), "covered": int(cov.sum()), "pct_covered": round(100 * cov.mean(), 2),
                                    "fold_match": int(fold.sum()), "pct_fold_match": round(100 * fold.mean(), 2), "median_qcov": float(g.qcov.median())}
(O / "tseed_precedent.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
