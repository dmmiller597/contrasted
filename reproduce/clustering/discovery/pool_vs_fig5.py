"""Cross-tabulate the 32.5M discovery pool against the Fig. 5a outcomes, and give each pool domain its novel-superfamily outcome.
Usage: pool_vs_fig5.py CONFIG"""

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))  # repository root
from reproduce.paths import SAN_PLM  # noqa: E402  (set in .env)
import gzip, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s6_tiers import no_precedent, precedent, tf
CFG = json.load(open(sys.argv[1])); P, PAR = CFG["paths"], CFG["params"]; W = Path(P["work"]); O = W / "paper"; O.mkdir(exist_ok=True)
TED = f"{SAN_PLM}/ted_v6/"
V3 = TED + "unassigned_protocol_v1/natcomms_v3_2026-11-08/"; A = TED + "unassigned_protocol_v1/assignment_audit_2026-11-05/aligned_296M/"
# pool -> embedding rows (both files in embedding-store order)
pool = gzip.open(P["pool_ids"], "rt"); nxt = pool.readline().rstrip("\n"); rows = np.empty(32494520, np.int64); k = 0
for i, l in enumerate(open(TED + "projected_s20_seed40/ids.txt")):
    if l.rstrip("\n") == nxt:
        rows[k] = i; k += 1; nxt = pool.readline().rstrip("\n")
        if not nxt: break
assert k == len(rows), (k, len(rows)); print("mapped", k, flush=True)
np.save(O / "pool_store_rows.npy", rows)
# Fig. 5a outcome
b = np.load(V3 + "partition_v11/domain_bucket.npy", mmap_mode="r")[rows]
d = np.load(V3 + "arrays/dist_contrasted.npy", mmap_mode="r")[rows].astype(np.float32)
ns = np.load(V3 + "partition/props_nsse.npy", mmap_mode="r")[rows]
v = np.load(A + "v11_state.npy", mmap_mode="r")[rows]
names = ["has TED v1.1 SF", "ContrasTED superfamily", "Foldseek superfamily", "Candidate novel fold", "Near miss", "Short", "Fold only", "Low confidence or non-globular", "Matches known structure"]
rules = [b == 0, b == 1, b == 2, b == 27, (d >= 0.25) & (d < 0.30), (ns >= 0) & (ns < 6), np.isin(b, [3, 4, 5]), np.isin(b, [10, 11, 12, 22, 23]), np.isin(b, [20, 21, 24, 25, 26])]
o = np.full(len(b), -1, np.int8)
for j, m in enumerate(rules): o[(o < 0) & m] = j
fig5 = pd.Series(np.where(o >= 0, np.array(names, object)[np.maximum(o, 0)], "other"))
# NSF outcome per pool domain
t = PAR["merge_threshold"]; lab = np.load(W / f"s2_merge/labels_t{t}.npy"); unit_pos = np.load(P["unit_rep_pos"])
clus = lab[np.searchsorted(np.unique(unit_pos), unit_pos)]
hc = pd.read_parquet(W / "s4_homology/clusters_step4.parquet"); ga = pd.read_parquet(W / "s6_annotate/groups_annot.parquet").set_index("group")
nov = ga.status == "novel"; ga["cat"] = np.select([~nov, nov & precedent(ga), nov & tf(ga.tm_like)], ["related", "novel, structural precedent", "novel, membrane-like"], "novel, no precedent")
hc["cat"] = np.select([hc.status == "known", hc.status == "related", hc.status == "no_hmm"], ["known", "related", "not assessed"], "")
un = hc.status == "unassigned"; hc.loc[un, "cat"] = hc.group[un].astype(int).map(ga.cat).values
hc["gs50"] = np.where(un, hc.group.map(ga.s50), hc.s50)
cm = dict(zip(hc.cluster, hc.cat)); gm = dict(zip(hc.cluster, hc.gs50))
nsf = pd.Series(clus).map(cm).fillna("small family (< 2 S50)"); gs = pd.Series(clus).map(gm).fillna(1)
x = pd.DataFrame({"fig5": fig5, "nsf": nsf, "gs50": gs.values, "nsse": ns, "v11": v})
x["short"] = x.nsse < 6
ct = pd.crosstab(x.fig5, x.nsf, margins=True); ct.to_csv(O / "pool_fig5_x_nsf.tsv", sep="\t"); print(ct.to_string(), flush=True)
rows_out = []
for k in [0, 2, 5, 20]:
    s = x[x.gs50 >= k] if k else x
    vc = s.nsf.value_counts(); rows_out += [{"min_s50": k, "nsf": c, "domains": int(n)} for c, n in vc.items()]
pd.DataFrame(rows_out).to_csv(O / "pool_domains_by_nsf.tsv", sep="\t", index=False)
print(pd.DataFrame(rows_out).pivot(index="nsf", columns="min_s50", values="domains").to_string())
print("short (<6 SSE) share by nsf:"); print(x.groupby("nsf").short.mean().round(3).to_string())
print("v11 state counts:", x.v11.value_counts().to_dict())
