"""v11 sections 1-4 (PRESPEC_novel_utility.md, Amendments 1-2): structural context tiers, Pfam coverage, Pfam boundary relations and links.

Inputs (WORK): s6_annotate/groups_annot.parquet, s4_homology/clusters_step4.parquet, s3_cathfold/hits.parquet (CATH S95, containment),
v11/struct95_{ecod,pdb}.parquet, v11/pfam/{pfam_hits.tsv.gz, members.tsv}; Pfam-A model lengths and clans; ECOD domain list.
Outputs (WORK/v11/summary/):
  group_tiers.tsv     per novel group (>= 5 S50): tier (cath / ecod / pdb / never), covered flag of the deciding library, best ECOD
                      architecture / X-group, best PDB entry
  tier_counts.tsv     groups and domains per tier and covered flag, at >= 5 and >= 20 S50
  pfam_domain.tsv     per scanned S50 representative: covering families, relation (concordant / within / across / none)
  pfam_units.tsv      per novel group and per baseline known cluster: coverage class (dark / sparse / covered), domain-weighted share
                      without Pfam, families, clans, cross-clan link, DUF link, majority relation
  pfam_links.tsv      the family sets of groups with a cross-clan or DUF link (with family names)
  summary.json        headline counts
Usage: families_summary.py CONFIG
"""

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))  # repository root
from reproduce.paths import SAN_PLM  # noqa: E402  (set in .env)
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CFG = json.load(open(sys.argv[1])); P, PAR, AN = CFG["paths"], CFG["params"], CFG["annotation"]
W = Path(P["work"]); V = W / "v11"; O = V / "summary"; O.mkdir(parents=True, exist_ok=True)
TM, COV = PAR["fold_tm"], PAR["fold_cov"]
PFAM_HMM = f"{SAN_PLM}/data/external_2026-10/Pfam-A.hmm.gz"
CLANS = V / "pfam" / "Pfam-A.clans.tsv.gz"
log = lambda m: print(f"[v11sum] {m}", flush=True)

ga = pd.read_parquet(W / "s6_annotate/groups_annot.parquet")
hc = pd.read_parquet(W / "s4_homology/clusters_step4.parquet")
un = hc[hc.status == "unassigned"].copy(); un["group"] = un.group.astype(int)
nov = ga[(ga.status == "novel") & (ga.s50 >= PAR["report_tiers"][0])].set_index("group")
g_of = dict(zip(un.cluster, un.group))

# ---------------------------------------------------------------- 1. tiers
s3 = pd.read_parquet(W / "s3_cathfold/hits.parquet", columns=["cluster", "qtm", "ttm", "qcov", "tcov"])
s3["covered"] = (s3.qcov >= COV) & (s3.qtm >= TM)
lib = {"cath": s3}
for db in ("ecod", "pdb"):
    lib[db] = pd.read_parquet(V / f"struct95_{db}.parquet")
for k, x in lib.items():
    x["group"] = x.cluster.map(g_of); lib[k] = x[x.group.isin(nov.index)]
ecod = pd.read_csv(AN["ecod_domains"], sep="\t", comment="#", header=None, usecols=[0, 8, 9, 10], names=["uid", "arch", "x", "h"], dtype=str)
ecod = ecod[ecod.uid.str.isdigit()].assign(uid=lambda e: e.uid.astype(int)).drop_duplicates("uid").set_index("uid")
t = pd.DataFrame(index=nov.index)
for k, x in lib.items():
    t[f"{k}_match"] = t.index.isin(set(x.group)); t[f"{k}_covered"] = t.index.isin(set(x.group[x.covered]))
e = lib["ecod"].assign(best=np.maximum(np.where(lib["ecod"].qcov >= COV, lib["ecod"].qtm, 0), np.where(lib["ecod"].tcov >= COV, lib["ecod"].ttm, 0)))
e = e.sort_values("best", ascending=False).drop_duplicates("group").set_index("group")
uid = e.target.str.extract(r"(\d+)")[0].astype(float).astype("Int64")
t["ecod_best_arch"] = uid.map(ecod.arch).reindex(t.index); t["ecod_best_x"] = uid.map(ecod.x).reindex(t.index)
p = lib["pdb"].assign(best=np.maximum(np.where(lib["pdb"].qcov >= COV, lib["pdb"].qtm, 0), np.where(lib["pdb"].tcov >= COV, lib["pdb"].ttm, 0)))
p = p.sort_values("best", ascending=False).drop_duplicates("group").set_index("group")
t["pdb_best"] = p.target.str[:4].reindex(t.index)
t["tier"] = np.select([t.cath_match, t.ecod_match, t.pdb_match], ["cath", "ecod", "pdb"], "never")
t["tier_covered"] = np.select([t.tier == "cath", t.tier == "ecod", t.tier == "pdb"], [t.cath_covered, t.ecod_covered, t.pdb_covered], False)
t = t.join(nov[["s50", "domains", "clusters", "novel_fold"]])
assert (t.tier == "cath").sum() == (~t.novel_fold.astype(bool)).sum(), "CATH tier must equal the known-fold groups of step 5"
t.reset_index().to_csv(O / "group_tiers.tsv", sep="\t", index=False)
rows = []
for k in (PAR["report_tiers"][0], 20):
    s = t[t.s50 >= k]
    for tier in ("cath", "ecod", "pdb", "never"):
        for cv in (True, False):
            q = s[(s.tier == tier) & (s.tier_covered == cv)]
            rows.append({"min_s50": k, "tier": tier, "covered": cv, "groups": len(q), "domains": int(q.domains.sum())})
pd.DataFrame(rows).to_csv(O / "tier_counts.tsv", sep="\t", index=False)
log("tiers\n" + pd.DataFrame(rows).to_string(index=False))

# ---------------------------------------------------------------- 2-4. Pfam
leng, acc, name = {}, None, None
with gzip.open(PFAM_HMM, "rt") as f:
    for l in f:
        if l.startswith("NAME "):
            name = l.split()[1]
        elif l.startswith("ACC "):
            acc = l.split()[1].split(".")[0]
        elif l.startswith("LENG "):
            leng[acc] = int(l.split()[1])
cl = pd.read_csv(CLANS, sep="\t", header=None, names=["pf", "clan", "clan_id", "pf_id", "desc"])
clan = {r.pf: (r.clan if isinstance(r.clan, str) and r.clan else r.pf) for r in cl.itertuples()}
pid = dict(zip(cl.pf, cl.pf_id)); pdesc = dict(zip(cl.pf, cl.desc))
mem = pd.read_csv(V / "pfam/members.tsv", sep="\t")
h = pd.read_csv(V / "pfam/pfam_hits.tsv.gz", sep="\t")
h["pf"] = h.pfam_acc.str.split(".").str[0]; h["model_frac"] = (h.hmm_to - h.hmm_from + 1) / h.pf.map(leng)
assert h.model_frac.notna().mean() > 0.999, "Pfam model lengths missing"


def per_domain(g):
    L = int(g.qlen.iloc[0]); fams, rel = [], []
    for pf, x in g.groupby("pf"):
        cov = np.zeros(L, bool)
        for a, b in zip(x.env_from, x.env_to):
            cov[a - 1:b] = True
        fe = cov.mean(); mf = x.model_frac.max()
        if fe >= 0.5:
            fams.append(pf)
        rel.append("within" if fe < 0.5 else ("across" if mf < 0.5 else "concordant"))
    r = "concordant" if "concordant" in rel else ("across" if "across" in rel else "within")
    return pd.Series({"families": " ".join(sorted(fams)), "relation": r})


pd_ = h.groupby("id").apply(per_domain)
dm = mem.set_index("id").join(pd_); dm["families"] = dm.families.fillna(""); dm["relation"] = dm.relation.fillna("none")
dm.reset_index().to_csv(O / "pfam_domain.tsv", sep="\t", index=False)
dm["unit"] = np.where(dm.set == "novel", dm.cluster.map(g_of).map(lambda g: f"G{int(g)}" if g == g else None), "K" + dm.cluster.astype(str))
dm = dm[dm.unit.notna()]
is_duf = lambda f: str(pid.get(f, "")).startswith(("DUF", "UPF"))  # noqa: E731
out = []
for u, g in dm.groupby("unit"):
    fam = sorted({f for s in g.families for f in s.split()})
    clans = {clan.get(f, f) for f in fam}
    covered = g.families != ""; w = g.s50_size
    rel = g.relation[g.relation != "none"]
    out.append({"unit": u, "set": g.set.iloc[0], "reps": len(g), "share_reps_covered": float(covered.mean()),
                "share_domains_without_pfam": float(w[~covered].sum() / w.sum()),
                "coverage": "dark" if not covered.any() else ("sparse" if covered.mean() < 0.10 else "covered"),
                "families": " ".join(fam), "n_families": len(fam), "n_clans": len(clans), "cross_clan": len(clans) >= 2,
                "duf_link": any(is_duf(f) for f in fam) and any(not is_duf(f) for f in fam),
                "relation": rel.mode().iloc[0] if len(rel) else "none"})
pu = pd.DataFrame(out)
pu["s50"] = pu.unit.map(lambda u: nov.s50.get(int(u[1:])) if u.startswith("G") else hc.set_index("cluster").s50.get(int(u[1:])))
pu.to_csv(O / "pfam_units.tsv", sep="\t", index=False)
lk = pu[pu.cross_clan | pu.duf_link].copy()
lk["family_names"] = lk.families.map(lambda s: "; ".join(f"{f}:{pid.get(f, '?')}" for f in s.split()))
lk.to_csv(O / "pfam_links.tsv", sep="\t", index=False)
summ = {}
for k in (PAR["report_tiers"][0], 20):
    n = pu[(pu.set == "novel") & (pu.s50 >= k)]; b = pu[(pu.set == "known") & (pu.s50 >= 20)]
    summ[f"novel_ge{k}"] = {"groups": len(n), **n.coverage.value_counts().to_dict(), "cross_clan": int(n.cross_clan.sum()),
                            "duf_link": int(n.duf_link.sum()), "relation": n.relation.value_counts().to_dict(),
                            "median_share_domains_without_pfam": float(n.share_domains_without_pfam.median())}
summ["known_ge20_baseline"] = {"clusters": len(b), **b.coverage.value_counts().to_dict(), "cross_clan": int(b.cross_clan.sum()),
                               "duf_link": int(b.duf_link.sum()), "relation": b.relation.value_counts().to_dict()}
summ["tiers"] = rows
json.dump(summ, open(O / "summary.json", "w"), indent=1, default=str); log(json.dumps({k: v for k, v in summ.items() if k != "tiers"}, indent=1, default=str))
