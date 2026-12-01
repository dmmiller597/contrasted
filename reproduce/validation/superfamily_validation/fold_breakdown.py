#!/usr/bin/env python3
"""E2 (v15): which CATH topologies hold the candidate groups, compared with known clusters, and does the Pfam gap
survive structural-simplicity controls and a Pfam recount at any coverage?

Inputs:
  outputs/analysis/domain_architectures/closest_cath_matches.tsv  best CATH S95 match per novel group (CATH tier) / own-SF match per known cluster
                                       (sf, tm = max of qtm/ttm, qtm, ttm)
  outputs/analysis/superfamily_validation/fold_matches/e2_units.tsv Pfam strict/any-hit flags and representative nsse/nres/plddt (from fold_assignment_summary.py)
  data/cath-domain-sf-list-v4_4.txt    superfamilies per topology (superfold scale)
  CATH names v4.4
Units: novel groups and known clusters with >= 20 S50. Topology = first three levels of the matched superfamily.
Strata: all; rep nsse >= 6; min(qtm, ttm) >= 0.5 (both domains); excluding class 4 and topologies 1.20.5 and 1.10.287.
Outputs (outputs/analysis/superfamily_validation/fold_matches/): topology_table.tsv, strata.tsv, pfam_gap_by_sse.tsv, summary.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
O = ROOT / "outputs/analysis/superfamily_validation/fold_matches"
rng = np.random.default_rng(20261125)

p = pd.read_csv(ROOT / "outputs/analysis/domain_architectures/closest_cath_matches.tsv", sep="\t", low_memory=False)
p = p[p.sf.notna()].copy()
p["unit"] = np.where(p.set == "novel", "G" + p.id.astype(int).astype(str), "K" + p.id.astype(int).astype(str))
u = pd.read_csv(O / "e2_units.tsv", sep="\t")
d = p.merge(u.drop(columns="set"), on="unit", how="inner")
print("matched units:", d.groupby("set").size().to_dict(), "of", p.groupby("set").size().to_dict())
d["T"] = d.sf.str.rsplit(".", n=1).str[0]
d["min_tm"] = d[["qtm", "ttm"]].min(axis=1)
d["cls"] = d.sf.str[0]

names = {}
for line in open(ROOT / "reproduce/data/cath-names-v4_4_0.txt"):
    if not line.startswith("#"):
        x = line.split(None, 2)
        if len(x) == 3:
            names[x[0]] = x[2].strip().lstrip(":")
sfl = pd.read_csv(ROOT / "data/cath-domain-sf-list-v4_4.txt", sep=r"\s+", header=None, names=["dom", "sf"], comment="#")
n_sf = sfl.sf.drop_duplicates().str.rsplit(".", n=1).str[0].value_counts()

STRATA = {
    "all": lambda x: np.ones(len(x), bool),
    "nsse_ge6": lambda x: x.nsse >= 6,
    "min_tm_ge0.5": lambda x: x.min_tm >= 0.5,
    "no_class4_no_1.20.5_1.10.287": lambda x: (x.cls != "4") & ~x["T"].isin(["1.20.5", "1.10.287"]),
    "nsse_ge6_and_min_tm_ge0.5": lambda x: (x.nsse >= 6) & (x.min_tm >= 0.5),
}


def ratio_ci(nov, kn, t, n=1000):
    a, b = (nov["T"] == t).to_numpy(), (kn["T"] == t).to_numpy()
    r = []
    for _ in range(n):
        ia, ib = rng.integers(0, len(a), len(a)), rng.integers(0, len(b), len(b))
        pa, pb = a[ia].mean(), b[ib].mean()
        r.append(pa / pb if pb > 0 else np.nan)
    return np.nanpercentile(r, [2.5, 97.5])


rows, tops = [], {}
for s, f in STRATA.items():
    x = d[f(d)]
    nov, kn = x[x.set == "novel"], x[x.set == "known"]
    dark = nov[nov.top20_dark_strict]
    rows.append({"stratum": s, "novel_groups": len(nov), "known_clusters": len(kn), "novel_dark_top20": round(nov.top20_dark_strict.mean(), 3),
                 "known_dark_top20": round(kn.top20_dark_strict.mean(), 3), "novel_nohit_top20": round(1 - nov.top20_any.mean(), 3),
                 "known_nohit_top20": round(1 - kn.top20_any.mean(), 3), "topologies_with_dark": int(dark["T"].nunique()),
                 "top10_share_of_dark": round(dark["T"].value_counts().head(10).sum() / max(len(dark), 1), 3),
                 "rossmann_ratio": round((nov["T"] == "3.40.50").mean() / max((kn["T"] == "3.40.50").mean(), 1e-9), 2)})
    t = pd.DataFrame({"novel": nov["T"].value_counts(), "novel_dark": dark["T"].value_counts(), "known": kn["T"].value_counts()}).fillna(0).astype(int)
    t["novel_share"] = t.novel / len(nov)
    t["known_share"] = t.known / len(kn)
    t["ratio"] = t.novel_share / t.known_share.replace(0, np.nan)
    t["dark_share_in_T"] = t.novel_dark / t.novel.replace(0, np.nan)
    t["cath_superfamilies_in_T"] = t.index.map(n_sf).fillna(0).astype(int)
    t["name"] = t.index.map(names)
    t = t.sort_values("novel_dark", ascending=False)
    if s in ("all", "nsse_ge6_and_min_tm_ge0.5"):
        ci = [ratio_ci(nov, kn, T) for T in t.index[:20]]
        t.loc[t.index[:20], "ratio_lo"] = [c[0] for c in ci]
        t.loc[t.index[:20], "ratio_hi"] = [c[1] for c in ci]
    t.index.name = "topology"
    t.to_csv(O / f"topology_table_{s}.tsv", sep="\t")
    tops[s] = t.head(20)
st = pd.DataFrame(rows)
st.to_csv(O / "strata.tsv", sep="\t", index=False)
print(st.to_string(index=False))

# Pfam gap within SSE bins (size-matched top-20 rule) and by representative length
d["sse_bin"] = pd.cut(d.nsse, [-1, 5, 9, 14, 1000], labels=["<6", "6-9", "10-14", ">=15"])
g = d.groupby(["sse_bin", "set"], observed=True).agg(units=("unit", "size"), dark=("top20_dark_strict", "mean"), nohit=("top20_any", lambda v: 1 - v.mean())).round(3).reset_index()
g.to_csv(O / "pfam_gap_by_sse.tsv", sep="\t", index=False)
print(g.to_string(index=False))
sse_share = d.groupby("set").apply(lambda x: pd.Series({"nsse_lt6": (x.nsse < 6).mean(), "median_nsse": x.nsse.median(), "median_nres": x.nres.median(),
                                                         "min_tm_ge0.5": (x.min_tm >= 0.5).mean()}), include_groups=False).round(3)
print(sse_share)
cols = ["novel", "novel_dark", "known", "novel_share", "known_share", "ratio", "dark_share_in_T", "cath_superfamilies_in_T", "name"]
for s in ("all", "nsse_ge6_and_min_tm_ge0.5"):
    print(f"\n== top 20 topologies by Pfam-dark novel groups: {s}")
    print(tops[s][cols + [c for c in ("ratio_lo", "ratio_hi") if c in tops[s]]].round(3).to_string())
json.dump({"strata": rows, "sse": sse_share.to_dict()}, open(O / "summary.json", "w"), indent=1, default=float)
