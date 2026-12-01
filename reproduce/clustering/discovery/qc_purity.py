"""QC: purity of the merge rule, measured on clusters with a known CATH superfamily (labels from step 4c).

Known cluster HMMs are searched against all cluster HMMs (s4_omp.py CONFIG known -> hits_known.tsv.gz). The merge rule used
for unassigned clusters is applied unchanged among known clusters:
  probability >= homology_probability over >= homology_coverage of BOTH HMMs, in BOTH directions, and a shared fold
  (step-1 fold-matched unit pair, else the step-3 representatives, merge rule).
Reported:
  link precision      merge links joining clusters of the same superfamily (also same topology / architecture / class)
  lenient precision   ... or where either cluster's other profile-hit superfamilies include the partner's superfamily
  group purity        connected components over merge links: share of clusters (or S50 clusters, or domains) carrying the
                      majority superfamily of their group, overall and by group S50 tier
  splitting           for superfamilies with >= 2 clusters: groups per superfamily before and after merging
The one-way rule (either direction) is reported alongside for comparison.
Writes WORK/qc_purity/{purity.json, links.parquet, groups.parquet}.
Usage: qc_purity.py CONFIG
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s4d_merge as m  # noqa: E402  (same config: sys.argv[1])

W, PAR = m.W, m.PAR; PR, CV = m.PR, m.CV; O = W / "qc_purity"; O.mkdir(parents=True, exist_ok=True)
TIERS = [PAR["report_min_s50"], *PAR["report_tiers"]]
T0 = m.time.time(); log = lambda msg: print(f"[qc_purity {m.time.time() - T0:7.0f}s] {msg}", flush=True)


def level(sf: pd.Series, n: int) -> pd.Series:
    return sf.str.split(".").str[:n].str.join(".")


def groups_of(kn: pd.DataFrame, edges: list[tuple[str, str]]) -> np.ndarray:
    idx = {n: i for i, n in enumerate(kn.name)}
    if not edges:
        return np.arange(len(kn))
    r = [idx[a] for a, _ in edges]; c = [idx[b] for _, b in edges]
    return connected_components(coo_matrix((np.ones(len(r)), (r, c)), shape=(len(kn), len(kn))), directed=False)[1]


def purity(kn: pd.DataFrame, gcol: str) -> dict:
    out = {}
    gs = kn.groupby(gcol).s50.sum()
    for k in TIERS:
        sub = kn[kn[gcol].map(gs) >= k]
        maj = sub.groupby(gcol).sf.agg(lambda s: s.value_counts().index[0])
        ok = sub.sf.values == sub[gcol].map(maj).values
        multi = sub[gcol].map(sub[gcol].value_counts()) > 1
        out[str(k)] = {"groups": int(sub[gcol].nunique()), "clusters": len(sub),
                       "merged_groups": int(sub.loc[multi, gcol].nunique()),
                       "purity_clusters": float(ok.mean()) if len(sub) else None,
                       "purity_s50": float(sub.s50[ok].sum() / sub.s50.sum()) if len(sub) else None,
                       "purity_domains": float(sub.domains[ok].sum() / sub.domains.sum()) if len(sub) else None,
                       "purity_clusters_in_merged_groups": float(ok[multi.values].mean()) if multi.any() else None,
                       "impure_groups": int((sub.assign(ok=ok).groupby(gcol).ok.all() == False).sum())}
    return out


def splitting(kn: pd.DataFrame, gcol: str) -> dict:
    s = kn.groupby("sf").agg(clusters=("name", "size"), groups=(gcol, "nunique"))
    s = s[s.clusters >= 2]
    return {"superfamilies_with_2plus_clusters": len(s), "clusters_per_sf_median": float(s.clusters.median()),
            "groups_per_sf_median": float(s.groups.median()), "clusters_per_sf_mean": float(s.clusters.mean()),
            "groups_per_sf_mean": float(s.groups.mean()), "sf_in_one_group": float((s.groups == 1).mean())}


def main() -> None:
    t = PAR["merge_threshold"]
    lab = np.load(W / f"s2_merge/labels_t{t}.npy"); U = int(lab.max()) + 1
    hc = pd.read_parquet(W / "s4_homology/clusters_s4c.parquet")
    kn = hc[hc.status == "known"].reset_index(drop=True)
    sf_of, c_of = dict(zip(kn.name, kn.sf)), dict(zip(hc.name, hc.cluster))
    alt = dict(zip(kn.name, kn.profile_sfs.fillna("").str.split().map(set)))
    x = pd.read_csv(W / "s4_homology/hits_known.tsv.gz", sep="\t")
    x = x[(x.prob >= PR) & (x["query"] != x.target)]
    assert x["query"].isin(sf_of).all(), "known-search queries must all be known clusters"
    x = x[x.target.isin(sf_of)]
    qc = (x.qend - x.qstart + 1) / x.qlen; tc = (x.tend - x.tstart + 1) / x.tlen
    x = x[np.minimum(qc, tc) >= CV]
    dp = set(zip(x["query"], x.target))
    recip = {tuple(sorted(p)) for p in dp if (p[1], p[0]) in dp}; oneway = {tuple(sorted(p)) for p in dp}
    log(f"{len(kn):,} known clusters; links before fold check: reciprocal {len(recip):,}, one-way {len(oneway):,}")
    ckey = lambda a, b: min(c_of[a], c_of[b]) * U + max(c_of[a], c_of[b])
    cand = {ckey(a, b): (a, b) for a, b in oneway}
    have = m.fold_pairs_step1(lab, np.fromiter(cand, np.int64), U)
    miss = [(min(c_of[a], c_of[b]), max(c_of[a], c_of[b])) for k, (a, b) in cand.items() if k not in have]
    log(f"step-1 fold match for {len(have):,} of {len(cand):,}; checking {len(miss):,} on representatives")
    rb, _ = m.fold_pairs_reps(miss)
    fold = have | {a * U + b for a, b in rb}
    res = {"known_clusters": len(kn), "links_before_fold": {"reciprocal": len(recip), "oneway": len(oneway)}, "fold_rescued": len(rb)}
    links = []
    for rule, ps in [("reciprocal", recip), ("oneway", oneway)]:
        e = [p for p in ps if ckey(*p) in fold]
        L = pd.DataFrame(e, columns=["a", "b"]); L["rule"] = rule
        sa, sb = L.a.map(sf_of), L.b.map(sf_of)
        L["same_sf"] = sa == sb
        L["lenient"] = L.same_sf | np.array([b_sf in alt[a] or a_sf in alt[b] for a, b, a_sf, b_sf in zip(L.a, L.b, sa, sb)], bool)
        for n, nm in [(3, "topology"), (2, "architecture"), (1, "class")]:
            L[f"same_{nm}"] = level(sa, n) == level(sb, n)
        links.append(L)
        kn[f"group_{rule}"] = groups_of(kn, e)
        res[rule] = {"links": len(L), "link_precision_sf": float(L.same_sf.mean()) if len(L) else None,
                     "link_precision_sf_lenient": float(L.lenient.mean()) if len(L) else None,
                     "link_precision_topology": float(L.same_topology.mean()) if len(L) else None,
                     "link_precision_architecture": float(L.same_architecture.mean()) if len(L) else None,
                     "link_precision_class": float(L.same_class.mean()) if len(L) else None,
                     "purity": purity(kn, f"group_{rule}"), "splitting_after_merge": splitting(kn, f"group_{rule}"),
                     "largest_group_clusters": int(kn[f"group_{rule}"].value_counts().max())}
    kn["group_none"] = np.arange(len(kn)); res["splitting_before_merge"] = splitting(kn, "group_none")
    pd.concat(links, ignore_index=True).to_parquet(O / "links.parquet")
    kn[["name", "cluster", "s50", "domains", "sf", "profile_sfs", "group_reciprocal", "group_oneway"]].to_parquet(O / "groups.parquet")
    json.dump(res, open(O / "purity.json", "w"), indent=1)
    log("DONE " + json.dumps({r: {k: res[r][k] for k in ["links", "link_precision_sf", "link_precision_sf_lenient"]} for r in ["reciprocal", "oneway"]}))
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
