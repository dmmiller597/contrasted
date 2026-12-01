"""Chopping audit (post-processing; no new searches; does not change any status or count).

Flags TED-vs-CATH domain-boundary discrepancies per step-4 cluster and ranks failure modes, from data already on disk.
1. Greedy non-overlapping TEDLH tiling per cluster: hits_tedlh with prob >= 95 and >= 30 aligned columns, target -> CATH
   superfamily, ordered by prob desc, E-value asc, score desc; a hit is accepted if its overlap with every accepted tile is
   < 20% of the shorter of the two (query coordinates). Recorded: n_tiles, n_distinct_tile_sfs, tiled_qcov (union / qlen),
   tile_sfs, and for the top tile qcov, tcov, E-value and position on the CATH domain (top_tile_tpos: N / C / internal /
   full, from tstart/tlen and tend/tlen against 0.15 and 0.85).
2. One chop_flag per cluster (first rule that applies; CV = homology_coverage):
   symmetric_known       known, deciding hit covers >= CV of both HMMs
   underchop_tandem      known/related, qcov < CV <= tcov, >= 2 tiles, one superfamily   (TED domain = 2+ copies)
   underchop_hetero      ... >= 2 tiles, >= 2 superfamilies                               (TED domain = 2+ CATH domains)
   underchop_extension   ... <= 1 tile                                                    (one CATH domain + extra region)
   overchop              known/related, qcov >= CV > tcov                                 (TED domain = part of a CATH domain)
   straddling_mischop    unassigned, and >= 2 tiles with tiled_qcov >= CV, or one tile with 0.40 <= qcov, tcov < CV and
                         E-value <= 1e-5                                                  (TED boundary cuts across CATH ones)
   fold_only_asymmetric  unassigned, a step-3 CATH fold match but none symmetric (fold_overchop / fold_underchop from the
                         best step-3 hit: qcov >= CV > tcov = TED domain inside a CATH domain, the reverse = underchop)
   clean_unflagged       everything else
   Auxiliary: borderline_near_miss (unassigned, a prob >= 90 TEDLH hit with max(qcov, tcov) >= 0.60);
   ecod_symmetric (unassigned clusters searched in step 6: an ECOD F40 hit covering >= CV of both, TM >= fold_tm; NaN if
   not searched) separates CATH-convention differences (ECOD agrees with TED) from likely TED mischops.
Writes WORK/s6_chopping_audit/: cluster_chopping.parquet, novel_group_chopping.parquet, summary_by_flag.tsv,
novel_group_summary.tsv, top_chopping_sfs.tsv.
Usage: s6_chopping_audit.py CONFIG
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s6_tiers import no_precedent  # noqa: E402

CFG = json.load(open(sys.argv[1])); PAR = CFG["params"]; W = Path(CFG["paths"]["work"]); O = W / "s6_chopping_audit"
O.mkdir(parents=True, exist_ok=True)
PR, CV, TM = PAR["homology_probability"], PAR["homology_coverage"], PAR["fold_tm"]
MIN_COLS, MAX_OV, NEAR_PR, NEAR_COV, PART_LO, PART_E = 30, 0.20, 90, 0.60, 0.40, 1e-5
TIERS = [PAR["report_min_s50"], *PAR["report_tiers"]]
MODES = ["overchop", "underchop_tandem", "underchop_hetero", "underchop_extension", "straddling_mischop"]
t0 = time.time(); log = lambda m: print(f"[chop {time.time() - t0:6.0f}s] {m}", flush=True)


def tpos(ts: np.ndarray, te: np.ndarray, tl: np.ndarray) -> np.ndarray:
    a, b = (ts - 1) / tl, te / tl
    return np.select([(a < 0.15) & (b < 0.85), (a >= 0.15) & (b >= 0.85), (a >= 0.15) & (b < 0.85)], ["N", "C", "internal"], "full")


def tile(x: pd.DataFrame) -> pd.DataFrame:
    """Greedy tiling; x sorted by query then rank order."""
    q = x["query"].values; qs, qe = x.qstart.values, x.qend.values
    bounds = np.flatnonzero(np.r_[True, q[1:] != q[:-1], True])
    keep = np.zeros(len(x), bool)
    for i in range(len(bounds) - 1):
        a, b = bounds[i], bounds[i + 1]; acc = []
        for j in range(a, b):
            s, e = qs[j], qe[j]; L = e - s + 1
            if all(max(0, min(e, e2) - max(s, s2) + 1) < MAX_OV * min(L, e2 - s2 + 1) for s2, e2 in acc):
                acc.append((s, e)); keep[j] = True
    t = x[keep].copy()

    def union(g: pd.DataFrame) -> int:
        iv = sorted(zip(g.qstart, g.qend)); tot, cs, ce = 0, *iv[0]
        for s, e in iv[1:]:
            if s > ce:
                tot += ce - cs + 1; cs, ce = s, e
            else:
                ce = max(ce, e)
        return tot + ce - cs + 1
    top = t.drop_duplicates("query").set_index("query")
    out = pd.DataFrame({"n_tiles": t.groupby("query").size(), "n_distinct_tile_sfs": t.groupby("query").sf.nunique(),
                        "tile_sfs": t.groupby("query").sf.agg(lambda s: "|".join(dict.fromkeys(s)))})
    out["tiled_qcov"] = t.groupby("query")[["qstart", "qend"]].apply(union) / top.qlen
    out["top_tile_sf"] = top.sf; out["top_tile_qcov"] = top.qcov; out["top_tile_tcov"] = top.tcov
    out["top_tile_evalue"] = top.evalue; out["top_tile_prob"] = top.prob
    out["top_tile_tpos"] = tpos(top.tstart.values, top.tend.values, top.tlen.values)
    return out


def main() -> None:
    hc = pd.read_parquet(W / "s4_homology/clusters_step4.parquet")
    log(f"{len(hc):,} step-4 clusters; reading TEDLH hits")
    x = pd.read_csv(W / "s4_homology/hits_tedlh.tsv.gz", sep="\t", usecols=["query", "target", "prob", "evalue", "score", "cols",
                    "qstart", "qend", "qlen", "tstart", "tend", "tlen"])
    x = x[(x.prob >= NEAR_PR) & (x["query"] != x.target)]
    x["sf"] = x.target.str.split("|", n=1).str[0]
    assert x.sf.str.fullmatch(r"\d+\.\d+\.\d+\.\d+").mean() > 0.99, "TEDLH target names do not start with a superfamily"
    x["qcov"] = (x.qend - x.qstart + 1) / x.qlen; x["tcov"] = (x.tend - x.tstart + 1) / x.tlen
    unassigned = set(hc.name[hc.status == "unassigned"])
    near = x[x["query"].isin(unassigned) & (np.maximum(x.qcov, x.tcov) >= NEAR_COV)]
    near_q = set(near["query"]); near_best = near.sort_values("prob", ascending=False).drop_duplicates("query").set_index("query")
    x = x[(x.prob >= PR) & (x.cols >= MIN_COLS)].sort_values(["query", "prob", "evalue", "score"], ascending=[True, False, True, False], kind="mergesort")
    log(f"{len(x):,} hits with prob >= {PR} and >= {MIN_COLS} columns over {x['query'].nunique():,} clusters; tiling")
    tl = tile(x)
    log(f"tiled: mean {tl.n_tiles.mean():.2f} tiles per cluster with a hit")
    c = hc[["name", "cluster", "group", "status", "sf", "qcov", "tcov", "symmetric", "s50", "domains", "rep_pos", "novel_fold"]].set_index("name").join(tl)
    c["n_tiles"] = c.n_tiles.fillna(0).astype(int); c["n_distinct_tile_sfs"] = c.n_distinct_tile_sfs.fillna(0).astype(int)
    c["borderline_near_miss"] = c.index.isin(near_q) & (c.status == "unassigned")
    c["near_miss_sf"] = near_best.sf.reindex(c.index); c["near_miss_prob"] = near_best.prob.reindex(c.index)
    c["near_miss_qcov"] = near_best.qcov.reindex(c.index); c["near_miss_tcov"] = near_best.tcov.reindex(c.index)
    # step 3 fold evidence for unassigned clusters
    un_cl = set(c.cluster[c.status == "unassigned"])
    cf = pd.read_parquet(W / "s3_cathfold/cath_fold.parquet")
    anysym = cf.groupby("cluster").any_symmetric.any()
    h3 = pd.read_parquet(W / "s3_cathfold/hits.parquet", columns=["cluster", "sf", "qtm", "ttm", "qcov", "tcov", "symmetric"])
    h3 = h3[h3.cluster.isin(un_cl)]
    h3["best_tm"] = np.where(h3.qcov >= h3.tcov, h3.qtm, h3.ttm)
    b3 = h3.sort_values("best_tm", ascending=False).drop_duplicates("cluster").set_index("cluster")
    c["fold_hit"] = c.cluster.isin(anysym.index); c["fold_any_symmetric"] = c.cluster.map(anysym).fillna(False).astype(bool)
    c["fold_best_sf"] = c.cluster.map(b3.sf); c["fold_best_qcov"] = c.cluster.map(b3.qcov); c["fold_best_tcov"] = c.cluster.map(b3.tcov)
    log(f"step-3 fold hits read for {len(b3):,} unassigned clusters")
    # ECOD agreement with the TED boundary (unassigned clusters searched in step 6)
    rp = pd.read_parquet(W / "s3_cathfold/reps.parquet"); eu = np.load(W / "s6_annotate/struct_ecod_units.npy")
    searched = set(rp.cluster[rp.unit.isin(eu)]) & un_cl
    e = pd.read_parquet(W / "s6_annotate/struct_ecod.parquet", columns=["cluster", "qtm", "ttm", "qcov", "tcov"])
    esym = set(e.cluster[(e.qcov >= CV) & (e.tcov >= CV) & (np.maximum(e.qtm, e.ttm) >= TM)])
    c["ecod_symmetric"] = pd.array([(cl in esym) if cl in searched else pd.NA for cl in c.cluster], dtype="boolean")
    # flags
    kr = c.status.isin(["known", "related"]); un = c.status == "unassigned"; sym = c.symmetric.astype("boolean").fillna(False).astype(bool)
    under = kr & (c.qcov < CV) & (c.tcov >= CV); over = kr & (c.qcov >= CV) & (c.tcov < CV)
    strad = un & (((c.n_tiles >= 2) & (c.tiled_qcov >= CV)) |
                  ((c.n_tiles == 1) & c.top_tile_qcov.between(PART_LO, CV, inclusive="left") &
                   c.top_tile_tcov.between(PART_LO, CV, inclusive="left") & (c.top_tile_evalue <= PART_E)))
    fold_asym = un & c.fold_hit & ~c.fold_any_symmetric
    rules = [("symmetric_known", (c.status == "known") & sym), ("underchop_tandem", under & (c.n_tiles >= 2) & (c.n_distinct_tile_sfs == 1)),
             ("underchop_hetero", under & (c.n_tiles >= 2) & (c.n_distinct_tile_sfs >= 2)), ("underchop_extension", under & (c.n_tiles <= 1)),
             ("overchop", over), ("straddling_mischop", strad), ("fold_only_asymmetric", fold_asym)]
    c["chop_flag"] = np.select([m.values for _, m in rules], [n for n, _ in rules], "clean_unflagged")
    c["fold_direction"] = np.where(c.chop_flag != "fold_only_asymmetric", None,
                                   np.where((c.fold_best_qcov >= CV) & (c.fold_best_tcov < CV), "fold_overchop",
                                            np.where((c.fold_best_tcov >= CV) & (c.fold_best_qcov < CV), "fold_underchop", "fold_partial")))
    # representative TED domain id
    dm = pd.read_parquet(W / "s6_annotate/domains.parquet", columns=["pos", "id"]).set_index("pos").id
    c["rep_domain"] = c.rep_pos.map(dm)
    c = c.reset_index(); c.to_parquet(O / "cluster_chopping.parquet")
    log("flags: " + json.dumps(c.chop_flag.value_counts().to_dict()))
    # summary by flag and tier
    rows = []
    for k in TIERS:
        s = c[c.s50 >= k]
        for f, d in s.groupby("chop_flag"):
            rows.append({"min_s50": k, "chop_flag": f, "clusters": len(d), "domains": int(d.domains.sum()),
                         "share_clusters": len(d) / len(s), "share_domains": d.domains.sum() / s.domains.sum(),
                         "ecod_symmetric": int(d.ecod_symmetric.fillna(False).sum()), "ecod_searched": int(d.ecod_symmetric.notna().sum()),
                         "near_miss": int(d.borderline_near_miss.sum())})
    sb = pd.DataFrame(rows); sb.to_csv(O / "summary_by_flag.tsv", sep="\t", index=False)
    # novel groups
    ga = pd.read_parquet(W / "s6_annotate/groups_annot.parquet"); ga = ga[ga.status.isin(["novel", "related"])].copy()
    ga["no_precedent"] = no_precedent(ga) & (ga.status == "novel")
    cu = c[c.status == "unassigned"].copy(); cu["group"] = cu.group.astype(int)
    cu["flagged"] = cu.chop_flag.isin(["straddling_mischop", "fold_only_asymmetric"])
    cu["strad"] = cu.chop_flag == "straddling_mischop"; cu["fasym"] = cu.chop_flag == "fold_only_asymmetric"
    cu["esym"] = cu.ecod_symmetric.fillna(False).astype(bool)
    cu["flagged_domains"] = cu.domains * cu.flagged; cu["straddling_domains"] = cu.domains * cu.strad
    agg = cu.groupby("group").agg(any_straddling=("strad", "any"), any_fold_asym=("fasym", "any"), any_near_miss=("borderline_near_miss", "any"),
                                  any_ecod_symmetric=("esym", "any"), flagged_domains=("flagged_domains", "sum"),
                                  straddling_domains=("straddling_domains", "sum"))
    ng = ga[["group", "status", "clusters", "s50", "domains", "novel_fold", "no_precedent"]].join(agg, on="group")
    ng["frac_domains_flagged"] = ng.flagged_domains / ng.domains; ng["frac_domains_straddling"] = ng.straddling_domains / ng.domains
    ng["mostly_straddling"] = ng.frac_domains_straddling >= 0.5
    ng.to_parquet(O / "novel_group_chopping.parquet")
    rows = []
    for k in TIERS:
        for what, s in [("novel", ng[(ng.status == "novel") & (ng.s50 >= k)]), ("no_precedent", ng[ng.no_precedent & (ng.s50 >= k)])]:
            rows.append({"min_s50": k, "set": what, "groups": len(s), "any_straddling": int(s.any_straddling.sum()),
                         "mostly_straddling": int(s.mostly_straddling.sum()), "any_fold_asym": int(s.any_fold_asym.sum()),
                         "any_near_miss": int(s.any_near_miss.sum()), "median_frac_domains_flagged": float(s.frac_domains_flagged.median()),
                         "domains": int(s.domains.sum()), "domains_flagged": int(s.flagged_domains.sum()),
                         "domains_straddling": int(s.straddling_domains.sum())})
    gs = pd.DataFrame(rows); gs.to_csv(O / "novel_group_summary.tsv", sep="\t", index=False)
    # top CATH superfamilies per failure mode (straddling: superfamily of the top tile)
    out = []
    for mode in MODES:
        d = c[c.chop_flag == mode].copy()
        d["sf_use"] = d.top_tile_sf if mode == "straddling_mischop" else d.sf
        qc_, tc_ = ("top_tile_qcov", "top_tile_tcov") if mode == "straddling_mischop" else ("qcov", "tcov")
        for sf, s in d.groupby("sf_use"):
            ex = s.sort_values("s50", ascending=False).iloc[0]
            out.append({"mode": mode, "sf": sf, "clusters": len(s), "domains": int(s.domains.sum()), "s50": int(s.s50.sum()),
                        "median_qcov": float(s[qc_].median()), "median_tcov": float(s[tc_].median()),
                        "dominant_tpos": s.top_tile_tpos.mode().iloc[0] if s.top_tile_tpos.notna().any() else None,
                        "median_tiles": float(s.n_tiles.median()), "example_cluster": ex["name"], "example_domain": ex.rep_domain})
    top = pd.DataFrame(out).sort_values(["mode", "domains"], ascending=[True, False]).groupby("mode").head(100)
    top.to_csv(O / "top_chopping_sfs.tsv", sep="\t", index=False)
    print(sb.to_string(index=False)); print(gs.to_string(index=False), flush=True)
    log("DONE")


if __name__ == "__main__":
    main()
