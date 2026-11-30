"""Number macros for the v9 manuscript (Figs. 1c, 5, 6, Supplementary Figs. 12-13 and the novel-superfamily Methods).

Writes _contrasted-manuscript/resources/generated/natcomms_v9_stats.tex (prefix \\Nn..., one \\newcommand per number) and the bodies of the
v9 supplementary tables (natcomms_v9_table_*_body.tex). Every value is read from the outputs of the novel-superfamily run (robin,
nsf_pipeline_2026-11-19), copied to outputs/natcomms_v9/:
  fig_data.json            step counts (report, s2-s6), annotation and coverage by tier, and fig_data["paper"] (03_paper_numbers.py):
                           universe partition, pool buckets, Pfam darkness, superkingdoms, exemplars
  universe_partition.tsv   the 296.1 M TED domains: TED v1.1 label -> outcome (paper_data.py)
  pool_outcomes.tsv        the 32.5 M pool by outcome, inside / outside the TED v1.1 unclassified set
  ted_sf_agreement.tsv     pool domains with a TED v1.1 superfamily: agreement with the profile assignment
  purity.json              merge rule applied unchanged to the known clusters (qc_purity.py)
  sf_equivalents.tsv       superfamily-equivalents calibrated on the known clusters (sf_equivalents.py)
  supplement/data/compare.tsv                 clustering threshold 0.30 against the 0.35 control (sens_compare.py)
  supplement/data/novel_group_chopping.parquet chopping audit of the novel groups (s6_chopping_audit.py)
  supplement/data/summary_by_flag.tsv         chopping flags of all step-4 clusters
  aln/exemplar_alignments.json, renders/render_meta.json, exemplars_v4.json   Fig. 6e exemplars
A few run constants that the outputs do not hold (sizes of the S50 and unit sets, TEDLH library size, structure-library sizes) come from
the run record analysis/natcomms_v9/supplement/protocol_as_run.md and are marked RUN below.

    uv run --frozen --no-sync python analysis/natcomms_v9/04_stats_macros.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
V9 = ROOT / "outputs/natcomms_v9"
GEN = ROOT / "_contrasted-manuscript/resources/generated"
OUT = GEN / "natcomms_v9_stats.tex"

M: dict[str, str] = {}


def n(x) -> str:
    """Integer with LaTeX thousands separators (5{,}751)."""
    return f"{int(round(x)):,}".replace(",", "{,}")


def mil(x, nd=1) -> str:
    return f"{x / 1e6:.{nd}f}"


def pct(x, nd=1) -> str:
    return f"{100 * x:.{nd}f}"


def put(name: str, value: str) -> None:
    assert name.startswith("Nn") and name.isalpha(), name
    assert name not in M, name
    M[name] = value


fd = json.loads((V9 / "fig_data.json").read_text())
P = fd["paper"]
U = P["universe"]

# ------------------------------------------------------------------ universe (Fig. 1c, Fig. 5a)
total, sf, uni = U["total"], U["ted_v11_superfamily"], U["unclassified"]
assert total == sf + uni
src, aft, bk = U["by_source"], U["after"], U["pool_buckets"]
part = pd.read_csv(V9 / "universe_partition.tsv", sep="\t").set_index("item")
put("NnTotal", n(total)); put("NnTotalM", mil(total))
put("NnTedSf", n(sf)); put("NnTedSfM", mil(sf)); put("NnTedSfPct", pct(sf / total))
put("NnUnclass", n(uni)); put("NnUnclassM", mil(uni)); put("NnUnclassPct", pct(uni / total))
put("NnFoldseekTM", mil(src["Foldseek topology"])); put("NnFoldclassTM", mil(src["Foldclass topology"]))
put("NnFoldOnlyM", mil(src["Foldseek topology"] + src["Foldclass topology"])); put("NnNoLabelM", mil(src["No label"]))
put("NnNoLabelPct", pct(src["No label"] / uni))
for key, name in (("ContrasTED superfamily", "Contrasted"), ("Foldseek superfamily", "FoldseekSf"),
                  ("Discovery pool (in unclassified)", "PoolUnclass"), ("Short, fold label only or failed quality", "Rest")):
    put(f"Nn{name}", n(aft[key])); put(f"Nn{name}M", mil(aft[key])); put(f"Nn{name}Pct", pct(aft[key] / uni))
for key, name in (("after: Short", "Short"), ("after: Fold label only", "FoldLabel"), ("after: Failed quality filters", "FailQual")):
    d = int(part.loc[key, "domains"]); put(f"Nn{name}M", mil(d)); put(f"Nn{name}Pct", pct(d / uni))
for key, name in (("Known or related (profile)", "KnownRel"), ("Novel, structural precedent", "Prec"),
                  ("Novel, no structural precedent", "NoPrec"), ("Small family or membrane-like", "SmallMem")):
    put(f"Nn{name}M", mil(bk[key])); put(f"Nn{name}Pct", pct(bk[key] / uni))
assert sum(bk.values()) == aft["Discovery pool (in unclassified)"]
assert aft["Short, fold label only or failed quality"] == sum(int(part.loc[k, "domains"]) for k in ("after: Short", "after: Fold label only", "after: Failed quality filters"))

# the pool (32.5 M) and its 3.3 M domains with a TED v1.1 superfamily
pool, pool_sf = U["pool_total"], U["pool_with_ted_v11_superfamily"]
assert pool == pool_sf + aft["Discovery pool (in unclassified)"]
put("NnPool", n(pool)); put("NnPoolM", mil(pool)); put("NnPoolTedSfM", mil(pool_sf)); put("NnPoolTedSf", n(pool_sf))
po = pd.read_csv(V9 / "pool_outcomes.tsv", sep="\t")
out_sf = po[~po.in_universe].set_index("cat").domains
assert int(out_sf.sum()) == pool_sf
ag = pd.read_csv(V9 / "ted_sf_agreement.tsv", sep="\t").set_index("cat")
put("NnPoolTedSfKnownPct", pct(out_sf["known"] / pool_sf, 0))
put("NnPoolTedSfSameSfPct", pct(ag.loc["known", "same_sf"])); put("NnPoolTedSfSameTPct", pct(ag.loc["known", "same_topology"]))

# HomCheck topology-only domains left out of the pool, and TED v1.1 fold-labelled domains in it (nsf_pipeline code/tseed_precedent.py, post hoc)
ts = json.loads((V9 / "tseed_precedent.json").read_text())
assert ts["pass_unclassified_not_short"] == int(part.loc["after: Fold label only", "domains"])  # the census row is exactly these T-seeds
put("NnTseedPassM", mil(ts["tseeds_pass_filters"], 2)); put("NnTseedPassPoolPct", pct(ts["tseeds_pass_filters"] / pool))
put("NnTseedCoveredPct", pct(ts["precedent_rule_all"]["pct_covered"] / 100)); put("NnTseedFoldPct", pct(ts["precedent_rule_all"]["pct_fold_match"] / 100))
put("NnPoolTedTopoM", mil(ts["pool_ted_topology"]["foldseek"] + ts["pool_ted_topology"]["foldclass"]))
assert ts["pool_ted_topology"]["foldseek"] + ts["pool_ted_topology"]["foldclass"] == sum(
    int(v) for k, v in pd.read_csv(V9 / "sankey_crosstab.tsv", sep="\t", index_col=0).loc[["Foldseek topology", "Foldclass topology"]].sum().items()
    if k.startswith("pool:"))

# ------------------------------------------------------------------ discovery protocol (Fig. 6a; Supplementary Fig. 12)
RUN = {"s50_clusters_m": "10.3", "units": 7_021_343, "tedlh_hmms": 934_186, "ecod_f40": 456_394, "pdb_chains": 324_204, "cath4": 386}
put("NnSFiftyClustersM", RUN["s50_clusters_m"]); put("NnUnits", n(RUN["units"])); put("NnUnitsM", mil(RUN["units"], 2))
put("NnTedlhHmms", n(RUN["tedlh_hmms"])); put("NnEcodEntries", n(RUN["ecod_f40"])); put("NnPdbEntries", n(RUN["pdb_chains"]))
put("NnCathFourEntries", n(RUN["cath4"]))
put("NnFoldPairsM", f"{fd['s1']['unique_fold_pairs'] / 1e6:.0f}")
s2 = fd["s2"]["0.35"]
put("NnMergeClusters", n(s2["clusters"])); put("NnMergeClustersM", mil(s2["clusters"], 2))
put("NnLargestClusterPct", pct(s2["largest_frac_pool"]))
t2 = s2["tiers_by_s50"]["2"]
put("NnClusters", n(t2["clusters"])); put("NnClustersDomainsM", mil(t2["domains"]))
put("NnStepThreeReps", n(fd["s3"]["representatives"]))
put("NnNoCathFoldClusters", n(fd["s3"]["candidate_novel_folds"]))
c4 = fd["s4c"]
nclu = t2["clusters"]
assert c4["known"] + c4["related"] + c4["unassigned"] + c4["no_hmm"] == nclu
put("NnKnownClusters", n(c4["known"])); put("NnKnownClustersPct", pct(c4["known"] / nclu))
put("NnRelatedClusters", n(c4["related"])); put("NnRelatedClustersPct", pct(c4["related"] / nclu, 0))
put("NnUnassignedClusters", n(c4["unassigned"])); put("NnUnassignedClustersPct", pct(c4["unassigned"] / nclu))
put("NnNoHmm", n(c4["no_hmm"]))
d4 = fd["s4d"]
put("NnMergeLinks", n(d4["merge_links_reciprocal"])); put("NnGroups", n(d4["groups"]))
put("NnNovelGroups", n(d4["novel_groups"])); put("NnRelatedGroups", n(d4["related_groups"]))
put("NnLargestGroupClusters", n(d4["largest_group_clusters"]))
rep = {r["min_s50"]: r for r in fd["report"]}
an = {(r["min_s50"], r["set"]): r for r in fd["annot"]}
cov = {(r["min_s50"], r["fold"]): r for r in fd["coverage"]}
words = {2: "Two", 5: "Five", 10: "Ten", 20: "Twenty"}
for t, w in words.items():
    r, a = rep[t], an[(t, "novel_groups")]
    assert int(a["structural_precedent"] + a["no_precedent"] + a["membrane_only"]) == r["novel_superfamilies"]
    put(f"NnNovel{w}", n(r["novel_superfamilies"])); put(f"NnNovelFold{w}", n(r["novel_fold"])); put(f"NnCathFold{w}", n(r["novel_known_fold"]))
    put(f"NnNovelDomains{w}M", mil(r["novel_domains"]))
    put(f"NnPrec{w}", n(a["structural_precedent"])); put(f"NnPrec{w}Pct", pct(a["structural_precedent"] / r["novel_superfamilies"], 0))
    put(f"NnMem{w}", n(a["membrane_only"]))
    put(f"NnNoPrec{w}", n(a["no_precedent"])); put(f"NnNoPrec{w}Pct", pct(a["no_precedent"] / r["novel_superfamilies"]))
    put(f"NnNoPrecNovelFold{w}", n(a["no_precedent_novel_fold"]))
    put(f"NnNoPrecCathFold{w}", n(a["no_precedent"] - a["no_precedent_novel_fold"]))
    c = cov[(t, "all")]
    put(f"NnEcodCov{w}Pct", pct(c["ecod_covered"], 0)); put(f"NnPdbCov{w}Pct", pct(c["pdb_covered"], 0))
    put(f"NnTednfCov{w}Pct", pct(c["tednf_covered"], 0)); put(f"NnCathFourCov{w}Pct", pct(c["cath4_covered"], 0))
    put(f"NnTmLike{w}Pct", pct(c["tm_like"], 0))
# no precedent within CATH-fold and novel-fold groups (Fig. 6c)
for fold, name in (("known_fold", "CathFold"), ("novel_fold", "NovelFold")):
    c = cov[(20, fold)]
    put(f"NnNoPrecIn{name}TwentyPct", pct(c["no_precedent"], 0)); put(f"NnEcodIn{name}TwentyPct", pct(c["ecod_covered"], 0))
    put(f"NnPdbIn{name}TwentyPct", pct(c["pdb_covered"], 0))
put("NnSFiftyRepsInUniprotPct", pct(fd["s6"]["in_uniprot"], 0))
lg = fd["largest_novel"][0]
put("NnLargestNovelDomains", n(lg["domains"])); put("NnLargestNovelEcodTm", f"{lg['ecod_tm']:.2f}")

# ------------------------------------------------------------------ calibration and audits (Fig. 6d; Supplementary Fig. 13)
pu = json.loads((V9 / "purity.json").read_text())
rc = pu["reciprocal"]
put("NnPurityLinks", n(rc["links"]))
put("NnLinkPrecSf", pct(rc["link_precision_sf"])); put("NnLinkPrecLenient", pct(rc["link_precision_sf_lenient"]))
put("NnLinkPrecT", pct(rc["link_precision_topology"])); put("NnLinkPrecA", pct(rc["link_precision_architecture"]))
put("NnLinkPrecOneWaySf", pct(pu["oneway"]["link_precision_sf"]))
put("NnKnownGroupPurity", pct(rc["purity"]["20"]["purity_domains"], 0))
put("NnSfOneGroupPct", pct(rc["splitting_after_merge"]["sf_in_one_group"], 0))
eq = pd.read_csv(V9 / "sf_equivalents.tsv", sep="\t").set_index(["min_s50", "set"])
for t, w in ((20, "Twenty"), (5, "Five")):
    e = eq.loc[(t, "no_precedent")]
    put(f"NnSfEq{w}", n(e.size_matched)); put(f"NnSfEq{w}Lo", n(e.size_matched_lo)); put(f"NnSfEq{w}Hi", n(e.size_matched_hi))
    put(f"NnSfEq{w}All", n(e["global"])); put(f"NnSfEq{w}Upper", n(e.no_giants))
    put(f"NnSfPerGroup{w}", f"{e.size_matched / e.groups:.2f}")
    e2 = eq.loc[(t, "novel")]
    put(f"NnSfEqNovel{w}", n(e2.size_matched))
put("NnKnownSfsTwenty", n(eq.loc[(20, "no_precedent")].known_sf)); put("NnKnownGroupsTwenty", n(eq.loc[(20, "no_precedent")].known_groups))
cmp = pd.read_csv(V9 / "supplement/data/compare.tsv", sep="\t")
ctl, alt = cmp[cmp.run == "t0.35_s5"].set_index("min_s50"), cmp[cmp.run == "t0.3_s5"].set_index("min_s50")
chg = {k: [100 * (alt.loc[t, k] / ctl.loc[t, k] - 1) for t in (5, 10, 20)] for k in ("novel_superfamilies", "no_precedent", "novel_fold", "known")}
put("NnSensNovelLo", f"{min(-x for x in chg['novel_superfamilies']):.0f}"); put("NnSensNovelHi", f"{max(-x for x in chg['novel_superfamilies']):.0f}")
put("NnSensNoPrecLo", f"{min(-x for x in chg['no_precedent']):.0f}"); put("NnSensNoPrecHi", f"{max(-x for x in chg['no_precedent']):.0f}")
put("NnSensNoPrecTwentyAlt", n(alt.loc[20, "no_precedent"])); put("NnSensNoPrecTwentyCtl", n(ctl.loc[20, "no_precedent"]))
ch = pd.read_parquet(V9 / "supplement/data/novel_group_chopping.parquet")
g = ch[(ch.status == "novel") & ch.no_precedent & (ch.s50 >= 20)]
assert len(g) == rep[20]["novel_superfamilies"] - an[(20, "novel_groups")]["structural_precedent"] - an[(20, "novel_groups")]["membrane_only"]
sn = ~g.any_straddling & ~g.any_near_miss
put("NnChopStraddle", n(g.any_straddling.sum())); put("NnChopNearMiss", n(g.any_near_miss.sum()))
put("NnChopFoldInside", n(g.any_fold_asym.sum())); put("NnChopCleanSN", n(sn.sum()))
put("NnChopClean", n((sn & ~g.any_fold_asym).sum())); put("NnChopCleanNovelFold", n((sn & ~g.any_fold_asym & g.novel_fold).sum()))
assert int((g.any_fold_asym & g.novel_fold).sum()) == 0          # a CATH fold inside a larger domain implies a CATH fold match

# ------------------------------------------------------------------ darkness and taxonomy (Fig. 6c; Results)
pf = P["pfam"]
put("NnPfamDomAllPct", pct(pf["all_ge20"]["pfam_dominant"], 0))
# unrounded shares from the coverage table (fig_data["paper"] rounds to four decimals, which turns 0.15851 into 15.8)
assert abs(cov[(20, "known_fold")]["pfam_dominant"] - pf["cath_fold_ge20"]["pfam_dominant"]) < 1e-4
put("NnPfamDomCathFoldPct", pct(cov[(20, "known_fold")]["pfam_dominant"])); put("NnPfamDomNovelFoldPct", pct(cov[(20, "novel_fold")]["pfam_dominant"]))
put("NnPfamDomNoPrecPct", pct(pf["no_precedent_ge20"]["pfam_dominant"])); put("NnNoPfamNoPrecPct", pct(pf["no_precedent_ge20"]["no_pfam_any"]))
put("NnNoPfamNoPrecRoundPct", pct(pf["no_precedent_ge20"]["no_pfam_any"], 0))
put("NnNoPfamAllPct", pct(pf["all_ge20"]["no_pfam_any"], 0))
put("NnNoPrecUniprotGroups", n(pf["no_precedent_ge20"]["groups_in_uniprot_ge2"]))
kg = P["kingdoms"]
k0 = kg["no_precedent_ge20"]
put("NnNoPrecBactPct", pct(k0["majority"]["Bacteria"])); put("NnNoPrecEukPct", pct(k0["majority"]["Eukaryota"]))
put("NnNoPrecArchPct", pct(k0["majority"]["Archaea"]))
put("NnNoPrecMultiKingPct", pct(k0["ge2_superkingdoms_5pct"])); put("NnNoPrecMultiKingN", n(k0["ge2_superkingdoms_5pct_n"]))
put("NnNoPrecAllThreeN", n(k0["all3_superkingdoms_5pct_n"]))
put("NnNovelMultiKingPct", pct(kg["novel_ge20"]["ge2_superkingdoms_5pct"]))

# ------------------------------------------------------------------ exemplars (Fig. 6e)
ex = {x["group"]: x for x in json.loads((V9 / "exemplars_v4.json").read_text())}
aln = json.loads((V9 / "aln/exemplar_alignments.json").read_text())
meta = json.loads((V9 / "renders/render_meta.json").read_text())
cand = pd.read_csv(V9 / "supplement/table_exemplar_candidates.tsv", sep="\t")
put("NnExRuleGroups", n((cand.c2_s50 >= 5).sum()))
for g_, w in ((1311, "One"), (1783, "Two"), (7924, "Three")):
    x, a, m = ex[g_], aln[str(g_)], meta[f"G{g_}"]
    c1, c2 = m["ref_cluster"], m["query_cluster"]
    hp = max(h["prob"] for h in x["hh_pairs"] if {h["query"], h["target"]} == {c1, c2})
    pe = P["exemplars"][str(g_)]
    put(f"NnEx{w}SFifty", n(pe["s50"])); put(f"NnEx{w}Domains", n(pe["domains"])); put(f"NnEx{w}Clusters", n(pe["clusters"]))
    put(f"NnEx{w}Len", f"{pe['median_nres']:.0f}"); put(f"NnEx{w}Plddt", f"{pe['median_plddt']:.0f}")
    put(f"NnEx{w}Tm", f"{a['tm_query']:.2f}"); put(f"NnEx{w}Hh", f"{hp:.1f}")
    put(f"NnEx{w}AaId", pct(a["aa_id"])); put(f"NnEx{w}DiId", pct(a["di3_id"]))
    cl = {r["name"]: r for r in pe["clusters_top2"]}
    put(f"NnEx{w}RefSFifty", n(cl[c1]["s50"])); put(f"NnEx{w}QuerySFifty", n(cl[c2]["s50"]))
    for k, v in x["kingdom_shares"].items():
        if v >= 0.05:
            put(f"NnEx{w}{k[:3]}Pct", pct(v, 0))
    if x["top_pfam"] and x["top_pfam_share"] >= 0.5:
        put(f"NnEx{w}PfamPct", pct(x["top_pfam_share"], 0))

# ------------------------------------------------------------------ rounded forms for the Abstract and Introduction
put("NnTotalMRound", f"{total / 1e6:.0f}"); put("NnUnclassMRound", f"{uni / 1e6:.0f}")
put("NnPfamDomCathFoldRoundPct", pct(cov[(20, "known_fold")]["pfam_dominant"], 0)); put("NnPfamDomNovelFoldRoundPct", pct(cov[(20, "novel_fold")]["pfam_dominant"], 0))
put("NnGroupsPerSfEq", f"{an[(20, 'novel_groups')]['no_precedent'] / eq.loc[(20, 'no_precedent')].size_matched:.0f}")
put("NnStructQueries", n(fd["s6"]["struct_queries"]["ecod"]))

# ------------------------------------------------------------------ write
lines = ["% Generated by analysis/natcomms_v9/04_stats_macros.py from outputs/natcomms_v9; do not edit."]
lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(M.items())]
OUT.write_text("\n".join(lines) + "\n")
print(f"wrote {OUT} ({len(M)} macros)")
