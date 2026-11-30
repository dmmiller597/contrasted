#!/usr/bin/env python3
"""Number macros for the 2026-11-10 Nature Communications revision (prefix ``Vf``).

Macros and supplementary table bodies are generated from local sources. The benchmark and
TED-scale validation numbers that earlier drafts carried as literals are sourced
here from the same files that feed Fig. 2, Fig. 3 and the supplementary tables,
together with the exploratory analyses E1-E6 and E8 (analysis/natcomms_v4).

    uv run --frozen --no-sync python analysis/tables/natcomms_v4_macros.py          # write
    uv run --frozen --no-sync python analysis/tables/natcomms_v4_macros.py --check  # compare with the file on disk

Macro names contain letters only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "_contrasted-manuscript/resources/generated/natcomms_v4_stats.tex"
O = ROOT / "outputs"
FIG2 = O / "natcomms_v2/fig2"
NCF = O / "natcomms_figures_2026-10-29"
WSB = NCF / "ws_b_ted_precision"
V4 = O / "natcomms_v4"
EXAMPLES = (  # Fig. 3e: rule picks for classes 1 and 2; class 3 uses the second-ranked row (see e6 notes)
    "AF-A0A4S1XGC7-F1-model_v4_TED02",
    "AF-A0A5C4NKY6-F1-model_v4_TED01",
    "AF-A0A1I5KKH6-F1-model_v4_TED01",
)

MACROS: dict[str, tuple[str, str]] = {}


def add(section: str, **kv: str) -> None:
    for name, value in kv.items():
        if not name.isalpha():
            raise ValueError(f"macro name must be letters only: {name}")
        if name in MACROS:
            raise ValueError(f"duplicate macro: {name}")
        MACROS[name] = (str(value), section)


def pct(x: float, nd: int = 1) -> str:
    return f"{100 * x:.{nd}f}"


def num(x: float, nd: int = 1) -> str:
    return f"{x:.{nd}f}"


def count(n: float) -> str:
    return f"{int(round(n)):,}".replace(",", "{,}")


def signed(x: float, nd: int = 1) -> str:
    return (r"\ensuremath{-}" if x < 0 else "+") + f"{abs(x):.{nd}f}"


def minus(x: float, nd: int = 1) -> str:
    return (r"\ensuremath{-}" if x < 0 else "") + f"{abs(x):.{nd}f}"


def clopper(k: int, n: int) -> tuple[float, float]:
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return lo, hi


def tsv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t")


# ---------------------------------------------------------------- benchmark
def benchmark() -> None:
    sec = "S20 benchmark. Sources: outputs/natcomms_v2/fig2/nc2_fig2{a,b}_source.tsv, outputs/cath_s20/table1/table1.tsv"
    a = tsv(FIG2 / "nc2_fig2a_source.tsv").set_index("key")
    b = tsv(FIG2 / "nc2_fig2b_source.tsv")
    q1 = b[b.quartile == "Q1"].set_index("key")
    n_all = int(b[(b.key == "ccl_ted") & (b.quartile == "all")].n.item())
    add(
        sec,
        VfTestN=count(n_all),
        VfAccFrozenAa=num(a.loc["frozen_aa", "all"]),
        VfAccFrozen=num(a.loc["frozen_concat", "all"]),
        VfAccCathe=num(a.loc["cathe2", "all"]),
        VfAccFoldseek=num(a.loc["foldseek", "all"]),
        VfAccFoldseekSens=num(a.loc["foldseek_sens", "all"]),
        VfAccCathOnly=num(a.loc["ccl", "all"]),
        VfAccAaTed=num(a.loc["ccl_ted_aa", "all"]),
        VfAccFull=num(a.loc["ccl_ted", "all"]),
        VfAccFullLo=num(a.loc["ccl_ted", "all_lo"]),
        VfAccFullHi=num(a.loc["ccl_ted", "all_hi"]),
        VfSparseN=count(q1.loc["ccl_ted", "n"]),
        VfSparseRange=str(q1.loc["ccl_ted", "range"]).replace("-", "--"),
        VfSparseFrozen=num(q1.loc["frozen_concat", "acc"]),
        VfSparseCathe=num(q1.loc["cathe2", "acc"]),
        VfSparseFoldseek=num(q1.loc["foldseek", "acc"]),
        VfSparseCathOnly=num(q1.loc["ccl", "acc"]),
        VfSparseFull=num(q1.loc["ccl_ted", "acc"]),
    )
    t = tsv(O / "cath_s20/table1/table1.tsv")
    one = lambda m: t[(t.method == m) & t.retrieval.isin(["1-NN", "profile"])].acc_H.item()  # noqa: E731
    add(sec, VfAccHh=pct(one("TEDLH")), VfAccFoldclass=pct(one("Foldclass")), VfAccProgres=pct(one("Progres")))


# ------------------------------------------------- homologues versus analogues
def homology() -> None:
    sec = ("Homologue-analogue separation. Sources: "
           "outputs/natcomms_figures_2026-10-29/ws_a_homology_evidence/a1_summary.json (tm_bins_test) and "
           "a1_pairs_with_distances.tsv.gz (Foldseek bit-score AUC, same code as a1_analysis)")
    # review.md m9 (2026-11-16): read the current A1 summary instead of the stale natcomms_v2 Fig. 2d source.
    s = json.loads((NCF / "ws_a_homology_evidence/a1_summary.json").read_text())
    r = pd.Series(next(b for b in s["tm_bins_test"] if b["bin"] == "[0.5, 0.6)"))
    lo, hi = r.auc_d_trained_ci
    sys.path.insert(0, str(ROOT / "reproduce/_compat/analysis/natcomms_figures/ws_a_homology_evidence"))
    import a1_analysis as a1  # noqa: E402

    p = pd.read_csv(NCF / "ws_a_homology_evidence/a1_pairs_with_distances.tsv.gz", sep="\t")
    t = p[(p.split == "test") & (p.max_tm >= 0.5) & (p.max_tm < 0.6)]
    both = t.groupby("query")["homologous"].agg(lambda h: 0 < h.sum() < len(h))
    t = t[t["query"].map(both)]
    terms = a1.auc_terms(t, t["log_bits"].to_numpy())
    fs_lo, fs_hi = a1.topology_bootstrap(t, terms, lambda k: terms[1][k].sum() / terms[2][k].sum())
    fs_auc = terms[1].sum() / terms[2].sum()
    gain = s["delta_auc: structure + frozen distance - structure"]["value"]
    add(
        sec,
        VfHaQueries=count(s["n_test_queries"]),
        VfHaTopologies=count(s["n_test_topologies"]),
        VfHaPairs=count(s["n_test_pairs"]),
        VfHaAuc=num(r.auc_d_trained, 2),
        VfHaAucLo=num(lo, 2),
        VfHaAucHi=num(hi, 2),
        VfHaAucTm=num(r.auc_max_tm, 2),
        VfHaAucFrozen=num(r.auc_d_frozen, 2),
        VfHaAucFs=num(fs_auc, 2),
        VfHaAucFsLo=num(fs_lo, 2),
        VfHaAucFsHi=num(fs_hi, 2),
        VfHaLogitBase=num(s["auc_test"]["structure"], 3),
        VfHaLogitTrained=num(s["auc_test"]["structure + trained distance"], 3),
        VfHaLogitFrozenGain=signed(gain, 3),
    )


# ------------------------------------------------------------- calibration
def calibration() -> None:
    sec = ("Assignment rule and rejection. Sources: outputs/cath_s20/homcheck_rule/summary.json, "
           "ws_h_submission/h2/h2_comparisons.tsv, ws_i_review2/i3/i3_points.tsv")
    k = json.loads((O / "cath_s20/homcheck_rule/summary.json").read_text())["cohorts"]["known_remote"]["at_rule"]
    c_lo, c_hi = clopper(k["accepted"], k["n"])
    p_lo, p_hi = clopper(k["correct"], k["accepted"])
    add(
        sec,
        VfRuleN=count(k["n"]),
        VfRuleCov=pct(k["coverage"]), VfRuleCovLo=pct(c_lo), VfRuleCovHi=pct(c_hi),
        VfRulePrec=pct(k["precision"]), VfRulePrecLo=pct(p_lo), VfRulePrecHi=pct(p_hi),
    )
    h = tsv(NCF / "ws_h_submission/h2/h2_comparisons.tsv")
    h = h[(h.implementation == "deployed") & (h.s_ref == 0.5) & (h.comparison == "matched recall")].set_index("head")
    for head, tag in (("H50", "H"), ("F50", "F")):
        r = h.loc[head]
        add(sec, **{
            f"VfRej{tag}Fs": pct(r.foldseek_withheld_rate),
            f"VfRej{tag}Co": pct(r.contrasted_withheld_rate),
            f"VfRej{tag}Diff": minus(100 * r.difference),
            f"VfRej{tag}DiffLo": minus(100 * r.difference_ci_low),
            f"VfRej{tag}DiffHi": minus(100 * r.difference_ci_high),
        })
    add(sec, VfRejFsRecall=pct(h.loc["H50"].foldseek_known_recall))
    p = tsv(NCF / "ws_i_review2/i3/i3_points.tsv")
    r = p[(p["head"] == "F50") & p.setting.str.contains("production recall") & (p.arm == "contrasted")].iloc[0]
    add(sec, VfRejFProd=pct(r.withheld_rate), VfRejFProdLo=pct(r.withheld_sf_boot_low),
        VfRejFProdHi=pct(r.withheld_sf_boot_high))


# ------------------------------------------------- evidence classes (E8)
def evidence_classes() -> None:
    sec = "Benchmark evidence classes (E8). Source: outputs/natcomms_v4/e8_benchmark_evidence_classes/*.tsv"
    d = V4 / "e8_benchmark_evidence_classes"
    e = tsv(d / "e8_evidence_classes.tsv")
    e = e[e.subset == "all"].set_index(["group", "quantity"])
    c = tsv(d / "e8_complementarity.tsv")
    c = c[c.subset == "all"].set_index("quantity")
    a = tsv(d / "e8_anatomy_contrasted_only_correct.tsv")
    a = a[(a.subset == "all") & (a.group == "level1")]
    cat = lambda prefix: a[a.category.str.startswith(prefix)].iloc[0]  # noqa: E731
    co = e.loc[("contrasted_only_all", "precision_contrasted_label")]
    fs = e.loc[("foldseek_only", "precision_foldseek_label")]
    ag = e.loc[("agreed", "precision_contrasted_label")]
    only_co = c.loc["only ContrasTED correct"]
    only_fs = c.loc["only Foldseek correct"]
    same_sf = int(cat("2 ").k + cat("3 ").k)
    other_sf = int(cat("4 ").k + cat("5 ").k)
    add(
        sec,
        VfEvN=count(e.loc[("agreed", "share_of_queries")].n),
        VfEvAgreedPct=pct(e.loc[("agreed", "share_of_queries")].value),
        VfEvAgreedPrec=pct(ag.value),
        VfEvCoPct=pct(e.loc[("contrasted_only_all", "share_of_queries")].value),
        VfEvCoPrec=pct(co.value), VfEvCoPrecLo=pct(co.boot_lo), VfEvCoPrecHi=pct(co.boot_hi),
        VfEvFsPct=pct(e.loc[("foldseek_only", "share_of_queries")].value),
        VfEvFsPrec=pct(fs.value), VfEvFsPrecLo=pct(fs.boot_lo), VfEvFsPrecHi=pct(fs.boot_hi),
        VfEvCoRecall=pct(c.loc["recall ContrasTED alone (correct call / queries)"].value),
        VfEvFsRecall=pct(c.loc["recall Foldseek alone (correct call / queries)"].value),
        VfEvUnionRecall=pct(c.loc["union recall (at least one method makes a correct call)"].value),
        VfEvOnlyCo=count(only_co.k), VfEvOnlyCoPct=pct(only_co.value),
        VfEvOnlyFs=count(only_fs.k), VfEvOnlyFsPct=pct(only_fs.value),
        VfEvCoSameSfPct=pct(same_sf / only_co.k),
        VfEvCoOtherSfPct=pct(other_sf / only_co.k),
        VfEvCoNoHitPct=pct(cat("1 ").k / only_co.k),
    )


# ---------------------------------------------------------- Gene3D at TED scale
def gene3d() -> None:
    sec = ("Gene3D agreement of HomCheck classes. Sources: ws_b_ted_precision/tables/"
           "{agreement,subclasses,differences}.tsv, data/sample.tsv")
    t = WSB / "tables"
    a = tsv(t / "agreement.tsv")
    a = a[(a.rule == "primary") & (a.stratum == "all") & (a.restriction == "representable")
          & (a.unit == "protein") & (a.level == "H")].set_index(["class", "method"])
    co, fs = a.loc[("contrasted_only", "contrasted")], a.loc[("foldseek_only", "foldseek")]
    s = tsv(t / "subclasses.tsv")
    band = lambda b: s[(s["class"] == "contrasted_only") & (s.subclass == b)].iloc[0, 6]  # noqa: E731
    cols = list(s.columns)
    agree_col = cols[6]
    d = tsv(t / "differences.tsv")
    d = d[(d.rule == "primary") & (d.stratum == "all") & (d.restriction == "all_covered") & (d.unit == "protein")
          & (d.level == "H") & (d.a == "contrasted_only:contrasted") & (d.b == "foldseek_only:foldseek")].iloc[0]
    n_sample = sum(1 for _ in open(WSB / "data/sample.tsv")) - 1
    add(
        sec,
        VfGSample=count(n_sample),
        VfGCo=pct(co.agreement), VfGCoLo=pct(co.lo), VfGCoHi=pct(co.hi),
        VfGFs=pct(fs.agreement), VfGFsLo=pct(fs.lo), VfGFsHi=pct(fs.hi),
        VfGAgreed=pct(a.loc[("agreed", "both")].agreement),
        VfGChft=pct(a.loc[("contrasted_h_foldseek_t", "contrasted")].agreement),
        VfGBandNear=pct(band("distance_0.00_0.10")),
        VfGBandFar=pct(band("distance_0.20_0.25")),
        VfGAllDiff=minus(100 * d.a_minus_b), VfGAllDiffLo=minus(100 * d.lo), VfGAllDiffHi=minus(100 * d.hi),
    )
    assert agree_col == "agreement", cols


# ------------------------------------------- analogue discrimination (E1)
def analogue_discrimination() -> None:
    sec = "Superfamily choice within multi-superfamily topologies (E1). Source: outputs/natcomms_v4/e1_analogue_discrimination/*.tsv"
    d = V4 / "e1_analogue_discrimination"
    t = tsv(d / "t1_agreement_by_topology_size.tsv")
    t = t[t.cohort == "class=contrasted_only"].set_index("n_superfamilies_in_topology")
    multi, many, single, allr = t.loc[">=2 (multi-superfamily)"], t.loc[">=20"], t.loc["1"], t.loc["all"]
    u = tsv(d / "t2_upgrades_single_vs_multi.tsv")
    u = u[(u.cohort == "class=contrasted_only") & (u.v11_state == "T_fs+T_fc+none")].iloc[0]
    f = tsv(d / "t4_foldseek_rank1_vs_contrasted.tsv")
    f = f[f.denominator.str.startswith("D1") & (f.n_superfamilies_in_contrasted_topology == "all")].iloc[0]
    s = tsv(d / "t5e_tseed_foldseek_rank1_vs_contrasted_nn.tsv").iloc[0]
    add(
        sec,
        VfTopoN=count(allr.n_domains),
        VfTopoMultiN=count(multi.n_domains),
        VfTopoMultiAgree=pct(multi.contrasted_agree),
        VfTopoMultiAgreeLo=pct(multi.contrasted_lo), VfTopoMultiAgreeHi=pct(multi.contrasted_hi),
        VfTopoMultiBase=pct(multi.base1_largest_sf_agree),
        VfTopoManyN=count(many.n_domains),
        VfTopoManyAgree=pct(many.contrasted_agree),
        VfTopoManyBase=pct(many.base1_largest_sf_agree),
        VfTopoSingleAgree=pct(single.contrasted_agree),
        VfTopoUpgradeN=count(u.n_upgrade_domains),
        VfTopoUpgradeSinglePct=pct(u.share_topology_has_1_sf),
        VfTopoUpgradeManyPct=pct(u["share_topology_has_>=20_sf"]),
        VfChftN=count(f.n_domains),
        VfChftSameSfPct=pct(f.share_same_sf),
        VfChftFsAgree=pct(f.foldseek_rank1_agree),
        VfChftCoAgree=pct(f.contrasted_agree),
        VfTseedN=count(s.n_domains),
        VfTseedFsAgree=pct(s.foldseek_rank1_agree),
        VfTseedNnAgree=pct(s.contrasted_1nn_agree),
    )


# -------------------------------------------------- property-first partition (E2)
def property_partition() -> None:
    sec = "Property-first partition (E2). Source: outputs/natcomms_v4/e2_property_partition/summary.tsv"
    s = tsv(V4 / "e2_property_partition/summary.tsv").set_index("codes")
    tot = s.loc["all"]
    add(
        sec,
        VfWellM=num(tot.wf_domains / 1e6), VfWell=count(tot.wf_domains),
        VfWellPct=num(100 * tot.wf_domains / tot.all_domains),
        VfMidM=num(tot.mid_domains / 1e6),
        VfWellCoPct=num(s.loc["1"].wf_pct), VfWellCoM=num(s.loc["1"].wf_domains / 1e6, 2),
        VfWellFsPct=num(s.loc["2"].wf_pct),
        VfWellTopoPct=num(s.loc["3,4"].wf_pct),
        VfWellFilterPct=num(s.loc["10,11,12,22,23"].wf_pct),
        VfWellMatchPct=num(s.loc["20,21,24,25,26"].wf_pct), VfWellMatchM=num(s.loc["20,21,24,25,26"].wf_domains / 1e6),
        VfWellPdbPct=num(s.loc["20"].wf_pct),
        VfWellNovelPct=num(s.loc["27"].wf_pct, 2),
        VfSmallCoPct=num(s.loc["1"].small_pct),
        VfSmallTopoPct=num(s.loc["3,4"].small_pct),
        VfSmallFcPct=num(s.loc["4"].small_pct),
        VfSmallGlobPct=num(s.loc["10"].small_pct),
        VfSmallMatchPct=num(s.loc["20,21,24,25,26"].small_pct),
    )


# ------------------------------------------------ small domains as fragments (E3)
def fragments() -> None:
    sec = "Small unclassified domains inside longer Gene3D matches (E3). Source: outputs/natcomms_v4/e3_small_domain_fragments/*.tsv"
    d = V4 / "e3_small_domain_fragments"
    r = tsv(d / "rates_by_class_bin.tsv")
    r = r[(r["set"] == "all") & (r["bin"] == "<80")].set_index(["class", "metric"])
    p = tsv(d / "population_estimates.tsv")
    p = p[(p.definition == "A_none+foldclass_t") & (p["bin"] == "<80")].set_index(["metric", "quantity"])
    h = tsv(d / "host_fraction_occupied.tsv").set_index(["scope", "class"])
    host, ctrl = h.loc[("small<80_all", "focus_pooled")], h.loc[("small<80_all", "agreed")]
    n_focus = r.loc[("none", "covered")].denominator + r.loc[("foldclass_t", "covered")].denominator
    add(
        sec,
        VfFragN=count(n_focus),
        VfFragCtrlN=count(r.loc[("agreed", "covered")].denominator),
        VfFragCov=pct(p.loc[("covered", "pop_rate")].estimate),
        VfFragCovLo=pct(p.loc[("covered", "pop_rate")].ci_lo), VfFragCovHi=pct(p.loc[("covered", "pop_rate")].ci_hi),
        VfFragCovCtrl=pct(r.loc[("agreed", "covered")].rate),
        VfFragInsideNone=pct(r.loc[("none", "inside_longer_given_covered")].rate, 0),
        VfFragInsideFc=pct(r.loc[("foldclass_t", "inside_longer_given_covered")].rate, 0),
        VfFragInsideCtrl=pct(r.loc[("agreed", "inside_longer_given_covered")].rate, 0),
        VfFragAll=pct(p.loc[("inside_longer", "pop_rate")].estimate),
        VfFragAllLo=pct(p.loc[("inside_longer", "pop_rate")].ci_lo), VfFragAllHi=pct(p.loc[("inside_longer", "pop_rate")].ci_hi),
        VfFragAllCtrl=pct(r.loc[("agreed", "inside_longer")].rate),
        VfFragHostLen=count(host.host_len_median),
        VfFragHostPct=pct(host.host_frac_occupied_median, 0),
        VfFragHostCtrlPct=pct(ctrl.host_frac_occupied_median, 0),
    )


# ----------------------------------------------------- cluster links (E4)
def links() -> None:
    sec = "Cluster-level links (E4). Source: outputs/natcomms_v4/e4_cluster_link_calibration/*.tsv"
    d = V4 / "e4_cluster_link_calibration"
    c = tsv(d / "nn_label_ceiling_d025.tsv").set_index("tm_min_bin").loc["all both-labelled"]
    t = tsv(d / "pair_thresholds.tsv")
    r = t[(t.curve == "withheld_h50head") & (t["mode"] == "div") & (t.pi_scenario == "own")
          & (t.criterion == "point") & (t.threshold == 0.95)].iloc[0]
    add(
        sec,
        VfLinkN=count(c.n_links),
        VfLinkAgree=pct(c.label_agreement), VfLinkAgreeLo=pct(c.wilson_lo), VfLinkAgreeHi=pct(c.wilson_hi),
        VfLinkTauMax=num(r.largest_tau_contiguous, 2),
        VfLinkTauRecall=pct(r.recall_contig),
    )


# ------------------------------------------------------- Fig. 3e examples (E6)
def examples() -> None:
    sec = "Fig. 3e examples (E6). Source: outputs/natcomms_v4/e6_fig3e_candidates/{candidates,eligibility_cascade}.tsv"
    d = V4 / "e6_fig3e_candidates"
    c = tsv(d / "candidates.tsv").set_index("domain").loc[list(EXAMPLES)]
    e = tsv(d / "eligibility_cascade.tsv").set_index("criterion")
    add(
        sec,
        VfExEligible=count(e.loc["... and distance <= 0.25", "all"]),
        VfExIdMin=pct(c.aa_id_shorter.min()), VfExIdMax=pct(c.aa_id_shorter.max()),
        VfExTmMin=num(c.min_tm.min(), 2), VfExTmMax=num(c.min_tm.max(), 2),
        VfExDMin=num(c.distance.min(), 2), VfExDMax=num(c.distance.max(), 2),
    )


def training_and_agreement() -> None:
    q3 = tsv(FIG2 / "nc2_fig2b_source.tsv").query("key == 'ccl_ted' and quartile == 'Q3'")
    split = ROOT / "data/cath_s20_split"
    with (split / "train_ids.txt").open() as train:
        n_cath = sum(1 for _ in train)
    coverage = json.loads((split / "STORE_COVERAGE.json").read_text())
    add(
        "Benchmark quartiles and training pools. Sources: nc2_fig2b_source.tsv, train_ids.txt, STORE_COVERAGE.json",
        VfDenseFrom=q3["range"].item().rsplit("-", 1)[1],
        VfTrainCath=count(n_cath),
        VfTrainTedM=num(coverage["ted_filter"]["kept"] / 1e6),
    )
    d = tsv(WSB / "tables/differences.tsv")
    r = d.query(
        "rule == 'primary' and stratum == 'all' and restriction == 'representable' "
        "and unit == 'protein' and level == 'H' and a == 'contrasted_only:contrasted' and b == 'agreed:both'"
    )
    add("ContrasTED-only versus agreed Gene3D consistency. Source: differences.tsv",
        VfGCoAgreedDiff=pct(abs(r.a_minus_b.item())))


def interval(value: float, lo: float, hi: float, formatter=pct) -> str:
    return f"{formatter(value)} [{formatter(lo)}, {formatter(hi)}]"


def evidence_rows() -> list[list[str]]:
    e = tsv(V4 / "e8_benchmark_evidence_classes/e8_evidence_classes.tsv").set_index(
        ["subset", "group", "quantity"]
    )
    rows = []
    for group, label, metric in (
        ("agreed", "Agreed", "precision_contrasted_label"),
        ("contrasted_only_all", "ContrasTED only", "precision_contrasted_label"),
        ("foldseek_only", "Foldseek only", "precision_foldseek_label"),
        ("disagree", "Disagree", "contrasted_right"),
        ("no_call", "No call", None),
        ("contrasted_all_calls", "ContrasTED all calls", "precision_contrasted_label"),
        ("foldseek_all_calls", "Foldseek all calls", "precision_foldseek_label"),
    ):
        row = [label]
        for subset in ("all", "test"):
            share = e.loc[(subset, group, "share_of_queries")]
            row.append(f"{count(share.k)} ({pct(share.value)})")
            if metric is None:
                row.append("---")
            else:
                p = e.loc[(subset, group, metric)]
                if group == "disagree":
                    row.append(f"ContrasTED right {count(p.k)}/{count(p.n)}")
                else:
                    row.append(interval(p.value, p.boot_lo, p.boot_hi))
        rows.append(row)
    return rows


def topology_rows() -> list[list[str]]:
    t = tsv(V4 / "e1_analogue_discrimination/t1_agreement_by_topology_size.tsv")
    t = t[t.cohort == "class=contrasted_only"].set_index("n_superfamilies_in_topology")
    rows = []
    for key, label in (
        ("1", "1"), ("2-4", "2--4"), ("5-19", "5--19"),
        (">=20", r"$\ge 20$"), (">=2 (multi-superfamily)", r"$\ge 2$"), ("all", "All"),
    ):
        r = t.loc[key]
        rows.append([label, count(r.n_domains), interval(r.contrasted_agree, r.contrasted_lo, r.contrasted_hi),
                     pct(r.base1_largest_sf_agree),
                     interval(r.diff_contrasted_minus_base1, r.diff1_lo, r.diff1_hi, lambda x: minus(100 * x))])
    return rows


def property_rows() -> list[list[str]]:
    t = tsv(V4 / "e2_property_partition/summary.tsv").set_index("codes")
    rows = []
    for key, label in (
        ("1", "ContrasTED superfamily"), ("2", "Foldseek-only superfamily"),
        ("3", "TED topology only (Foldseek)"), ("4", "TED topology only (Foldclass)"),
        ("10,11,12,22,23", "Protocol filters"), ("20", "PDB chain"),
        ("21,24,25,26", "Structure library, all stages"), ("27", "Novel-fold candidates"), ("all", "Total"),
    ):
        r = t.loc[key]
        rows.append([label, count(r.all_domains), f"{count(r.small_domains)} ({num(r.small_pct, 3 if 0 < r.small_pct < 0.005 else 2)})",
                     f"{count(r.wf_domains)} ({num(r.wf_pct, 2)})"])
    return rows


def fragment_rows() -> list[list[str]]:
    t = tsv(V4 / "e3_small_domain_fragments/rates_by_class_bin.tsv")
    t = t[(t["set"] == "all") & (t["bin"] == "<80")].set_index(["class", "metric"])
    rows = []
    for key, label in (
        ("none", "No CATH evidence"), ("foldclass_t", "Foldclass topology only"),
        ("agreed", "Agreed (classified control)"), ("foldseek_only", "Foldseek only"),
        ("contrasted_only", "ContrasTED only"),
    ):
        rows.append([label, count(t.loc[(key, "covered")].denominator)] + [
            interval(r.rate, r.ci_lo, r.ci_hi)
            for r in (t.loc[(key, metric)] for metric in ("covered", "inside_longer_given_covered", "inside_longer"))
        ])
    return rows


def link_rows() -> list[list[str]]:
    d = V4 / "e4_cluster_link_calibration"
    p = tsv(d / "pair_curves.tsv").query("pi_scenario == 'own'").set_index(["curve", "tau", "mode"])
    g = tsv(d / "novel_application_selected.tsv").query("set == 'novel' and rule == 'a_avg_linkage'").set_index("tau")
    rows = []
    for tau in (0.25, 0.30, 0.35, 0.40, 0.42):
        seen, withheld = p.loc[("seen_matched", tau, "div")], p.loc[("withheld_h50head", tau, "div")]
        seen_null = p.loc[("seen_matched", tau, "all")]
        withheld_null = p.loc[("withheld_h50head", tau, "all")]
        if seen_null.n_diff != 5000 or withheld_null.n_diff != 5000:
            raise ValueError("The two link controls must each have 5,000 different-label pairs")
        rows.append([num(tau, 2), pct(seen.recall, 3), pct(withheld.recall, 3),
                     f"{count(seen_null.n_diff_linked)} / {count(withheld_null.n_diff_linked)}",
                     count(g.loc[tau, "units_in_groups"]), count(g.loc[tau, "multi_unit_groups"])])
    # review.md M14 (2026-11-16): sensitivity with re-normalised cluster means (e4b_normalised_centroids.py).
    s = json.loads((d / "normalised_centroid_sensitivity.json").read_text())["normalised"]
    rows.append([r"\midrule 0.25, normalised", pct(s["seen_recall"], 3), pct(s["withheld_recall"], 3),
                 f"{count(round(5000 * s['seen_flr']))} / {count(round(5000 * s['withheld_flr']))}",
                 count(s["units_in_groups"]), count(s["multi_unit_groups"])])
    r = tsv(d / "nn_label_ceiling_d025.tsv").set_index("tm_min_bin").loc["all both-labelled"]
    rows.append([rf"\multicolumn{{6}}{{@{{}}l@{{}}}}{{Nearest-neighbour label agreement at 0.25: "
                 f"{count(r.n_same_label)}/{count(r.n_links)}, {pct(r.label_agreement)}\\% "
                 f"[{pct(r.wilson_lo)}, {pct(r.wilson_hi)}]}}"])
    return rows


def table_body(rows: list[list[str]]) -> str:
    header = "% Generated by analysis/tables/natcomms_v4_macros.py. Do not edit by hand.\n"
    return header + "".join(" & ".join(row) + r" \\" + "\n" for row in rows)


def profile_evidence() -> None:
    d = V4 / "e5_group_profile_evidence"
    contrasts = tsv(d / "within_vs_matched_null.tsv").set_index(["stratum", "thr"])
    low = contrasts.loc[("max_tm<0.5", 90)]
    groups = tsv(d / "groups_support.tsv")
    add(
        "Group profile support (E5). Sources: within_vs_matched_null.tsv and groups_support.tsv",
        VfProfileWithinPct=pct(low.within_share),
        VfProfileNullPct=pct(low.null_share, 0),
        VfProfileGroupPct=pct((groups.n_pairs_ge90 > 0).mean()),
    )


def profile_rows() -> list[list[str]]:
    d = V4 / "e5_group_profile_evidence"
    t = tsv(d / "summary_by_class.tsv").set_index(["table", "cls", "stratum"])
    classes = (
        ("within", "Within group"),
        ("control_near", "Nearest cross-group"),
        ("control_random", "Random cross-group"),
        ("null_matched", "Fresh depth-matched null"),
    )
    rows = []

    def append(label: str, r: pd.Series) -> None:
        cells = [f"{count(r[f'k_ge{thr}'])} ({pct(r[f'share_ge{thr}'])})" if r.n else "---" for thr in (90, 95)]
        rows.append([label, count(r.n), *cells])

    for key, label in classes:
        append(label, t.loc[("class", key, "all")])
    append("Split-half control", t.loc[("class", "sanity_half", "all")])

    for stratum, title in (("max_tm<0.5", "Maximum TM-score below 0.5"),
                           ("max_tm>=0.5", "Maximum TM-score at least 0.5")):
        rows.append([rf"\midrule \multicolumn{{4}}{{@{{}}l}}{{{title}}}"])
        for key, label in classes:
            group = "within_stratum" if key == "within" else "tm_stratum"
            append(label, t.loc[(group, key, stratum)])
        if stratum == "max_tm<0.5":
            append("Null matched to low-TM within-group pairs",
                   t.loc[("within_stratum", "null_matched_to_stratum", stratum)])

    rows.append([r"\midrule \multicolumn{4}{@{}l}{By smaller profile depth}"])
    for depth, label in (("1", "1"), ("2-4", "2--4"), (">=5", r"$\ge 5$")):
        for key, name in classes:
            append(f"{name}, {label}", t.loc[("depth_stratum", key, f"min_depth={depth}")])
    return rows


def render() -> str:
    MACROS.clear()
    for fn in (benchmark, homology, calibration, evidence_classes, gene3d, analogue_discrimination,
               property_partition, fragments, links, examples, training_and_agreement, profile_evidence):
        fn()
    lines = ["% Generated by analysis/tables/natcomms_v4_macros.py. Do not edit by hand."]
    section = None
    for name, (value, sec) in MACROS.items():
        if sec != section:
            lines += ["", f"% {sec}"]
            section = sec
        lines.append(f"\\newcommand{{\\{name}}}{{{value}}}")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="fail if the file on disk differs from the sources")
    args = ap.parse_args()
    files = {OUT: render()}
    for name, rows in (
        ("evidence", evidence_rows), ("topology", topology_rows), ("property", property_rows),
        ("fragments", fragment_rows), ("links", link_rows), ("profiles", profile_rows),
    ):
        path = OUT.with_name(f"natcomms_v4_table_{name}_body.tex")
        files[path] = table_body(rows())

    for path, content in files.items():
        if args.check:
            if not path.exists() or path.read_text() != content:
                sys.exit(f"{path.name} differs from its sources; rerun without --check")
        else:
            path.write_text(content)
    if args.check:
        print(f"{len(MACROS)} macros and {len(files) - 1} table bodies match their sources")
    else:
        print(f"wrote {len(MACROS)} macros and {len(files) - 1} table bodies to {OUT.parent}")


if __name__ == "__main__":
    main()
