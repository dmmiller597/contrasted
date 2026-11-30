#!/usr/bin/env python3
"""LaTeX number macros (and two SI table bodies) for the v3 Nature Communications draft.

Every value is read from generated outputs under outputs/natcomms_v3/{ws0..ws6, ws1_v11, ws2_v11, ws5_v11, fig1}/;
nothing is typed by hand.

Baseline (user request 2026-11-09): the paper's baseline is TED v1.1 labels on the 296,093,143 AFDB v6 TED domains
(ws1_v11, ws2_v11, ws5_v11, fig1/label_sets.tsv). The earlier "no H in TED v1 or v1.1" union baseline survives only as
reconciliation macros named ``VtUnion*`` (outputs ws1, ws2) and ``VtRecon*`` (ws1_v11/baseline_reconciliation.tsv).
v2 values that the v3 text reuses (Gene3D, midnight zone, annotation, conservation) stay in natcomms_v2_stats.tex,
which the article inputs alongside this file. All v3 macro names start with ``Vt`` so they cannot collide.

    uv run --frozen python analysis/tables/natcomms_v3_macros.py            # write
    uv run --frozen python analysis/tables/natcomms_v3_macros.py --check    # compare only, exit 1 on drift
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
V3 = ROOT / "outputs/natcomms_v3"
GEN = ROOT / "_contrasted-manuscript/resources/generated"
TARGET = GEN / "natcomms_v3_stats.tex"
T_PARTITION = GEN / "natcomms_v3_table_partition_body.tex"
T_ACCUM = GEN / "natcomms_v3_table_accumulation_body.tex"
T_AUDIT = GEN / "natcomms_v3_table_audit_body.tex"
T_MDA = GEN / "natcomms_v3_table_mda_body.tex"

SOURCES = {
    "sf_checks": V3 / "ws0/sf_arrays_checks.tsv",
    "taxid_coverage": V3 / "ws0/taxid_coverage.tsv",
    "gains_summary": V3 / "ws1_v11/gains_summary.tsv",
    "gain_quality": V3 / "ws1_v11/gain_quality.tsv",
    "extension_summary": V3 / "ws1_v11/extension_summary.tsv",
    "lineage_extension": V3 / "ws1_v11/lineage_extension.tsv",
    "phylum_rescue_summary": V3 / "ws1_v11/phylum_rescue_summary.tsv",
    "phylum_rescue": V3 / "ws1_v11/phylum_rescue.tsv",
    "topology_v11": V3 / "ws1_v11/topology_consistency_v11.tsv",
    "baseline_recon": V3 / "ws1_v11/baseline_reconciliation.tsv",
    "gene3d_tonly_v11": ROOT / "outputs/natcomms_v2/ted_expansion/gene3d_tonly_v11.tsv",
    "label_sets": V3 / "fig1/label_sets.tsv",
    "midnight_pairs": ROOT / "outputs/natcomms_v2/midnight/pairs_annotated.tsv",
    "partition_counts": V3 / "ws2_v11/partition_counts.tsv",
    "partition_groups": V3 / "ws2_v11/partition_groups.tsv",
    "partition_quality": V3 / "ws2_v11/partition_quality.tsv",
    "partition_summary": V3 / "ws2_v11/partition_summary.json",
    "union_gain_quality": V3 / "ws1/gain_quality.tsv",
    "union_gains_summary": V3 / "ws1/gains_summary.tsv",
    "union_extension_summary": V3 / "ws1/extension_summary.tsv",
    "union_partition_counts": V3 / "ws2/partition_counts.tsv",
    "union_partition_summary": V3 / "ws2/partition_summary.json",
    "core_summary": V3 / "ws3/core_summary.tsv",
    "core_summary_txt": V3 / "ws3/core_summary.txt",
    "final_rel": V3 / "ws3/final_rel.summary.txt",
    "final_ref": V3 / "ws3/final_ref.summary.txt",
    "isolation": V3 / "ws4/isolation.tsv",
    "control_recall": V3 / "ws4/control_recall.tsv",
    "h50_summary": V3 / "ws4/h50_summary.json",
    "family_sizes": V3 / "ws4/family_sizes.tsv",
    "group_counts": V3 / "ws4/group_counts.tsv",
    "posthoc_links": V3 / "ws4/posthoc_nn_links.tsv",
    "posthoc_auc": V3 / "ws4/posthoc_auc.tsv",
    "cohorts_summary": V3 / "ws4/cohorts_summary.json",
    "gamma": V3 / "ws5_v11/gamma.tsv",
    "chao2": V3 / "ws5_v11/chao2.tsv",
    "sensitivity": V3 / "ws5_v11/sensitivity.tsv",
    "ws5_counts": V3 / "ws5_v11/counts.json",
    "gains_per_sf": V3 / "ws1_v11/gains_per_sf.tsv",
    "mda_overview": V3 / "ws6/mda_overview.tsv",
    "mda_by_fate": V3 / "ws6/mda_by_fate.tsv",
    "mda_novel_clusters": V3 / "ws6/mda_novel_clusters.tsv",
    "mda_novel_partners": V3 / "ws6/mda_novel_partners.tsv",
    "ted_4076_summary": V3 / "ws6/ted_4076_summary.tsv",
    "curation_summary": V3 / "ws6/curation_list_summary.tsv",
}

SOURCES.update({
    "alignment_checks": V3 / "ws7/alignment/faithfulness.json",
    "alignment_population": V3 / "fig3/fig3a_globular_tally_v11.tsv",
    "axes": V3 / "ws3/axes.tsv",
    "ours_flags": V3 / "ws3/ours_core_flags.tsv",
    "ted_flags": V3 / "ws3/ted_core_flags.tsv",
    "ted_regime_audit": V3 / "ws6/ted_4076_audit.tsv",
    "ted_regime_fates": ROOT / "reproduce/_compat/analysis/ted_novel_protocol/results/compare_released/fate_table.tsv",
})
OPTIONAL = (
    (("alignment", "alignment/tiers_summary.tsv"), ("structural", "alignment/structural_summary.tsv")),
    (("pfam", "pfam/agreement.tsv"), ("pfam_diff", "pfam/difference.tsv"),
     ("pfam_null", "pfam/null.tsv"), ("pfam_dict", "pfam/dictionary_summary.tsv")),
    (("sse_cutoffs", "small_domains/sse_cutoffs.tsv"), ("mda_position", "small_domains/mda_position.tsv")),
    (("annotation", "annotation_control/values.tsv"), ("annotation_diff", "annotation_control/contrast.tsv")),
)
for group in OPTIONAL:
    paths = {key: V3 / "ws7" / path for key, path in group}
    if all(path.exists() for path in paths.values()):
        SOURCES.update(paths)


def n(x: float) -> str:
    """Integer with LaTeX thousands separators."""
    return f"{math.floor(x + 0.5):,}".replace(",", "{,}")


def m(x: float, d: int = 1) -> str:
    """Millions."""
    return f"{x / 1e6:.{d}f}"


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}"


def f(x: float, d: int = 2) -> str:
    return f"{x:.{d}f}"


def tsv(key: str) -> pd.DataFrame:
    return pd.read_csv(SOURCES[key], sep="\t")


def kv(key: str) -> dict[str, float]:
    t = tsv(key)
    return dict(zip(t.iloc[:, 0], t.iloc[:, 1], strict=True))


def gains(mac: dict[str, str]) -> None:
    chk = kv("sf_checks")  # union-baseline checks of the WS0 arrays (reconciliation only)
    q = kv("gain_quality")
    assert q["gains"] == 12_379_247
    assert q["gains_tonly"] + q["gains_unlabelled"] == q["gains"]
    assert q["gains_v11_tfs"] + q["gains_v11_tfc"] + q["gains_v11_none"] == q["gains"]
    g = q["gains"]
    mac["VtStore"] = (
        n(296_093_143) if kv("taxid_coverage")["store_domains"] == 296_093_143 else "?"
    )
    ls = label_sets()
    mac["VtTedHExact"] = n(ls["v11_H"])
    mac["VtTedHM"] = m(ls["v11_H"], 1)
    mac["VtUnionTedHExact"] = n(chk["ted_h_domains"])
    cov = tsv("taxid_coverage").set_index("metric")["share_of_store"]
    mac["VtCovPhylum"] = pct(cov["with_phylum"])
    mac["VtCovSuperkingdom"] = pct(cov["with_superkingdom"])
    mac["VtCovGenus"] = pct(cov["with_genus"])
    mac["VtGains"] = n(g)
    mac["VtGainsM"] = m(g, 2)
    mac["VtGainsMOne"] = m(g, 1)
    mac["VtGainsTonlyM"] = m(q["gains_tonly"], 2)
    mac["VtGainsUnlabM"] = m(q["gains_unlabelled"], 2)
    mac["VtGainsTfsM"] = m(q["gains_v11_tfs"], 1)
    mac["VtGainsTfcM"] = m(q["gains_v11_tfc"], 1)
    mac["VtGainsNoneM"] = m(q["gains_v11_none"], 1)
    mac["VtGainsTfs"] = n(q["gains_v11_tfs"])
    mac["VtGainsTfc"] = n(q["gains_v11_tfc"])
    mac["VtGainsNone"] = n(q["gains_v11_none"])
    mac["VtGlobularTfsM"] = m(q["globular_like_v11_tfs"], 1)
    mac["VtGlobularTfcM"] = m(q["globular_like_v11_tfc"], 1)
    mac["VtGlobularNoneM"] = m(q["globular_like_v11_none"], 1)
    mac["VtGlobularTfcPct"] = pct(q["globular_like_v11_tfc"] / q["gains_v11_tfc"], 0)
    mac["VtGlobularTfsPct"] = pct(q["globular_like_v11_tfs"] / q["gains_v11_tfs"], 0)
    mac["VtHelixTfcPct"] = pct(q["single_helix_1_20_5_v11_tfc"] / q["gains_v11_tfc"], 0)
    mac["VtIndepTfsPct"] = pct(q["independent_support_v11_tfs"] / q["gains_v11_tfs"], 0)
    mac["VtRecovered"] = n(q["gains_v1h"])
    mac["VtRecoveredM"] = m(q["gains_v1h"], 2)
    mac["VtRecoveredGlobPct"] = pct(q["globular_like_v1h"] / q["gains_v1h"], 0)
    assert q["gains_v1h"] == ls["recovered"]
    mac["VtGlobular"] = n(q["globular_like"])
    mac["VtGlobularM"] = m(q["globular_like"], 2)
    mac["VtGlobularMOne"] = m(q["globular_like"], 1)
    mac["VtGlobularPct"] = pct(q["globular_like"] / g)
    mac["VtGlobularTonlyM"] = m(q["globular_like_tonly"], 2)
    mac["VtGlobularUnlab"] = n(q["globular_like_unlabelled"])
    mac["VtGlobularIndep"] = n(q["globular_like_independent_support"])
    mac["VtGlobularHelix"] = n(q["globular_like_single_helix_1_20_5"])
    mac["VtGlobularSfs"] = n(q["globular_like_sfs"])
    mac["VtHelix"] = n(q["single_helix_1_20_5"])
    mac["VtHelixM"] = m(q["single_helix_1_20_5"], 2)
    mac["VtHelixPct"] = pct(q["single_helix_1_20_5"] / g)
    mac["VtNsseLtSixPct"] = pct(q["nsse_lt6"] / g, 0)
    mac["VtNresLtFiftyPct"] = pct(q["nres_lt50"] / g, 0)
    mac["VtPlddtLtSeventyPct"] = pct(q["plddt_lt70"] / g, 1)
    mac["VtIndep"] = n(q["independent_support"])
    mac["VtIndepPct"] = pct(q["independent_support"] / g)
    mac["VtMedDAll"] = f(q["median_d_all"])
    mac["VtMedDGlob"] = f(q["median_d_globular_like"])
    mac["VtTopTenGlob"] = pct(q["top10_sf_share_globular_like"])

    s = tsv("gains_summary").set_index("view")
    p = s.loc["v4.4"]
    assert abs(p["top10_share_gain"] - q["top10_sf_share_all"]) < 1e-9
    mac["VtSfGain"] = n(p["sf_with_gain"])
    mac["VtTopTen"] = pct(p["top10_share_gain"])
    mac["VtTopTenTedH"] = pct(p["top10_share_ted_h_same_sfs"])
    mac["VtGini"] = f(p["gini_gain"])
    mac["VtGiniTedH"] = f(p["gini_ted_h_same_sfs"])
    mac["VtSfTwoFold"] = n(p["sf_fold_change_ge2"])
    mac["VtSfAbsent"] = n(p["sf_ted_h0_populated"])
    mac["VtSfAbsentDomains"] = n(p["domains_in_ted_h0_sfs"])
    mac["VtGainSpearman"] = f(p["spearman_gain_vs_ted_h"])
    top = p["top10_sfs"].split(";")
    mac["VtTopTenHelixCount"] = n(sum(x.startswith("1.20.5.") for x in top))
    mac["VtGainsDTwenty"] = n(s.loc["d020_only", "gained_domains"])
    mac["VtGainsDTwentyM"] = m(s.loc["d020_only", "gained_domains"], 2)
    pe = s.loc["excl_1_20_5"]
    mac["VtTopTenNoHelix"] = pct(pe["top10_share_gain"])
    mac["VtGiniNoHelix"] = f(pe["gini_gain"])


def label_sets() -> dict[str, int]:
    """Fig. 1c numbers (TED v1 / v1.1 label levels on the 296,093,143 AFDB v6 TED domains)."""
    d = tsv("label_sets")
    get = {(r.set, r.level): int(r.domains) for r in d.itertuples(index=False)}
    v, c = "TED v1.1", "TED v1.1 + ContrasTED"
    out = {
        "v11_H": get[(v, "H")],
        "v11_tfs": get[(v, "T_fs")],
        "v11_tfc": get[(v, "T_fc")],
        "v11_none": get[(v, "none")],
        "v1_H": get[("TED v1", "H")],
        "gain": get[(c, "H_contrasted")],
        "flow_tfs": get[("flow v1.1 -> ContrasTED H", "T_fs")],
        "flow_tfc": get[("flow v1.1 -> ContrasTED H", "T_fc")],
        "flow_none": get[("flow v1.1 -> ContrasTED H", "none")],
        "after_tfs": get[(c, "T_fs")],
        "after_tfc": get[(c, "T_fc")],
        "after_none": get[(c, "none")],
        "recovered": get[("v1 H recovered by ContrasTED after v1.1 drop", "H")],
    }
    out["total"] = out["v11_H"] + out["v11_tfs"] + out["v11_tfc"] + out["v11_none"]
    assert out["total"] == 296_093_143
    assert out["flow_tfs"] + out["flow_tfc"] + out["flow_none"] == out["gain"]
    out["pool"] = out["v11_tfs"] + out["v11_tfc"] + out["v11_none"]
    return out


def figure_one(mac: dict[str, str]) -> None:
    ls = label_sets()
    t = ls["total"]
    mac["VtLsTotal"] = n(t)
    mac["VtLsPool"] = n(ls["pool"])
    mac["VtLsPoolM"] = m(ls["pool"], 1)
    mac["VtLsTfsM"] = m(ls["v11_tfs"], 1)
    mac["VtLsTfcM"] = m(ls["v11_tfc"], 1)
    mac["VtLsNoneM"] = m(ls["v11_none"], 1)
    mac["VtLsTopoM"] = m(ls["v11_tfs"] + ls["v11_tfc"], 1)
    mac["VtLsGainM"] = m(ls["gain"], 1)
    mac["VtLsGainPctPool"] = pct(ls["gain"] / ls["pool"], 1)
    mac["VtLsFlowTfsM"] = m(ls["flow_tfs"], 1)
    mac["VtLsFlowTfcM"] = m(ls["flow_tfc"], 1)
    mac["VtLsFlowNoneM"] = m(ls["flow_none"], 1)
    mac["VtLsAfterTfsM"] = m(ls["after_tfs"], 1)
    mac["VtLsAfterTfcM"] = m(ls["after_tfc"], 1)
    mac["VtLsAfterNoneM"] = m(ls["after_none"], 1)
    mac["VtLsAfterNone"] = n(ls["after_none"])
    mac["VtLsCovBefore"] = pct(ls["v11_H"] / t, 1)
    mac["VtLsCovAfter"] = pct((ls["v11_H"] + ls["gain"]) / t, 1)
    mac["VtLsVoneH"] = n(ls["v1_H"])
    mac["VtLsVoneCov"] = pct(ls["v1_H"] / t, 1)


def topology_v11(mac: dict[str, str]) -> None:
    c = tsv("topology_v11")
    c = c[c["bucket"] == "all"].set_index("label")
    assert c.loc["T_fs", "n"] + c.loc["T_fc", "n"] == c.loc["T", "n"]
    mac["VtTopoConsistFs"] = pct(c.loc["T_fs", "share"])
    mac["VtTopoConsistFc"] = pct(c.loc["T_fc", "share"])
    mac["VtTopoConsistAny"] = pct(c.loc["T", "share"])
    g = tsv("gene3d_tonly_v11")
    pooled = g[
        (g["class"] == "contrasted_only+contrasted_h_foldseek_t")
        & (g["ted_state"] == "T-only")
    ].iloc[0]
    mac["VtGtonlyAgree"] = pct(pooled["agreement"])
    mac["VtGtonlyLo"] = pct(pooled["lo"])
    mac["VtGtonlyHi"] = pct(pooled["hi"])
    mac["VtGtonlyN"] = n(pooled["n"])
    co = g[(g["class"] == "contrasted_only") & (g["ted_state"] == "T-only")].iloc[0]
    mac["VtGtonlyCoAgree"] = pct(co["agreement"])
    fc = g[(g["class"] == "contrasted_only") & (g["ted_state"] == "T_fc")].iloc[0]
    mac["VtGtonlyFcAgree"] = pct(fc["agreement"])


def midnight_frame(mac: dict[str, str]) -> None:
    """The v2 midnight sample was drawn from domains with a TED topology and no superfamily in either release."""
    p = pd.read_csv(
        SOURCES["midnight_pairs"],
        sep="\t",
        usecols=["class", "v1_state", "v11_state"],
        low_memory=False,
    )
    p = p[p["class"].isin(["co_tonly", "chft_tonly"])]
    assert not (p["v1_state"].eq("H_fs") | p["v11_state"].eq("H_fs")).any()
    topo = p["v11_state"].isin(["T_fs", "T_fc"])
    mac["VtMidFrameN"] = n(len(p))
    mac["VtMidFrameTopoPct"] = pct(topo.mean(), 0)
    mac["VtMidFrameNoVeleven"] = n((~topo).sum())
    mac["VtMidFrameNoVelevenPct"] = pct((~topo).mean(), 0)


def reconciliation(mac: dict[str, str]) -> None:
    """Union (no H in TED v1 or v1.1) and TED v1 baselines, kept only to reconcile with the v1.1 baseline."""
    r = tsv("baseline_recon").set_index("baseline")
    assert r.loc["v11", "universe"] == 121_851_827 and r.loc["v11", "gains"] == 12_379_247
    uq = {a: b for a, b in zip(*[tsv("union_gain_quality").iloc[:, i] for i in (0, 1)], strict=True)}
    assert r.loc["union", "gains"] == uq["gains"] == 9_756_235
    us = json.loads(SOURCES["union_partition_summary"].read_text())
    uc = tsv("union_partition_counts").set_index("code")
    assert us["universe"] == r.loc["union", "universe"] == 112_306_778
    mac["VtUnionUniverse"] = n(r.loc["union", "universe"])
    mac["VtUnionUniverseM"] = m(r.loc["union", "universe"])
    mac["VtUnionGains"] = n(r.loc["union", "gains"])
    mac["VtUnionGainsM"] = m(r.loc["union", "gains"], 2)
    mac["VtUnionGlobularM"] = m(uq["globular_like"], 2)
    mac["VtUnionTedH"] = n(r.loc["union", "ted_superfamily"])
    mac["VtUnionNovel"] = n(uc.loc[27, "domains"])
    mac["VtUnionNovelPct"] = pct(uc.loc[27, "domains"] / r.loc["union", "universe"], 2)
    mac["VtUnionNovelExcluded"] = n(uc.loc[27, "pool_domains_with_v1_H"])
    mac["VtUnionPoolOutside"] = n(us["pool_domains_outside_universe"])
    mac["VtReconVoneUniverse"] = n(r.loc["v1", "universe"])
    mac["VtReconVoneUniverseM"] = m(r.loc["v1", "universe"])
    mac["VtReconVoneGains"] = n(r.loc["v1", "gains"])
    mac["VtReconVoneGainsM"] = m(r.loc["v1", "gains"], 2)
    mac["VtReconVoneTedH"] = n(r.loc["v1", "ted_superfamily"])
    assert r.loc["v11", "gains"] - r.loc["union", "gains"] == label_sets()["recovered"]
    mac["VtReconDropped"] = n(r.loc["v11", "gains"] - r.loc["union", "gains"])
    mac["VtReconDroppedM"] = m(r.loc["v11", "gains"] - r.loc["union", "gains"], 2)


def lineage(mac: dict[str, str]) -> None:
    e = tsv("extension_summary")
    obs = e[e["stat"] == "observed"].set_index(["analysis", "level"])
    for key, an in (("", "primary"), ("DTwenty", "d020"), ("Indep", "indep")):
        mac[f"VtExtSk{key}"] = n(obs.loc[(an, "superkingdom"), "n_sf_extended"])
        mac[f"VtExtPhylum{key}"] = n(obs.loc[(an, "phylum"), "n_sf_extended"])
    mac["VtExtSkOne"] = n(obs.loc[("primary", "superkingdom"), "n_sf_1new"])
    mac["VtExtSkTwo"] = n(obs.loc[("primary", "superkingdom"), "n_sf_2new"])
    mac["VtExtPhylumPairs"] = n(obs.loc[("primary", "phylum"), "n_pairs"])
    smp = e[e["analysis"] == "sampling_80_20"].set_index(["level", "stat"])
    mac["VtExtNullSk"] = f(smp.loc[("superkingdom", "null_mean"), "n_sf_extended"], 0)
    mac["VtExtNullPhylum"] = f(smp.loc[("phylum", "null_mean"), "n_sf_extended"], 2)
    mac["VtExtMatchedSk"] = f(
        smp.loc[("superkingdom", "matched_observed_mean"), "n_sf_extended"], 1
    )
    mac["VtExtMatchedPhylum"] = f(
        smp.loc[("phylum", "matched_observed_mean"), "n_sf_extended"], 0
    )
    le = tsv("lineage_extension")
    ext = le[le["new_superkingdom_primary"] > 0]
    assert len(ext) == obs.loc[("primary", "superkingdom"), "n_sf_extended"]
    mac["VtExtSkHelix"] = n(ext["sf"].str.startswith("1.20.5.").sum())


def phylum(mac: dict[str, str]) -> None:
    s = tsv("phylum_rescue_summary").set_index("test")
    for key, t in (
        ("Rescue", "rescue_U"),
        ("Novel", "novel_U"),
        ("RescueUnl", "rescue_unlabelled"),
    ):
        r = s.loc[t]
        mac[f"VtPhy{key}Or"] = f(r["odds_ratio"])
        mac[f"VtPhy{key}OrLo"] = f(r["ci_lo"])
        mac[f"VtPhy{key}OrHi"] = f(r["ci_hi"])
        mac[f"VtPhy{key}Focal"] = pct(r["share_focal"], 2)
        mac[f"VtPhy{key}Rest"] = pct(r["share_rest"], 2)
    mac["VtPhySpearman"] = f(
        s.loc["spearman_rescue_vs_novel_share_phyla_ge10k", "odds_ratio"]
    )
    p = tsv("phylum_rescue")
    mac["VtPhyN"] = n(len(p))
    mac["VtPhyFocalN"] = n(p["focal"].sum())
    top = p.sort_values("share_novel", ascending=False).iloc[0]
    assert top["focal"]
    mac["VtPhyTopName"] = top["phylum"]
    mac["VtPhyTopNovel"] = pct(top["share_novel"], 2)
    # Post hoc: focal phyla against the other bacterial phyla only (pooled shares, no CI).
    b = p[p["superkingdom"] == "Bacteria"]
    fo, re_ = b[b["focal"]], b[~b["focal"]]

    def odds(col: str, tot: str) -> float:
        a, A, c, C = fo[col].sum(), fo[tot].sum(), re_[col].sum(), re_[tot].sum()
        return (a / (A - a)) / (c / (C - c))

    mac["VtPhyBactRescueOr"] = f(odds("rescued", "n_U"))
    mac["VtPhyBactRescueUnlOr"] = f(odds("rescued_unl", "n_U_unl"))
    mac["VtPhyBactNovelOr"] = f(odds("novel", "n_U"))


def partition(mac: dict[str, str]) -> None:
    c = tsv("partition_counts").set_index("code")
    summ = json.loads(SOURCES["partition_summary"].read_text())
    U = summ["universe"]
    assert U == 121_851_827 and summ["funnel_checks"] == "all passed" and summ["baseline"] == "v11"
    assert summ["pool_domains_outside_universe"] == 0
    assert int(c.loc[[k for k in c.index if k != 0], "domains"].sum()) == U
    mac["VtUniverse"] = n(U)
    mac["VtUniverseM"] = m(U)
    names = {
        1: "Contrasted",
        2: "FsOnly",
        3: "FsT",
        4: "FcT",
        10: "Glob",
        11: "Plddt",
        12: "Unscored",
        20: "Pdb",
        21: "Lib",
        22: "Sym",
        23: "Qual",
        24: "Clulib",
        25: "Second",
        26: "Final",
        27: "Novel",
    }
    for code, key in names.items():
        d = c.loc[code, "domains"]
        mac[f"VtB{key}"] = n(d)
        mac[f"VtB{key}M"] = m(d, 2)
        mac[f"VtB{key}Pct"] = pct(d / U, 2 if d / U < 0.01 else 1)
    mac["VtBNovelClusters"] = n(c.loc[27, "library_clusters"])
    mac["VtBNovelPassTwo"] = n(c.loc[27, "pass2_clusters"])
    mac["VtBNovelPool"] = n(c.loc[27, "pool_domains_all"])
    assert int(c.loc[27, "domains"]) == int(c.loc[27, "pool_domains_all"]) == 309_768
    # Medians quoted in the text
    mac["VtNovelMedPlddt"] = f(c.loc[27, "median_plddt"], 1)
    mac["VtNovelMedNres"] = n(c.loc[27, "median_nres"])
    mac["VtNovelMedNsse"] = n(c.loc[27, "median_nsse"])
    mac["VtFcTMedNsse"] = n(c.loc[4, "median_nsse"])
    mac["VtGlobMedNsse"] = n(c.loc[10, "median_nsse"])
    for code, key in (
        (27, "Novel"),
        (10, "Glob"),
        (12, "Unscored"),
        (4, "FcT"),
        (1, "Contrasted"),
        (11, "Plddt"),
    ):
        mac[f"VtLowPl{key}"] = pct(c.loc[code, "share_plddt_lt70"], 1)
    for code, key in ((10, "Glob"), (4, "FcT"), (1, "Contrasted"), (27, "Novel")):
        mac[f"VtNsseLt{key}"] = pct(c.loc[code, "share_nsse_lt6"], 0)
    gr = tsv("partition_groups").set_index("group")
    for key, grp in (
        ("Divergent", "divergent relative / TED topology"),
        ("Quality", "quality / model failure"),
        ("Match", "structure match (PDB / library)"),
        ("Sym", "high symmetry"),
        ("Novel", "novel fold"),
    ):
        mac[f"VtG{key}M"] = m(gr.loc[grp, "domains"])
        mac[f"VtG{key}Pct"] = f(
            gr.loc[grp, "pct_universe"], 1 if gr.loc[grp, "pct_universe"] >= 1 else 2
        )
    assert int(gr["domains"].sum()) == U
    # Quality-passing remainder of the pool (Fig. 4a magnified bar): structure matches + symmetry + novel.
    rem = gr.loc[
        ["structure match (PDB / library)", "high symmetry", "novel fold"], "domains"
    ].sum()
    mac["VtRemainder"] = n(rem)
    mac["VtRemainderM"] = m(rem)
    mac["VtNovelPctRemainder"] = pct(c.loc[27, "domains"] / rem)
    mac["VtNovelPctPool"] = pct(c.loc[27, "pool_domains_all"] / 62_644_016, 2)
    # Fold-level only (TED topology without superfamily) = Foldseek T + Foldclass T
    fold = c.loc[3, "domains"] + c.loc[4, "domains"]
    mac["VtTopoM"] = m(fold)
    mac["VtTopoPct"] = pct(fold / U)
    mac["VtPoolNoLabel"] = n(c.loc[[k for k in c.index if k >= 10], "domains"].sum())
    assert int(c.loc[[k for k in c.index if k >= 10], "domains"].sum()) == 62_644_016
    # Fig. 4a split of the pool: fails the S50 globularity/nSSE/pLDDT filters (a, b, b') versus
    # passes them (every later fate, including symmetry and domain quality).
    fail = c.loc[[10, 11, 12], "domains"].sum()
    passed = c.loc[[20, 21, 22, 23, 24, 25, 26, 27], "domains"].sum()
    mac["VtFailFiltersM"] = m(fail)
    mac["VtFailFiltersPct"] = pct(fail / U)
    mac["VtPassFiltersM"] = m(passed)
    mac["VtPassFiltersPct"] = pct(passed / U)
    mac["VtNovelPctPassed"] = pct(c.loc[27, "domains"] / passed)
    # Universe-wide share of small/non-globular or low-confidence domains, weighted from the
    # per-bucket shares of partition_quality.tsv (4-decimal shares; reported to 0.1%).
    qu = tsv("partition_quality").set_index("code")
    assert int(qu["domains"].sum()) == U
    for key, col in (("FewSse", "share_nsse_lt6"), ("Incomplete", "share_plddt_lt70_or_nsse_lt6")):
        mac[f"Vt{key}Pct"] = pct((qu[col] * qu["domains"]).sum() / U)


def placement(mac: dict[str, str]) -> None:
    cs = tsv("core_summary")

    def row(test: str, axis: str, g2: str | None = None) -> pd.Series:
        r = cs[(cs["test"] == test) & (cs["axis"] == axis)]
        if g2 is not None:
            r = r[r["group2"] == g2]
        assert len(r) == 1, (test, axis, g2)
        return r.iloc[0]

    ot = row("H3b OURS vs TED", "x")
    mac["VtXOurs"] = f(ot["median1"])
    mac["VtXTed"] = f(ot["median2"])
    mac["VtXDiff"] = f(ot["diff"], 3)
    mac["VtXDiffLo"] = f(ot["ci_lo"], 3)
    mac["VtXDiffHi"] = f(ot["ci_hi"], 3)
    oref = row("H3b OURS vs REF", "x")
    tref = row("H3b TED vs REF", "x")
    mac["VtXRef"] = f(oref["median2"])
    mac["VtXOursRef"] = f(oref["diff"])
    mac["VtXTedRef"] = f(tref["diff"])
    oy = row("H3b OURS vs TED", "y")
    mac["VtYOurs"] = f(oy["median1"])
    mac["VtYTed"] = f(oy["median2"])
    mac["VtYRef"] = f(row("H3b OURS vs REF", "y")["median2"])
    h = row("H3a core vs run-specific (OURS)", "x")
    mac["VtHaXDiff"] = f(h["diff"], 3)
    mac["VtHaXDiffLo"] = f(h["ci_lo"], 3)
    mac["VtHaXDiffHi"] = f(h["ci_hi"], 3)
    mac["VtHaXAuc"] = f(h["auc"])
    hy = row("H3a core vs run-specific (OURS)", "y")
    mac["VtHaYP"] = f(hy["p"])
    ted = row("H3a-secondary core vs run-specific (TED)", "x")
    mac["VtHaTedXDiff"] = f(ted["diff"], 3)
    txt = SOURCES["core_summary_txt"].read_text()
    core = re.search(r"core OURS reps: ([\d,]+) of ([\d,]+)", txt)
    core_ted = re.search(r"core TED domains: ([\d,]+) of ([\d,]+)", txt)
    ci, co = (int(x.replace(",", "")) for x in core.groups())
    ti, to = (int(x.replace(",", "")) for x in core_ted.groups())
    assert (ci, co) == (2107, 6523)
    mac["VtCoreOurs"], mac["VtCoreOursPct"] = n(ci), pct(ci / co)
    mac["VtCoreTed"], mac["VtCoreTedPct"] = n(ti), pct(ti / to)
    mac["VtTedReleased"] = n(to)
    for key, lab in (("Ours", "OURS"), ("Ted", "TED"), ("Ref", "REF")):
        q = re.search(rf"{lab}: share in x < 0.5 and y > 0.25: ([\d.]+)", txt)
        mac[f"VtQuad{key}"] = pct(float(q.group(1)))
    for key, src in (("Rel", "final_rel"), ("Ref", "final_ref")):
        t = SOURCES[src].read_text()
        r = re.search(r"removed ([\d,]+), kept ([\d,]+)", t)
        mac[f"VtFinal{key}Removed"] = n(int(r.group(1).replace(",", "")))
        mac[f"VtFinal{key}Kept"] = n(int(r.group(2).replace(",", "")))


def isolation(mac: dict[str, str]) -> None:
    iso = tsv("isolation").set_index("set")
    nv, kn = iso.loc["novel"], iso.loc["known_matched_seed0"]
    mac["VtIsoNovelShare"] = pct(nv["share_0.25"])
    mac["VtIsoNovelShareLo"] = pct(nv["share_0.25_lo"])
    mac["VtIsoNovelShareHi"] = pct(nv["share_0.25_hi"])
    mac["VtIsoNovelLinked"] = n(nv["linked_0.25"])
    mac["VtIsoKnownShare"] = pct(kn["share_0.25"])
    mac["VtIsoKnownShareLo"] = pct(kn["share_0.25_lo"])
    mac["VtIsoKnownShareHi"] = pct(kn["share_0.25_hi"])
    mac["VtIsoNovelNn"] = f(nv["nn_median"])
    mac["VtIsoKnownNn"] = f(kn["nn_median"])
    cr = tsv("control_recall")
    r = cr[
        (cr["head"] == "production")
        & (cr["set"] == "matched")
        & (cr["namespace"] == "all")
        & (cr["tau"] == 0.25)
        & (cr["tm_max"] == 0.5)
    ].iloc[0]
    mac["VtSeenRecall"] = pct(r["recall"], 2)
    mac["VtSeenRecallLo"] = pct(r["recall_lo"], 2)
    mac["VtSeenRecallHi"] = pct(r["recall_hi"], 2)
    mac["VtSeenLinked"] = n(r["n_same_linked"])
    mac["VtSeenPairs"] = n(r["n_same_div"])
    mac["VtSeenLabels"] = n(r["n_labels"])
    mac["VtDiffPairs"] = n(r["n_diff"])
    mac["VtDiffLinked"] = n(r["n_diff_linked"])
    r30 = cr[
        (cr["head"] == "production")
        & (cr["set"] == "matched")
        & (cr["namespace"] == "all")
        & (cr["tau"] == 0.3)
        & (cr["tm_max"] == 0.5)
    ].iloc[0]
    mac["VtSeenRecallThirty"] = pct(r30["recall"], 1)
    h = json.loads(SOURCES["h50_summary"].read_text())
    assert h["informative"] is False
    mac["VtHRecall"] = pct(h["h50_recall"][0], 3)
    mac["VtHRecallHi"] = pct(h["h50_recall"][2], 2)
    mac["VtHPairs"] = n(h["n_same_div"])
    mac["VtHSfs"] = n(h["n_labels"])
    mac["VtHNovelRate"] = pct(h["novel_link_rate_h50"][0])
    mac["VtHRatio"] = f(h["ratio"], 3)
    pl = tsv("posthoc_links").set_index("set")
    mac["VtLinkKnownTm"] = f(pl.loc["known_matched_seed0", "tm_median"])
    mac["VtLinkKnownTmHalf"] = pct(pl.loc["known_matched_seed0", "share_tm_ge_0_5"], 0)
    mac["VtLinkNovelTm"] = f(pl.loc["novel", "tm_median"])
    mac["VtLinkNovelTmHalf"] = pct(pl.loc["novel", "share_tm_ge_0_5"], 0)
    au = tsv("posthoc_auc").set_index(["control", "distance"])
    mac["VtAucSeen"] = f(au.loc[("seen", "mean_pairwise (pre-specified)"), "auc_all"])
    mac["VtAucHfifty"] = f(au.loc[("h50", "mean_pairwise (pre-specified)"), "auc_all"])
    mac["VtDSameDiv"] = f(
        au.loc[("seen", "mean_pairwise (pre-specified)"), "median_d_same_div"]
    )
    mac["VtDDiff"] = f(
        au.loc[("seen", "mean_pairwise (pre-specified)"), "median_d_diff"]
    )
    gc = tsv("group_counts").set_index(["set", "tau"])
    g = gc.loc[("novel", 0.25)]
    mac["VtGroups"] = n(g["groups"])
    mac["VtMultiGroups"] = n(g["multi_unit_groups"])
    mac["VtUnitsInMulti"] = n(g["units_in_multi"])
    mac["VtGroupsPerK"] = n(g["groups_per_1000"])
    mac["VtGroupsPerKKnown"] = n(
        gc.loc[("known_matched_seed0", 0.25), "groups_per_1000"]
    )
    co = json.loads(SOURCES["cohorts_summary"].read_text())
    mac["VtKnownUnits"] = n(co["known_units"])


def families(mac: dict[str, str]) -> None:
    fs = tsv("family_sizes").set_index(["set", "unit"])
    nv = fs.loc[("novel fold units", "domains per unit")]
    kn = fs.loc[("known labels (code 21; CATH SF / ECOD H)", "domains per label")]
    mac["VtFamNovelMed"] = n(nv["q50"])
    mac["VtFamNovelQa"] = n(nv["q25"])
    mac["VtFamNovelQc"] = n(nv["q75"])
    mac["VtFamNovelSingle"] = pct(nv["share_singletons"], 0)
    mac["VtFamKnownMed"] = n(kn["q50"])
    mac["VtFamKnownQa"] = n(kn["q25"])
    mac["VtFamKnownQc"] = n(kn["q75"])
    mac["VtFamAuc"] = f(nv["mw_vs_known_p2_auc"])
    mac["VtFamKnownLabels"] = n(kn["n"])
    pu = fs.loc[("novel fold units", "pass-2 clusters per unit")]
    mac["VtFamOneCluster"] = pct(pu["share_singletons"], 0)
    pk = fs.loc[("known labels (code 21)", "pass-2 clusters per label")]
    mac["VtFamKnownClustersMed"] = n(pk["q50"])
    np2 = fs.loc[("novel pass-2 clusters (code 27)", "domains per pass-2 cluster")]
    kp2 = fs.loc[("known pass-2 clusters (codes 20+21)", "domains per pass-2 cluster")]
    mac["VtFamPtNovelMed"] = n(np2["q50"])
    mac["VtFamPtKnownMed"] = n(kp2["q50"])
    mac["VtFamPtAuc"] = f(np2["mw_vs_known_p2_auc"])


def accumulation(mac: dict[str, str]) -> None:
    g = tsv("gamma").set_index(["analysis", "cohort"])
    c = tsv("chao2").set_index(["analysis", "cohort"])
    s = tsv("sensitivity").set_index("analysis")
    cnt = json.loads(SOURCES["ws5_counts"].read_text())
    mac["VtSpecies"] = n(cnt["species_with_domains"])
    mac["VtSpeciesNovel"] = n(
        g.loc[("all_species", "a_novel"), "occupied_sampling_units"]
    )
    mac["VtSpeciesBig"] = n(cnt["species_big_gt20k"])
    mac["VtKnownLabels"] = n(cnt["known_labels"])
    mac["VtKnownClusters"] = n(cnt["known_clusters"])
    for key, coh in (
        ("Novel", "a_novel"),
        ("Known", "b_known"),
        ("Clu", "b_clu"),
        ("Cath", "c_cath_all"),
    ):
        r = g.loc[("all_species", coh)]
        mac[f"VtGamma{key}"] = f(r["gamma"])
        mac[f"VtGamma{key}JLo"] = f(r["jack_ci_lo"])
        mac[f"VtGamma{key}JHi"] = f(r["jack_ci_hi"])
        mac[f"VtGamma{key}BLo"] = f(r["ci_lo"])
        mac[f"VtGamma{key}BHi"] = f(r["ci_hi"])
        k = c.loc[("all_species", coh)]
        mac[f"VtChao{key}Ratio"] = f(k["ratio"], 3)
        mac[f"VtChao{key}RatioLo"] = f(k["ratio_lo"], 3)
        mac[f"VtChao{key}RatioHi"] = f(k["ratio_hi"], 3)
    k = c.loc[("all_species", "a_novel")]
    mac["VtChaoNovel"] = n(k["chao2"])
    mac["VtChaoNovelLo"] = n(k["ci_lo"])
    mac["VtChaoNovelHi"] = n(k["ci_hi"])
    mac["VtChaoNovelExtraPct"] = pct(k["ratio"] - 1, 0)
    assert s.loc["all_species", "verdict"] == "unsaturated"
    big = c.loc[("sens_excl_species_gt20k", "a_novel")]
    assert (
        s.loc["sens_excl_species_gt20k", "verdict"]
        == "no evidence of differential saturation"
    )
    mac["VtChaoBigRatio"] = f(big["ratio"], 3)
    mac["VtChaoBigRatioLo"] = f(big["ratio_lo"], 3)
    mac["VtChaoBigRatioHi"] = f(big["ratio_hi"], 3)
    mac["VtSensUnsat"] = n((s["verdict"] == "unsaturated").sum())
    mac["VtSensTotal"] = n(len(s))


def tex_text(s: str) -> str:
    """Escape a CATH name for LaTeX text."""
    for a, b in (("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#")):
        s = s.replace(a, b)
    return s


def ws6(mac: dict[str, str]) -> None:
    """WS6 (v4): fragments, protein-chain context (MDA), TED 4,076 audit, top globular superfamilies, curation list."""
    ov = kv("mda_overview")
    fate = tsv("mda_by_fate").set_index("group")
    # multidomain chain context, protein level
    assert ov["multidomain_proteins"] + ov["single_domain_proteins"] == ov["total_proteins"]
    assert ov["noncontiguous_protein_runs"] == 0
    mac["VtMdaProteins"] = n(ov["total_proteins"])
    mac["VtMdaProteinsM"] = m(ov["total_proteins"], 1)
    mac["VtMdaMultiProt"] = n(ov["multidomain_proteins"])
    mac["VtMdaMultiProtM"] = m(ov["multidomain_proteins"], 1)
    mac["VtMdaMultiProtPct"] = pct(ov["share_multidomain_proteins"])
    mac["VtMdaMultiDomPct"] = pct(ov["share_domains_in_multidomain"])
    mac["VtMdaFullTedM"] = m(ov["multidomain_fully_h_ted_v11"], 1)
    mac["VtMdaFullGlobM"] = m(ov["multidomain_fully_h_plus_contrasted_glob"], 1)
    mac["VtMdaFullTedPct"] = pct(ov["multidomain_fully_h_ted_v11"] / ov["multidomain_proteins"])
    mac["VtMdaFullGlobPct"] = pct(ov["multidomain_fully_h_plus_contrasted_glob"] / ov["multidomain_proteins"])
    done = ov["multidomain_fully_h_plus_contrasted_glob"] - ov["multidomain_fully_h_ted_v11"]
    assert done == ov["multidomain_completed_by_contrasted_glob"]
    mac["VtMdaCompleted"] = n(done)
    mac["VtMdaCompletedM"] = m(done, 2)
    mac["VtMdaCompletedPct"] = pct(done / ov["multidomain_proteins"])
    mac["VtMdaCompletedPartial"] = n(ov["multidomain_partially_ted_h_completed_by_contrasted_glob"])
    mac["VtMdaCompletedAllM"] = m(ov["multidomain_completed_by_contrasted_all"], 2)
    mac["VtMdaPairsTed"] = n(ov["sf_pairs_all_ted_v11"])
    mac["VtMdaPairsGlob"] = n(ov["sf_pairs_all_plus_contrasted_glob"])
    mac["VtMdaPairsGained"] = n(ov["sf_pairs_all_gained_glob"])
    mac["VtMdaPairsHetGained"] = n(ov["sf_pairs_het_gained_glob"])
    mac["VtMdaPairsGainedPct"] = pct(ov["sf_pairs_all_gained_glob"] / ov["sf_pairs_all_ted_v11"])
    mac["VtMdaPairsAllGainedK"] = f((ov["sf_pairs_all_plus_contrasted_all"] - ov["sf_pairs_all_ted_v11"]) / 1e3, 1)

    # chain context by fate (Fig. 4a, 5c): domains in multidomain proteins, and with a CATH H partner on the chain
    def ctx(key: str, group: str) -> None:
        r = fate.loc[group]
        mac[f"VtMda{key}MultiPct"] = pct(r["share_multidomain"])
        mac[f"VtMda{key}PartnerPct"] = pct(r["share_with_any_h_partner"])
        mac[f"VtMda{key}PartnerM"] = m(r["with_any_h_partner"], 1)
        mac[f"VtMda{key}TedPartnerPct"] = pct(r["share_with_ted_h_partner"])

    for key, group in (("Frag", "unclassified_nsse_lt6"), ("Fc", "ted_v11_foldclass_t_nsse_lt6"),
                       ("Glob", "contrasted_gains_globular_like"), ("NonGlob", "contrasted_gains_non_globular"),
                       ("Unclass", "unclassified_universe_121.9M"), ("Novel", "novel_folds_code27"),
                       ("TedSf", "ted_v11_superfamily")):
        ctx(key, group)
    assert int(fate.loc["novel_folds_code27", "domains"]) == 309_768
    assert int(fate.loc["unclassified_universe_121.9M", "domains"]) == 121_851_827

    # fragments: share of each partition fate with fewer than six secondary-structure elements (Fig. 4a)
    uni = fate.loc["unclassified_universe_121.9M", "domains"]
    mac["VtFragUnclassPct"] = pct(fate.loc["unclassified_nsse_lt6", "domains"] / uni)
    mac["VtFragUnclassM"] = m(fate.loc["unclassified_nsse_lt6", "domains"], 1)
    mac["VtFragIncompletePct"] = pct(fate.loc["unclassified_incomplete_nsse_lt6_or_plddt_lt70", "domains"] / uni)
    mac["VtFragIncompleteM"] = m(fate.loc["unclassified_incomplete_nsse_lt6_or_plddt_lt70", "domains"], 1)
    for key, num, den in (("Contrasted", "contrasted_gains_nsse_lt6", "contrasted_gains_all"),
                          ("FsT", "ted_v11_foldseek_t_nsse_lt6", "ted_v11_foldseek_t_all"),
                          ("FcT", "ted_v11_foldclass_t_nsse_lt6", "ted_v11_foldclass_t_all"),
                          ("Globularity", "fails_globularity_nsse_code10_nsse_lt6", "fails_globularity_nsse_code10_all")):
        mac[f"VtFrag{key}Pct"] = pct(fate.loc[num, "domains"] / fate.loc[den, "domains"])
        mac[f"VtFrag{key}M"] = m(fate.loc[num, "domains"], 1)

    # novel-fold clusters on chains (Fig. 5c)
    c = tsv("mda_novel_clusters")
    assert len(c) == 6_523 and int(c["core"].sum()) == 2_107
    mac["VtMdaCluMultiN"] = n(c["has_multidomain_member"].sum())
    mac["VtMdaCluMultiPct"] = pct(c["has_multidomain_member"].mean())
    mac["VtMdaCluMajorityPct"] = pct(c["majority_multidomain"].mean())
    mac["VtMdaCluPartnerN"] = n(c["has_any_h_partner_member"].sum())
    mac["VtMdaCluPartnerPct"] = pct(c["has_any_h_partner_member"].mean())
    core = c[c["core"]]
    mac["VtMdaCorePartnerN"] = n(core["has_any_h_partner_member"].sum())
    mac["VtMdaCorePartnerPct"] = pct(core["has_any_h_partner_member"].mean())
    part = tsv("mda_novel_partners")
    words = ("One", "Two", "Three", "Four", "Five")
    for w, r in zip(words, part.head(5).itertuples(index=False), strict=True):
        mac[f"VtMdaPartner{w}Name"] = tex_text(r.name if isinstance(r.name, str) and r.name else r.sf)
        mac[f"VtMdaPartner{w}Clusters"] = n(r.novel_clusters)

    # audit of TED's released novel folds removed by structure matches (Fig. 4c)
    a = tsv("ted_4076_summary").set_index(["subset", "metric"])["count"]
    nc = "noncore_3889"
    assert a[("all_4076", "total")] == 4_076 and a[(nc, "total")] == 3_889
    mac["VtAuditAll"] = n(a[("all_4076", "total")])
    mac["VtAuditNoncore"] = n(a[(nc, "total")])
    for key, metric in (("Ecod", "target_provenance:ecod_afdb"), ("Exp", "target_provenance:experimental"),
                        ("Second", "stage_group:second_library_search"),
                        ("Prop", "alignment_regime:cluster_rep_or_rmsd_propagated"),
                        ("Mutual", "alignment_regime:mutual_full_domain_tm_ge_0.5"),
                        ("Asym", "alignment_regime:asymmetric_subdomain_tm_ge_0.5")):
        mac[f"VtAudit{key}N"] = n(a[(nc, metric)])
        mac[f"VtAudit{key}Pct"] = pct(a[(nc, metric)] / a[(nc, "total")])
        mac[f"VtAudit{key}AllN"] = n(a[("all_4076", metric)])
        mac[f"VtAudit{key}AllPct"] = pct(a[("all_4076", metric)] / a[("all_4076", "total")])
    assert a[(nc, "target_provenance:ecod_afdb")] + a[(nc, "target_provenance:experimental")] == a[(nc, "total")]

    # superfamilies with the most globular-like gains, single helices (1.20.5) excluded (Fig. 3f)
    d = tsv("gains_per_sf")
    assert int(d["n_gain_glob"].sum()) == 5_949_345
    d = d[~d["sf"].str.startswith("1.20.5.")].sort_values("n_gain_glob", ascending=False)
    top = d[d["n_gain_glob"] >= 40_000]
    mac["VtTopGlobN"] = n(len(top))
    mac["VtTopGlobShare"] = pct(top["n_gain_glob"].sum() / 5_949_345)
    sf = d.set_index("sf")
    for key, code in (("Ploop", "3.40.50.300"), ("Btuc", "1.10.3470.10"), ("Tetr", "1.10.357.10"),
                      ("Lrr", "3.80.10.10"), ("Abh", "3.40.50.1820"), ("Pectin", "2.160.20.10"),
                      ("Aars", "3.30.2320.20"), ("Pap", "1.20.144.10")):
        r = sf.loc[code]
        mac[f"VtTopGlob{key}K"] = f"{r['n_gain_glob'] / 1e3:.0f}"
        mac[f"VtTopGlob{key}"] = n(r["n_gain_glob"])
        mac[f"VtTopGlob{key}Fold"] = f(r["fold_change_glob"], 1)
    s_ = tsv("gains_summary").set_index("view")
    mac["VtGlobOnlyTopTen"] = pct(s_.loc["glob_only", "top10_share_gain"])
    mac["VtGlobOnlyGini"] = f(s_.loc["glob_only", "gini_gain"])
    mac["VtGlobOnlySfs"] = n(s_.loc["glob_only", "sf_with_gain"])
    mac["VtGlobNoHelix"] = n(s_.loc["glob_excl_1_20_5", "gained_domains"])

    # quality failures among the pool domains, as drawn in Fig. 1d (partition codes 10, 11 + 12)
    pc = tsv("partition_counts").set_index("code")["domains"]
    glob_fail, plddt_fail = pc.loc[10], pc.loc[11] + pc.loc[12]
    mac["VtQDropM"] = m(glob_fail + plddt_fail, 1)
    mac["VtQDropGlobM"] = m(glob_fail, 1)
    mac["VtQDropPlddtM"] = m(plddt_fail, 1)

    # curation list (Supplementary Data 1)
    cs = kv("curation_summary")
    mac["VtCurRows"] = n(cs["representatives"])
    mac["VtCurCore"] = n(cs["core representatives"])
    mac["VtCurGroups"] = n(cs["multi-cluster groups"])
    mac["VtCurUnits"] = n(cs["units in multi-cluster groups"])
    mac["VtCurDomains"] = n(cs["domains in multi-cluster groups"])
    mac["VtCurColumns"] = n(cs["columns"])


def table_partition() -> str:
    c = tsv("partition_counts").set_index("code")
    U = json.loads(SOURCES["partition_summary"].read_text())["universe"]
    group = {
        1: "Divergent relative / TED topology",
        10: "Quality or model failure",
        20: "Structure match",
        22: "High symmetry",
        27: "Novel fold",
    }
    order = [1, 2, 3, 4, 5, 10, 11, 12, 23, 20, 21, 24, 25, 26, 22, 27]
    gr_of = {
        1: 1,
        2: 1,
        3: 1,
        4: 1,
        5: 1,
        10: 10,
        11: 10,
        12: 10,
        23: 10,
        20: 20,
        21: 20,
        24: 20,
        25: 20,
        26: 20,
        22: 22,
        27: 27,
    }
    lines, last = [], None
    for code in order:
        r = c.loc[code]
        if gr_of[code] != last:
            if last is not None:
                lines.append("\\midrule")
            lines.append(
                f"\\multicolumn{{8}}{{@{{}}l}}{{\\emph{{{group[gr_of[code]]}}}}}\\\\"
            )
            last = gr_of[code]
        label = (
            r["bucket"]
            .replace("plDDT80 >= 90", "pLDDT80 $\\geq$ 90")
            .replace(">", "$>$")
            .replace("<", "$<$")
        )
        lines.append(
            f"{label} & {n(r['domains'])} & {pct(r['domains'] / U, 2)} & {f(r['median_plddt'], 1)} & "
            f"{n(r['median_nres'])} & {n(r['median_nsse'])} & {pct(r['share_plddt_lt70'], 1)} & "
            f"{pct(r['share_nsse_lt6'], 1)}\\\\"
        )
    lines.append("\\midrule")
    lines.append(f"Total & {n(U)} & 100.00 & & & & & \\\\")
    return (
        "% Generated by analysis/tables/natcomms_v3_macros.py; do not edit by hand.\n"
        + "\n".join(lines)
        + "\n"
    )


def table_accumulation() -> str:
    g = tsv("gamma").set_index(["analysis", "cohort"])
    c = tsv("chao2").set_index(["analysis", "cohort"])
    s = tsv("sensitivity").set_index("analysis")
    label = {
        "all_species": "All species (primary)",
        "sk_Archaea": "Archaea",
        "sk_Bacteria": "Bacteria",
        "sk_Eukaryota": "Eukaryota",
        "sens_ge2_species": "Units in $\\geq 2$ species",
        "sens_excl_species_gt20k": "Excluding species with $>20{,}000$ domains",
        "sens_strain_taxid": "Strain-level taxid",
    }
    lines = []
    for an, lab in label.items():
        nv, kn, cl = (g.loc[(an, k)] for k in ("a_novel", "b_known", "b_clu"))
        cn, cc = c.loc[(an, "a_novel")], c.loc[(an, "b_clu")]
        lines.append(
            f"{lab} & {f(nv['gamma'])} ({f(nv['jack_ci_lo'])}--{f(nv['jack_ci_hi'])}) & "
            f"{f(kn['gamma'])} ({f(kn['jack_ci_lo'])}--{f(kn['jack_ci_hi'])}) & {f(cl['gamma'])} & "
            f"{f(cn['ratio'])} ({f(cn['ratio_lo'])}--{f(cn['ratio_hi'])}) & {f(cc['ratio'])} & "
            f"{s.loc[an, 'verdict']}\\\\"
        )
    return (
        "% Generated by analysis/tables/natcomms_v3_macros.py; do not edit by hand.\n"
        + "\n".join(lines)
        + "\n"
    )


def table_audit() -> str:
    """Supplementary Table 21: why 4,076 of TED's released novel folds are removed by structure matches."""
    a = tsv("ted_4076_summary").set_index(["subset", "metric"])["count"]
    groups = (
        ("Reference structure of the best library hit", (
            ("ECOD, AlphaFold-derived entry", "target_source:ECOD (AlphaFold model)"),
            ("CATH, experimental PDB", "target_source:CATH (experimental PDB)"),
            ("ECOD, experimental PDB", "target_source:ECOD (experimental PDB)"),
            ("SCOPe, experimental PDB", "target_source:SCOPe (experimental PDB)"),
            ("Whole PDB chain", "target_source:PDB chain"),
            ("Experimental structures, total", "target_provenance:experimental"),
        )),
        ("Stage at which the cluster was removed", (
            ("Exhaustive second library search", "fate:removed by second library search"),
            ("Domain-library search", "fate:removed by domain-library search"),
            ("Clustered with a library domain", "fate:in a cluster with a library domain"),
            ("Whole-PDB-chain search", "fate:removed by whole-PDB-chain search"),
            ("Final embedding and TM-align step", "fate:removed by final embedding + TM-align step"),
        )),
        ("Alignment of the released representative to the library hit", (
            ("Mutual full-domain match, min(qTM, tTM) $\\ge 0.5$", "alignment_regime:mutual_full_domain_tm_ge_0.5"),
            ("Asymmetric or subdomain match, max(qTM, tTM) $\\ge 0.5$", "alignment_regime:asymmetric_subdomain_tm_ge_0.5"),
            ("Cluster representative or RMSD clause", "alignment_regime:cluster_rep_or_rmsd_propagated"),
            ("Whole PDB chain", "alignment_regime:whole_pdb_chain"),
        )),
    )
    t_all, t_nc = a[("all_4076", "total")], a[("noncore_3889", "total")]
    lines = []
    for gi, (title, items) in enumerate(groups):
        if gi:
            lines.append("\\midrule")
        lines.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{{title}}}}}\\\\")
        for label, metric in items:
            x, y = a[("all_4076", metric)], a[("noncore_3889", metric)]
            lines.append(f"\\quad {label} & {n(x)} & {pct(x / t_all)} & {n(y)} & {pct(y / t_nc)}\\\\")
    lines.append("\\midrule")
    lines.append(f"Total & {n(t_all)} & 100.0 & {n(t_nc)} & 100.0\\\\")
    return "% Generated by analysis/tables/natcomms_v3_macros.py; do not edit by hand.\n" + "\n".join(lines) + "\n"


def table_mda() -> str:
    """Supplementary Table 22: multidomain context of every fate."""
    d = tsv("mda_by_fate").set_index("group")
    labels = (
        ("all_domains_296M", "All TED domains"),
        ("ted_v11_superfamily", "TED v1.1 superfamily"),
        ("unclassified_universe_121.9M", "No TED v1.1 superfamily"),
        ("unclassified_nsse_lt6", "\\quad fewer than six SSEs"),
        ("unclassified_nsse_ge6", "\\quad at least six SSEs"),
        ("unclassified_incomplete_nsse_lt6_or_plddt_lt70", "\\quad fewer than six SSEs or pLDDT $<70$"),
        ("contrasted_gains_all", "ContrasTED superfamily (gains)"),
        ("contrasted_gains_globular_like", "\\quad globular-like"),
        ("contrasted_gains_non_globular", "\\quad short or non-globular"),
        ("foldseek_only_h", "Foldseek-only superfamily"),
        ("ted_v11_foldseek_t_all", "Foldseek topology only"),
        ("ted_v11_foldclass_t_all", "Foldclass topology only"),
        ("ted_v11_foldclass_t_nsse_lt6", "\\quad fewer than six SSEs"),
        ("fails_globularity_nsse_code10_all", "Fails globularity or SSE criterion"),
        ("fails_plddt_codes11_12", "Fails model-confidence criterion"),
        ("structure_matches_codes20_21_24_25_26", "Structure match"),
        ("high_symmetry_code22", "High symmetry"),
        ("novel_folds_code27", "Novel folds"),
    )
    lines = []
    for key, label in labels:
        r = d.loc[key]
        lines.append(
            f"{label} & {n(r['domains'])} & {pct(r['share_multidomain'])} & {pct(r['share_with_ted_h_partner'])} & "
            f"{pct(r['share_with_any_h_partner'])}\\\\"
        )
    return "% Generated by analysis/tables/natcomms_v3_macros.py; do not edit by hand.\n" + "\n".join(lines) + "\n"


def alignment_population(mac):
    data = tsv("alignment_population")
    counts = data[data["globular_like"]].groupby("hc_bucket")["domains"].sum()
    assert counts.sum() == 5_949_345
    for name, key in (("Co", "contrasted_only"), ("Agreed", "agreed"),
                      ("Topo", "contrasted_h_foldseek_t"), ("Disagree", "disagree")):
        mac[f"VtAln{name}Pct"] = pct(counts[key] / counts.sum())
        if name in ("Co", "Agreed"):
            mac[f"VtAln{name}M"] = m(counts[key], 2)


def alignment_sample(mac):
    tiers = tsv("alignment").query("class == 'co_tonly'").set_index("tier")
    structural = tsv("structural").query("class == 'co_tonly'").iloc[0]
    mac["VtAlnSampleN"] = n(tiers["n"].sum())
    for suffix, field in (("Pct", "share"), ("Lo", "lo"), ("Hi", "hi")):
        mac[f"VtAlnStruct{suffix}"] = pct(structural[field])
    for name, key in (("Exhaustive", "exhaustive_only"), ("Fails", "fails_structure"),
                      ("Other", "other_sf"), ("NoHit", "no_hit")):
        mac[f"VtAln{name}Pct"] = pct(tiers.loc[key, "share"])


def pfam(mac):
    agreement = tsv("pfam").set_index("class")
    for name, key in (("Co", "contrasted_only"), ("Fs", "foldseek_only"), ("Agreed", "agreed"),
                      ("Chft", "contrasted_h_foldseek_t")):
        row = agreement.loc[key]
        mac[f"VtPfam{name}Agree"] = pct(row.agreement)
        for suffix, field in (("Lo", "lo"), ("Hi", "hi"), ("N", "n_evaluable")):
            mac[f"VtPfam{name}{suffix}"] = n(row[field]) if suffix == "N" else pct(row[field])
    diff = tsv("pfam_diff").iloc[0]
    for suffix, field in (("", "difference"), ("Lo", "lo"), ("Hi", "hi")):
        mac[f"VtPfamDiff{suffix}"] = pct(diff[field])
    mac["VtPfamNull"] = pct(tsv("pfam_null").iloc[0].agreement)
    mac["VtPfamDictSfs"] = n(len(tsv("pfam_dict")))


def small_domains(mac):
    cut = tsv("sse_cutoffs").set_index(["group", "cutoff"])
    a, b = "ted_v11_superfamily", "unclassified"
    assert cut.loc[(b, 6), "domains_below"] == 57_754_051
    assert round(cut.loc[("4", 6), "share_below"], 4) == .7354
    mac["VtSseClassPct"] = pct(cut.loc[(a, 6), "share_below"])
    mac["VtSseRatio"] = f(cut.loc[(b, 6), "share_below"] / cut.loc[(a, 6), "share_below"], 1)
    for key, label in ((a, "Class"), (b, "Unclass")):
        for cutoff, word in ((4, "Four"), (5, "Five"), (8, "Eight")):
            mac[f"VtSse{label}{word}"] = pct(cut.loc[(key, cutoff), "share_below"])
    mac["VtSseNoStrandPct"] = pct(cut.loc[(b, 6), "share_no_strand_among_lt6"])
    pos = tsv("mda_position").set_index(["group", "position"])
    assert round(pos.loc[("unclassified_nsse_lt6", "sole"), "share"], 3) == .320
    for group, label in (("unclassified_nsse_lt6", "Short"), (a, "Class")):
        for position in ("sole", "terminal", "internal"):
            mac[f"VtPos{label}{position.title()}"] = pct(pos.loc[(group, position), "share"])


def tail_regimes(mac):
    sys.path.insert(0, str(ROOT))
    from reproduce._compat.analysis.natcomms_v3.nc3_fig4 import ours_alignment_counts, ted_regimes

    counts = [count for _, count, _ in ted_regimes()][1:4]
    for name, value in zip(("Direct", "Partial", "Propagated"), counts, strict=True):
        mac[f"VtReg{name}"] = n(value)
        mac[f"VtReg{name}Pct"] = pct(value / sum(counts))
    direct, asymmetric = ours_alignment_counts(tsv("axes"))
    mac["VtOursDirect"], mac["VtOursPartial"] = n(direct), n(asymmetric)


def distance_auc(mac):
    axes = tsv("axes")
    flags = tsv("ours_flags")
    core = axes[(axes["set"] == "OURS") & axes["id"].isin(flags.loc[flags.core, "id"])]["y"].to_numpy()
    ref = axes.loc[axes["set"] == "REF", "y"].to_numpy()
    assert len(core) == 2107 and len(ref) == 5000 and np.isfinite(core).all() and np.isfinite(ref).all()

    def auc(a, b):
        ordered = np.sort(b)
        left = np.searchsorted(ordered, a, side="left")
        right = np.searchsorted(ordered, a, side="right")
        return (left + right).mean() / (2 * len(ordered))

    point = auc(core, ref)
    rng = np.random.default_rng(0)
    draws = [auc(rng.choice(core, len(core)), rng.choice(ref, len(ref))) for _ in range(2000)]
    lo, hi = np.quantile(draws, [.025, .975])
    for name, value in (("Auc", point), ("AucLo", lo), ("AucHi", hi),
                        ("MedCore", np.median(core)), ("MedRef", np.median(ref))):
        mac[f"VtDist{name}"] = f(value)


def annotation_control(mac):
    matched = tsv("annotation").set_index("category").loc["K"]
    assert matched["n"] > 1000
    diff = tsv("annotation_diff").iloc[0]
    for key, row, fields in (("Matched", matched, ("raw", "raw_lo", "raw_hi")),
                             ("Diff", diff, ("difference", "lo", "hi"))):
        for suffix, field in zip(("", "Lo", "Hi"), fields, strict=True):
            mac[f"VtDark{key}{suffix}"] = pct(row[field])


def body(lines):
    return "% Generated by natcomms_v3_macros.py; do not edit by hand.\n" + "".join(
        " & ".join(map(str, cells)) + r" \\" + "\n" for cells in lines)


def estimate(row, column):
    return f"{pct(row[column])} [{pct(row['lo'])}, {pct(row['hi'])}]"


def table_alignment():
    if "alignment" not in SOURCES:
        checks = json.loads(SOURCES["alignment_checks"].read_text())
        return body([
            ("Agreed, deployed gate", r"$\geq95\%$", pct(checks["agreed_gate"], 2) + r"\%", "Pass"),
            ("Topology only, gate or relaxed E", r"$\geq90\%$", pct(checks["topology_gate_or_relaxed"], 2) + r"\%", "Fail"),
            ("Topology only, median rank-one E", "0.0208--0.0312", f(checks["topology_median_rank1_evalue"], 5), "Pass"),
            ("ContrasTED only, deployed gate", r"$\leq2\%$", pct(checks["contrasted_only_gate"], 2) + r"\%", "Pass"),
        ])
    rows = tsv("alignment").set_index(["class", "tier"])
    labels = ("Rank one, passes deployed gate", "Rank one, relaxed E-value", "Lower rank",
              "Exhaustive only", "Fails structural gate", "Other superfamilies only", "No hit")
    return body([(label, *(estimate(rows.loc[(kind, tier)], "share")
                          for kind in ("co_tonly", "chft_tonly", "agreed")))
                 for label, tier in zip(labels, rows.loc["co_tonly"].index, strict=True)])


def table_pfam():
    if "pfam" not in SOURCES:
        return body([(r"\multicolumn{4}{l}{Pfam agreement was unavailable.}",)])
    rows = tsv("pfam")
    labels = ("Agreed", "ContrasTED only", "ContrasTED and Foldseek topology", "Foldseek only")
    return body([(label, n(row.n_evaluable), pct(row.agreement), f"[{pct(row.lo)}, {pct(row.hi)}]")
                 for label, row in zip((*labels, "Labels shuffled"),
                                       pd.concat([rows, tsv("pfam_null")]).itertuples(index=False), strict=True)])


def table_small():
    if "sse_cutoffs" not in SOURCES:
        return body([(r"\multicolumn{8}{l}{The classified size baseline and chain positions were unavailable.}",)])
    cut = tsv("sse_cutoffs").pivot(index="group", columns="cutoff", values="share_below")
    p = tsv("mda_position")
    rows = []
    for group, label in (("unclassified", "Unclassified"), ("ted_v11_superfamily", "TED v1.1 superfamily")):
        subset = p[p.group.str.startswith(group)]
        summed = subset.groupby("position")["domains"].sum()
        rows.append((label, *(pct(cut.loc[group, k]) for k in (4, 5, 6, 8)),
                     *(pct(summed[k] / summed.sum()) for k in ("sole", "terminal", "internal"))))
    return body(rows)


def build_macros() -> dict[str, str]:
    mac: dict[str, str] = {}
    for step in (
        gains,
        figure_one,
        topology_v11,
        midnight_frame,
        reconciliation,
        lineage,
        phylum,
        partition,
        placement,
        isolation,
        families,
        accumulation,
        ws6,
        alignment_population,
        tail_regimes,
        distance_auc,
    ):
        step(mac)
    for key, step in (("alignment", alignment_sample), ("pfam", pfam),
                      ("sse_cutoffs", small_domains), ("annotation", annotation_control)):
        if key in SOURCES:
            step(mac)
    return mac


def render(mac: dict[str, str]) -> str:
    lines = [
        "% Generated by analysis/tables/natcomms_v3_macros.py; do not edit by hand."
    ]
    for k in sorted(mac):
        if not re.fullmatch(r"Vt[A-Za-z]+", k):
            raise ValueError(f"bad macro name {k}")
        val = (
            mac[k].replace("-", "\\ensuremath{-}", 1)
            if mac[k].startswith("-")
            else mac[k]
        )
        lines.append(f"\\newcommand{{\\{k}}}{{{val}}}")
    return "\n".join(lines) + "\n"


def outputs() -> dict[Path, str]:
    return {
        TARGET: render(build_macros()),
        T_PARTITION: table_partition(),
        T_ACCUM: table_accumulation(),
        T_AUDIT: table_audit(),
        T_MDA: table_mda(),
        GEN / "natcomms_v3_table_alignment_body.tex": table_alignment(),
        GEN / "natcomms_v3_table_pfam_body.tex": table_pfam(),
        GEN / "natcomms_v3_table_small_body.tex": table_small(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    missing = [str(p) for p in SOURCES.values() if not p.exists()]
    if missing:
        sys.exit(f"missing sources: {missing}")
    outs = outputs()
    if args.check:
        drift = [
            p.name for p, t in outs.items() if not p.exists() or p.read_text() != t
        ]
        if drift:
            print(f"DRIFT: {', '.join(drift)} differ from sources")
            sys.exit(1)
        print(f"{', '.join(p.name for p in outs)} match sources")
        return
    for p, t in outs.items():
        p.write_text(t)
        print(f"Wrote {p}")


if __name__ == "__main__":
    main()
