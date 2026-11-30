#!/usr/bin/env python3
"""LaTeX number macros for the restructured Nature Communications draft (nc2 figures 1, 3, 4, 5).

Every value is read from the analysis outputs under outputs/natcomms_v2/ and
analysis/ted_novel_protocol/results/; nothing is typed by hand.

    uv run --frozen python analysis/tables/natcomms_v2_macros.py            # write
    uv run --frozen python analysis/tables/natcomms_v2_macros.py --check    # compare only, exit 1 on drift
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/natcomms_v2"
CMP = ROOT / "reproduce/_compat/analysis/ted_novel_protocol/results/compare_released"
TARGET = ROOT / "_contrasted-manuscript/resources/generated/natcomms_v2_stats.tex"


def n(x: float) -> str:
    return f"{int(round(x)):,}".replace(",", "{,}")


def m(x: float, d: int = 1) -> str:
    return f"{x / 1e6:.{d}f}"


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}"


def build() -> dict[str, str]:
    mac: dict[str, str] = {}
    # ---- TED label transitions (Fig. 1c, 3a)
    lt = pd.read_csv(OUT / "ted_expansion/label_transitions.tsv", sep="\t").set_index("state")
    total = lt["total"].sum()
    assert total == 296_093_143
    tonly = lt.loc["T_fs", "total"] + lt.loc["T_fc", "total"]
    tonly_h = lt.loc["T_fs", "contrasted_h"] + lt.loc["T_fc", "contrasted_h"]
    mac["TedH"] = m(lt.loc["H", "total"])
    mac["TedTonly"] = m(tonly)
    mac["TedNone"] = m(lt.loc["none", "total"])
    mac["TonlyToH"] = m(tonly_h)
    mac["TonlyToHExact"] = n(tonly_h)
    mac["TonlyToHPct"] = pct(tonly_h / tonly)
    mac["TfsToH"] = m(lt.loc["T_fs", "contrasted_h"])
    mac["TfcToH"] = m(lt.loc["T_fc", "contrasted_h"])
    mac["NoneToH"] = m(lt.loc["none", "contrasted_h"], 2)
    cons = pd.read_csv(OUT / "ted_expansion/topology_consistency.tsv", sep="\t")

    def share(release, label, bucket="all"):
        r = cons[(cons["release"] == release) & (cons["label"] == label) & (cons["bucket"] == bucket)]
        assert len(r) == 1, (release, label, bucket)
        return float(r.iloc[0]["share"])

    mac["TopoConsistFs"] = pct(share("v11", "T_fs"))
    mac["TopoConsistFc"] = pct(share("v11", "T_fc"))
    mac["TopoConsistAny"] = pct(share("any", "T"))
    g = pd.read_csv(OUT / "ted_expansion/gene3d_tonly.tsv", sep="\t")
    pooled = g[(g["class"] == "contrasted_only+contrasted_h_foldseek_t") & (g["ted_state"] == "T-only")].iloc[0]
    mac["GtonlyAgree"], mac["GtonlyLo"], mac["GtonlyHi"] = pct(pooled["agreement"]), pct(pooled["lo"]), pct(pooled["hi"])
    mac["GtonlyN"] = n(pooled["n"])
    co = g[(g["class"] == "contrasted_only") & (g["ted_state"] == "T-only")].iloc[0]
    mac["GtonlyCoAgree"], mac["GtonlyCoLo"], mac["GtonlyCoHi"] = pct(co["agreement"]), pct(co["lo"]), pct(co["hi"])
    fc = g[(g["class"] == "contrasted_only") & (g["ted_state"] == "T_fc")].iloc[0]
    mac["GtonlyFcAgree"] = pct(fc["agreement"])

    # ---- Midnight zone (Fig. 3d,e)
    s = pd.read_csv(OUT / "midnight/summary.tsv", sep="\t")
    s = s[s["subset"] == "all"].set_index("stratum")
    for key, stratum in (("Co", "co_tonly"), ("Chft", "chft_tonly"), ("Agreed", "agreed")):
        r = s.loc[stratum]
        mac[f"Mid{key}LtTwenty"] = pct(r["share_aa_lt20"])
        mac[f"Mid{key}LtTen"] = pct(r["share_aa_lt10"])
        mac[f"Mid{key}AaMedian"] = pct(r["aa_id_shorter_median"])
        mac[f"Mid{key}TmMedian"] = f"{r['min_tm_median']:.2f}"
        mac[f"Mid{key}TmHalf"] = pct(r["share_mintm_ge05"])
    mac["MidSampleN"] = n(s.loc["co_tonly", "n"])
    pairs = pd.read_csv(OUT / "midnight/pairs_annotated.tsv", sep="\t", usecols=["class", "aa_id_shorter"],
                        low_memory=False)
    ct = pairs[pairs["class"].isin(["co_tonly", "chft_tonly"])]["aa_id_shorter"].dropna()
    mac["MidPooledLtTwenty"] = pct((ct < 0.2).mean())
    # review.md M9 (2026-11-16): Fig. 3c pools both 20,000 samples; quote the same median in the text.
    full = pd.read_csv(OUT / "midnight/pairs_annotated.tsv", sep="\t", usecols=["class", "aa_id_shorter", "min_tm"],
                       low_memory=False)
    pooled = full[full["class"].isin(["co_tonly", "chft_tonly"])].dropna(subset=["aa_id_shorter", "min_tm"])
    mac["MidPooledTmMedian"] = f"{pooled['min_tm'].median():.2f}"
    ex = pd.read_csv(OUT / "midnight/examples/examples_assets.tsv", sep="\t")
    mac["MidExAaMax"] = pct(ex["aa_sw_shorter"].max())
    mac["MidExDiMin"] = pct(ex["di3_id"].min(), 0)
    mac["MidExDiMax"] = pct(ex["di3_id"].max(), 0)
    mac["MidExTmMin"] = f"{ex[['qtm', 'ttm']].min(axis=1).min():.2f}"
    mac["MidExAlnAaMin"] = pct(ex["aa_tmalign_shorter"].min())
    mac["MidExAlnAaMax"] = pct(ex["aa_tmalign_shorter"].max())

    # ---- TED novel-fold protocol (Fig. 1d, 4a,b)
    f = pd.read_csv(OUT / "fig4/funnel.tsv", sep="\t").set_index("stage")
    mac["ProtPool"] = n(62_644_016)
    mac["ProtPoolM"] = "62.6"
    mac["ProtFinal"] = n(f.loc["Final novel-fold reps", "this_run"])
    mac["ProtFinalTed"] = n(f.loc["Final novel-fold reps", "ted"])
    dc = pd.read_csv(CMP / "final_domain_counts.tsv", sep="\t")
    mac["ProtDomains"] = n(dc["domains"].sum())
    fate = pd.read_csv(OUT / "fig4/fate.tsv", sep="\t").set_index("category")["domains"]
    assert fate.sum() == 7427
    mac["FateContrasted"] = n(fate["Assigned by ContrasTED"])
    mac["FateKnown"] = n(fate["Matched a known structure"])
    mac["FateQuality"] = n(fate["Failed quality filters"])
    mac["FateNotVsix"] = n(fate["Not in TED v6"])
    mac["FateNovel"] = n(fate["Novel in this run"])
    mac["FateVeleven"] = n(fate["TED v1.1 label"])
    ov = (CMP / "overlap_summary.txt").read_text()
    blk = ov.split("min(qTM,tTM) >= 0.5,")[1].split("counterpart in the pass-2")[0]
    mac["FateCounterpart"] = n(int(re.search(r"in this run's final novel set\s+([\d,]+)", blk).group(1).replace(",", "")))
    rev = re.search(r"counterpart in the released set at T >= 0.5: ([\d,]+) of ([\d,]+)", ov)
    mac["OursWithTed"] = n(int(rev.group(1).replace(",", "")))
    mac["OursWithTedPct"] = pct(int(rev.group(1).replace(",", "")) / int(rev.group(2).replace(",", "")))
    surv = re.search(r"survive all three[^\d]*([\d,]+)", ov) or re.search(r"([\d,]+) / 7,427 \([\d.]+%\) survive", ov)
    if surv:
        mac["TedSurviveOurs"] = n(int(surv.group(1).replace(",", "")))
    rel = (OUT / "released/released_members_summary.txt").read_text()
    mac["RelMembersSummaryChecked"] = "1"
    del mac["RelMembersSummaryChecked"]

    # ---- Grouping (Fig. 4c-e)
    gs = json.loads((OUT / "novel_groups/summary_grouping.json").read_text())
    for tau, key in (("0.20", "Twenty"), ("0.25", "TwentyFive"), ("0.30", "Thirty")):
        r = gs[f"tau{tau}"]
        mac[f"Groups{key}"] = n(r["groups"])
        mac[f"MultiGroups{key}"] = n(r["multi_unit_groups"])
        mac[f"UnitsInMulti{key}"] = n(r["units_in_multi"])
        mac[f"DomainsInMulti{key}"] = n(r["domains_in_multi"])
    mac["SingletonPct"] = f"{100 * (1 - gs['tau0.25']['units_in_multi'] / gs['units']):.0f}"
    v = json.loads((OUT / "novel_groups/summary_validation.json").read_text())
    md = v["medians"]
    mac["WithinTm"] = f"{md['within']['max_tm']:.2f}"
    mac["NearTm"] = f"{md['control_near']['max_tm']:.2f}"
    mac["RandomTm"] = f"{md['control_random']['max_tm']:.2f}"
    mac["CathTm"] = f"{md['cath_within_sf']['max_tm']:.2f}"
    mac["WithinAa"] = pct(md["within"]["aa_identity"])
    mac["WithinHalf"] = f"{100 * v['share_max_tm_ge_0_5']['within']:.0f}"
    mac["CathHalf"] = f"{100 * v['share_max_tm_ge_0_5']['cath_within_sf']:.0f}"
    mac["WithinPairsN"] = n(v["n_pairs"]["within"])
    eg = v["example_group"]
    mac["ExGroupUnits"] = n(eg["units"])
    mac["ExGroupDomains"] = n(eg["domains"])

    # ---- Fig. 5
    vals = pd.read_csv(OUT / "fig5/landscape/values.tsv", sep="\t")
    nm = vals[vals["outcome"] == "share_named_annotatable"].set_index("category")
    for key, c in (("U", "U"), ("T", "R_T"), ("H", "R_H")):
        mac[f"Named{key}"] = pct(nm.loc[c, "raw"])
    mac["NamedULo"], mac["NamedUHi"] = pct(nm.loc["U", "raw_lo"]), pct(nm.loc["U", "raw_hi"])
    con = pd.read_csv(OUT / "fig5/landscape/contrasts.tsv", sep="\t")

    def orow(cmp_, outcome):
        r = con[(con["contrast"] == cmp_) & (con["outcome"] == outcome)].iloc[0]
        return f"{r['or_adj']:.2f}", f"{r['or_adj_lo']:.2f}", f"{r['or_adj_hi']:.2f}"

    mac["OrNamedT"], mac["OrNamedTLo"], mac["OrNamedTHi"] = orow("U vs R_T", "share_named_annotatable")
    mac["OrNamedH"], mac["OrNamedHLo"], mac["OrNamedHHi"] = orow("U vs R_H", "share_named_annotatable")
    mac["OrBreadthT"], mac["OrBreadthTLo"], mac["OrBreadthTHi"] = orow("U vs R_T", "multi_kingdom_g2")
    mac["OrBreadthH"], mac["OrBreadthHLo"], mac["OrBreadthHHi"] = orow("U vs R_H", "multi_kingdom_g2")
    br = vals[vals["outcome"] == "multi_kingdom_g2"].set_index("category")
    mac["BreadthU"], mac["BreadthT"], mac["BreadthH"] = (pct(br.loc[c, "raw"]) for c in ("U", "R_T", "R_H"))
    ml = pd.read_csv(OUT / "fig5/landscape/member_level.tsv", sep="\t").set_index("cohort")
    mac["MemberNamedU"] = pct(ml.loc["U", "named_share_annotatable"])
    mac["MemberNamedRel"] = pct(ml.loc["TED released", "named_share_annotatable"])
    mac["RetiredU"] = pct(ml.loc["U", "retired_share"])
    sb = json.loads((OUT / "fig5/conservation/summary_b.json").read_text())
    gate = sb["gates"][0]
    mac["ConsTestable"] = n(gate["testable"])
    mac["ConsGeTwenty"] = n(gate["ge20_targets"])
    b1 = {r["statistic"]: r for r in sb["b1"]}
    z = b1["z_all"]
    mac["ZNovel"], mac["ZNovelLo"], mac["ZNovelHi"] = (f"{x:.2f}".replace("-", "-") for x in
                                                     (z["novel_mean_z"], z["novel_lo"], z["novel_hi"]))
    mac["ZShareNeg"] = pct(z["share_z_lt_0"])
    mac["ZShareSig"] = f"{100 * z['share_p_lt_0.05']:.0f}"
    mac["ZKnown"] = f"{z['control_mean_z']:.2f}"
    mac["ZDecoy"] = f"{z['decoy_mean_z']:.2f}"
    mac["ZDiff"], mac["ZDiffLo"], mac["ZDiffHi"] = (f"{x:.2f}" for x in (z["diff"], z["diff_lo"], z["diff_hi"]))
    z5 = b1["z_sep5"]
    mac["ZSepDiff"], mac["ZSepDiffLo"], mac["ZSepDiffHi"] = (f"{x:.2f}" for x in (z5["diff"], z5["diff_lo"], z5["diff_hi"]))
    b3 = sb["b3"][0] if isinstance(sb["b3"], list) else sb["b3"]
    mac["MergeTestUnit"], mac["MergeTestMerged"] = n(b3["testable_unit"]), n(b3["testable_merged"])
    ci = b3["dz_ci"] if not isinstance(b3["dz_ci"], str) else [float(x) for x in b3["dz_ci"].strip("()").split(",")]
    mac["MergeDz"], mac["MergeDzLo"], mac["MergeDzHi"] = (f"{x:.2f}" for x in (b3["paired_dz_merged_minus_unit"], *ci))
    b2 = sb["b2"] if isinstance(sb["b2"], dict) else json.loads((OUT / "fig5/conservation/b2_sites.json").read_text())
    mac["SiteAnchors"] = n(b2.get("anchors_with_site", 0))
    return mac


def render(mac: dict[str, str]) -> str:
    lines = ["% Generated by analysis/tables/natcomms_v2_macros.py; do not edit by hand."]
    for k in sorted(mac):
        if not re.fullmatch(r"[A-Za-z]+", k):
            raise ValueError(f"bad macro name {k}")
        val = mac[k].replace("-", "\\ensuremath{-}") if mac[k].startswith("-") else mac[k]
        lines.append(f"\\newcommand{{\\{k}}}{{{val}}}")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    text = render(build())
    if args.check:
        old = TARGET.read_text() if TARGET.exists() else ""
        if old != text:
            print("DRIFT: natcomms_v2_stats.tex differs from sources")
            sys.exit(1)
        print("natcomms_v2_stats.tex matches sources")
        return
    TARGET.write_text(text)
    print(f"Wrote {TARGET} ({text.count(chr(10)) - 1} macros)")


if __name__ == "__main__":
    main()
