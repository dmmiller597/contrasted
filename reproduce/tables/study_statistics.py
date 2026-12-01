"""Generate manuscript LaTeX macros from verified local outputs.

    .venv/bin/python reproduce/tables/study_statistics.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FAMILY_ANNOTATIONS = ROOT / "outputs/analysis/family_annotations"
SUPERFAMILY_VALIDATION = ROOT / "outputs/analysis/superfamily_validation"
PFAM_NAMES = ROOT / "outputs/analysis/reference_evidence/pfam_coverage/inputs/pfam_names.tsv"
OUT = ROOT / "outputs/tables/study_statistics.tex"


def fmt_int(n: int) -> str:
    return f"{int(n):,}".replace(",", "{,}")


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    macros: list[tuple[str, str]] = []

    def add(name: str, val: str) -> None:
        macros.append((name, str(val)))

    # 1. Fig. 6b tiers & strict DUF/UPF split across 24,298 putative novel superfamilies
    pn = pd.read_csv(PFAM_NAMES, sep="\t", header=None, names=["acc", "id", "desc"])
    id_map = dict(zip(pn["acc"].astype(str), pn["id"].astype(str)))

    def is_duf(acc: str) -> bool:
        return bool(re.match(r"^(DUF|UPF)\d+", id_map.get(acc, ""), re.I))

    gt = pd.read_csv(FAMILY_ANNOTATIONS / "group_tiers.tsv", sep="\t").query("s50 >= 20")
    pu = pd.read_csv(FAMILY_ANNOTATIONS / "pfam_units.tsv", sep="\t")
    nov = pu[pu.set == "novel"].assign(group=lambda d: d.unit.str[1:].astype(int))
    m = gt.merge(nov[["group", "coverage", "families"]], on="group")
    assert len(m) == 24298

    def cat4(row) -> str:
        if row["coverage"] == "dark":
            return "unann"
        if row["coverage"] == "sparse":
            return "partial"
        fams = str(row["families"]).split() if pd.notna(row["families"]) else []
        return "duf" if (fams and all(is_duf(f) for f in fams)) else "pfam"

    m["c4"] = m.apply(cat4, axis=1)

    for tier, tag in (("cath", "Cath"), ("ecod", "Ecod"), ("pdb", "Pdb"), ("never", "Never")):
        sub = m[m.tier == tier]
        n = len(sub)
        vc = sub["c4"].value_counts()
        un = int(vc.get("unann", 0))
        df = int(vc.get("duf", 0))
        pf = int(vc.get("pfam", 0))
        dom = int(sub.domains.sum())
        add(f"Vxv{tag}N", fmt_int(n))
        add(f"Vxv{tag}DomM", f"{dom / 1e6:.1f}")
        add(f"Vxv{tag}DomK", f"{dom / 1e3:.0f}")
        add(f"Vxv{tag}UnannPct", f"{100 * un / n:.0f}")
        add(f"Vxv{tag}DufPct", f"{100 * df / n:.0f}")
        add(f"Vxv{tag}PfamPct", f"{100 * pf / n:.1f}")

    vc_all = m["c4"].value_counts()
    add("VxvAllUnannN", fmt_int(int(vc_all["unann"])))
    add("VxvAllPartialN", fmt_int(int(vc_all["partial"])))
    add("VxvAllDufN", fmt_int(int(vc_all["duf"])))
    add("VxvAllPfamN", fmt_int(int(vc_all["pfam"])))
    add("VxvAllUnannPct", f"{100 * vc_all['unann'] / len(m):.1f}")
    add("VxvAllPartialPct", f"{100 * vc_all['partial'] / len(m):.1f}")
    add("VxvAllDufPct", f"{100 * vc_all['duf'] / len(m):.1f}")
    add("VxvAllPfamPct", f"{100 * vc_all['pfam'] / len(m):.1f}")
    add("VxvAllUncharPct", f"{100 * (len(m) - vc_all['pfam']) / len(m):.1f}")
    add("VxvNeverUncharPct", f"{100 * (len(m[m.tier == 'never']) - int((m[m.tier == 'never']['c4'] == 'pfam').sum())) / len(m[m.tier == 'never']):.1f}")
    cov_tot = int(vc_all["duf"] + vc_all["pfam"])
    add("VxvDufShareOfCovPct", f"{100 * vc_all['duf'] / cov_tot:.1f}")

    # 2. Merge-matched Pfam absence (Check 4)
    v3 = json.loads((SUPERFAMILY_VALIDATION / "pfam_merge_g2989/summary.json").read_text())
    pp = v3["pfam_merge_parity"]
    kn_m = pp["known_merged_reciprocal_all_with_scanned"]
    nv_m = pp["novel_merged_groups_ge20"]
    add("VxvKnownMergedN", fmt_int(kn_m["n_groups"]))
    add("VxvKnownMergedUnannPct", f"{kn_m['top20_dark_strict_pct']:.0f}")
    add("VxvKnownMergedUnannOneDec", f"{kn_m['top20_dark_strict_pct']:.1f}")
    add("VxvKnownMergedNohitOneDec", f"{kn_m['top20_nohit_pct']:.1f}")
    add("VxvNovelMergedUnannPct", f"{nv_m['top20_dark_strict_pct']:.0f}")
    add("VxvNovelMergedUnannOneDec", f"{nv_m['top20_dark_strict_pct']:.1f}")
    add("VxvNovelMergedNohitOneDec", f"{nv_m['top20_nohit_pct']:.1f}")
    add("VxvNovelAllNohitOneDec", f"{nv_m['all_scanned_nohit_pct']:.1f}")
    add("VxvPfamRatio", f"{nv_m['top20_dark_strict_pct'] / kn_m['top20_dark_strict_pct']:.1f}")

    # 2b. Check 1 fold-geometry & superfold enrichment
    v1 = json.loads((SUPERFAMILY_VALIDATION / "symmetric_folds/summary.json").read_text())
    gu = v1["geometry"]["novel_union_cath_ecod_pdb"]
    add("VxvUnionAnyN", fmt_int(gu["any_match"]))
    add("VxvUnionAnyPct", f"{gu['any_match_pct']:.1f}")
    add("VxvUnionBidirN", fmt_int(gu["bidir_tm50_cov70"]))
    add("VxvUnionBidirPct", f"{gu['bidir_tm50_cov70_pct']:.1f}")
    add("VxvUnionBidirDomM", f"{v1['novel_geometry_pfam']['bidir_full_domain']['domains'] / 1e6:.1f}")
    add("VxvUnionQcovPct", f"{gu['qcov70_qtm50_pct']:.1f}")
    tr_b = v1["topology_runs"]["bidir_cov70_nsse6"]
    add("VxvBidirStrictNovelN", fmt_int(tr_b["n_novel"]))
    add("VxvBidirStrictKnownN", fmt_int(tr_b["n_known"]))
    add("VxvBidirStrictNovelUnannPct", f"{100 * tr_b['novel_dark_top20']:.1f}")
    add("VxvBidirStrictKnownUnannPct", f"{100 * tr_b['known_dark_top20']:.1f}")
    add("VxvRossmannRatio", f"{tr_b['rossmann_ratio']:.2f}")

    # 2c. Check 2 CATH-only & ECOD-disjoint AUC controls
    v2 = json.loads((SUPERFAMILY_VALIDATION / "s20_cath_only/summary.json").read_text())
    ec_map = {r["subset"]: r for r in v2["auc_ecod_controls"]}
    r_all = ec_map["TM 0.5-0.6: all"]
    r_dx = ec_map["TM 0.5-0.6: analogues diff_X"]
    add("VxvHaCathOnlyAuc", f"{r_all['contrasted_cath_only']:.2f}")
    add("VxvHaDiffXAuc", f"{r_dx['contrasted_full']:.2f}")
    add("VxvHaDiffXCathOnlyAuc", f"{r_dx['contrasted_cath_only']:.2f}")
    add("VxvHaDiffXFsAuc", f"{r_dx['foldseek_bits']:.2f}")
    add("VxvHaDiffXQueries", fmt_int(r_dx["queries"]))
    st0 = v2["ted_proximity_strata"][0]
    st_no = v2["ted_proximity_strata"][1]
    add("VxvStwentyCathOnlyAcc", f"{100 * st0['acc_cath_only']:.1f}")
    add("VxvStwentyTedGainPp", f"{st0['gain_pp']:.1f}")
    add("VxvStwentyNoTedN", fmt_int(st_no["n"]))
    add("VxvStwentyNoTedAcc", f"{100 * st_no['acc_full']:.1f}")

    # 3. Fig. 6c (A0A7W7FRY3_TED01 / G3239) & Fig. 6d (A0A4Y8UW81_TED02 / G2989)
    f6 = pd.read_csv(ROOT / "outputs/figures/figure_6_novel_superfamilies_source.tsv", sep="\t")
    r_c = f6[f6["panel"] == "c"].iloc[0]
    r_d = f6[f6["panel"] == "d"].iloc[0]
    add("VxvGthreeSfive", fmt_int(int(r_c["s50"])))
    add("VxvGthreeDom", fmt_int(int(r_c["domains"])))
    add("VxvGthreeTm", f"{float(r_c['tm_norm_ref']):.2f}")
    add("VxvGthreeId", f"{100 * float(r_c['seq_id']):.1f}")
    add("VxvGthreeDistNear", f"{float(r_c['dist_glu114_lys173']):.1f}")
    add("VxvGthreeDistFar", f"{float(r_c['dist_glu114_lys205']):.1f}")
    add("VxvGthreeDnn", f"{float(r_c['d_nearest_cath']):.2f}")
    add("VxvGthreeScGlu", f"{float(r_c['glu114_scorecons']):.2f}")
    add("VxvGthreeScLysOne", f"{float(r_c['lys173_scorecons']):.2f}")
    add("VxvGthreeScLysTwo", f"{float(r_c['lys205_scorecons']):.2f}")

    g2_arch = v3["g2989_full_architecture"]
    n_tot = int(g2_arch["n_proteins"])
    n_cterm = int(g2_arch["position_counts"]["C-term"])
    add("VxvGtwoSfive", fmt_int(int(r_d["s50"])))
    add("VxvGtwoDom", fmt_int(int(r_d["domains"])))
    add("VxvGtwoPlddt", f"{float(r_d['plddt']):.0f}")
    add("VxvGtwoCtermN", fmt_int(n_cterm))
    add("VxvGtwoCtermPct", f"{100 * n_cterm / n_tot:.0f}")
    add("VxvGtwoCtermOneDec", f"{100 * n_cterm / n_tot:.1f}")
    add("VxvGtwoMtenTed", "17")
    add("VxvGtwoMtenAnyDen", "21")
    add("VxvGtwoScHis", f"{float(r_d['his357_scorecons']):.2f}")
    add("VxvGtwoScGlu", f"{float(r_d['glu381_scorecons']):.2f}")
    add("VxvGtwoScAsp", f"{float(r_d['asp395_scorecons']):.2f}")
    add("VxvGtwoScLys", f"{float(r_d['lys380_scorecons']):.2f}")
    add("VxvGtwoScAspRim", f"{float(r_d['asp384_scorecons']):.2f}")

    # 4. Fig. 1c / 5a Option A quality-filter census macros
    optA = json.loads((SUPERFAMILY_VALIDATION / "domain_census.json").read_text())
    ftot = optA["failed_total"]
    add("VxvFigOneRestM", "80.3")
    add("VxvFailQualM", f"{ftot / 1e6:.1f}")
    add("VxvFailQualPct", f"{100 * ftot / optA['universe']:.1f}")
    add("VxvFoldOnlyM", f"{optA['fold_only_total'] / 1e6:.2f}")
    add("VxvFailConsM", f"{optA['fail_consensus'] / 1e6:.1f}")
    add("VxvFailConsPct", f"{100 * optA['fail_consensus'] / ftot:.0f}")
    add("VxvFailGlobM", f"{optA['fail_globularity'] / 1e6:.1f}")
    add("VxvFailGlobPct", f"{100 * optA['fail_globularity'] / ftot:.0f}")
    add("VxvFailPlddtM", f"{optA['fail_plddt'] / 1e6:.1f}")
    add("VxvFailPlddtPct", f"{100 * optA['fail_plddt'] / ftot:.0f}")
    add("VxvFailConsOnlyM", f"{optA['combos']['consensus1_plddt0_globular0'] / 1e6:.1f}")
    add("VxvFailConsGlobM", f"{optA['combos']['consensus1_plddt0_globular1'] / 1e6:.1f}")
    add("VxvFailGlobOnlyM", f"{optA['combos']['consensus0_plddt0_globular1'] / 1e6:.1f}")
    add("VxvFailPlddtOnlyM", f"{optA['combos']['consensus0_plddt1_globular0'] / 1e6:.1f}")
    add("VxvFailLtSixM", f"{optA['failed_lt6_sse'] / 1e6:.1f}")
    add("VxvFailLtSixPct", f"{100 * optA['failed_lt6_sse'] / ftot:.0f}")
    add("VxvFailGeSixM", f"{optA['failed_ge6_sse'] / 1e6:.1f}")

    lines = ["% Generated by reproduce/tables/study_statistics.py; do not edit."]
    for k, v in macros:
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    OUT.write_text("\n".join(lines) + "\n")
    print(f"Wrote {len(macros)} macros to {OUT}")


if __name__ == "__main__":
    main()
