"""Write the number macros that the manuscript and supplement use.

Every macro is computed from a deposited summary under outputs/ (the data bundle),
except a few fixed constants whose source is recorded below. Output goes to the
macro files the manuscript \\inputs, under outputs/tables/.
The additional study statistics come from reproduce/tables/study_statistics.py and
reproduce/figures/supplementary_figure_6_tedlh.py.

    python reproduce/tables/manuscript_macros.py           # write the macro files
    python reproduce/tables/manuscript_macros.py --check   # compare with the files on disk
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
GEN = ROOT / "outputs/tables/statistics"

# Values whose inputs are not in the data bundle, with their source.
CONSTANTS = {
    # Size of the TED precision sample (lines of ted_precision/data/sample.tsv).
    "VfGSample": 240_000,
    # Fig. 3e candidates eligible at d <= 0.25 (structure_example_candidates/eligibility_cascade.tsv).
    "VfExEligible": 190,
    # Foldseek bit-score AUC for homologue/analogue pairs at TM-score 0.5-0.6 (within_fold.py on
    # within_fold_homology/a1_pairs_with_distances.tsv.gz).
    "VfHaAucFs": "0.71",
    # Discovery-protocol run parameters (reproduce/clustering/supplement/protocol_as_run.md).
    "NnSFiftyClustersM": "10.3",
    "NnUnits": 7_021_343,
    "NnTedlhHmms": 934_186,
    "NnEcodEntries": 456_394,
    "NnPdbEntries": 324_204,
}


def n(x: float) -> str:
    """Integer with LaTeX thousands separators."""
    return f"{int(round(x)):,}".replace(",", "{,}")


def mil(x: float, d: int = 1) -> str:
    return f"{x / 1e6:.{d}f}"


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}"


def tsv(path: Path, **kw) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", **kw)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def benchmark_summary() -> dict[str, str]:
    """Fig. 2b pair sample (outputs/cath_s20/embedding_quality)."""
    s = read_json(OUT / "cath_s20/embedding_quality/figure2_statistics.json")
    return {"PairNPairs": n(s["n_pairs"]), "PairNTopologies": str(s["n_topologies"])}


def remote_homology() -> dict[str, str]:
    """Midnight-zone pairs (Fig. 3c)."""
    p = tsv(OUT / "analysis/sequence_structure/midnight_zone/pairs_annotated.tsv", usecols=["class", "aa_id_shorter"], low_memory=False)
    ident = p.loc[p["class"].isin(["co_tonly", "chft_tonly"]), "aa_id_shorter"].dropna()
    return {"MidPooledLtTwenty": pct((ident < 0.2).mean())}


def annotation_gains() -> dict[str, str]:
    """TED label sets, gains and baseline reconciliation (Fig. 1c, Fig. 5)."""
    v3 = OUT / "analysis/annotation_gains"
    sets = tsv(v3 / "label_sets.tsv")
    level = {(r.set, r.level): int(r.domains) for r in sets.itertuples(index=False)}
    v11 = {k: level[("TED v1.1", k)] for k in ("H", "T_fs", "T_fc", "none")}
    store = sum(v11.values())
    q = dict(tsv(v3 / "ted_v1_1/gain_quality.tsv").iloc[:, :2].itertuples(index=False))
    union_q = dict(tsv(v3 / "original_baseline/gain_quality.tsv").iloc[:, :2].itertuples(index=False))
    gains = q["gains"]
    views = tsv(v3 / "ted_v1_1/gains_summary.tsv").set_index("view")
    summary, no_helix = views.loc["v4.4"], views.loc["excl_1_20_5"]
    r = tsv(v3 / "ted_v1_1/baseline_reconciliation.tsv").set_index("baseline")
    assert r.loc["v11", "gains"] == gains and r.loc["union", "gains"] == union_q["gains"]
    return {
        "VtStore": n(store),
        "VtTedHExact": n(v11["H"]),
        "VtLsCovBefore": pct(v11["H"] / store),
        "VtGains": n(gains),
        "VtGlobularM": mil(q["globular_like"], 2),
        "VtHelixPct": pct(q["single_helix_1_20_5"] / gains),
        "VtSfGain": n(summary["sf_with_gain"]),
        "VtTopTen": pct(summary["top10_share_gain"]),
        "VtTopTenGlob": pct(q["top10_sf_share_globular_like"]),
        "VtTopTenNoHelix": pct(no_helix["top10_share_gain"]),
        "VtGini": f"{summary['gini_gain']:.2f}",
        "VtGiniNoHelix": f"{no_helix['gini_gain']:.2f}",
        "VtSfTwoFold": n(summary["sf_fold_change_ge2"]),
        "VtSfAbsent": n(summary["sf_ted_h0_populated"]),
        "VtSfAbsentDomains": n(summary["domains_in_ted_h0_sfs"]),
        "VtLsCovAfter": pct((v11["H"] + level[("TED v1.1 + ContrasTED", "H_contrasted")]) / store),
        "VtUniverse": n(r.loc["v11", "universe"]),
        "VtUnionUniverse": n(r.loc["union", "universe"]),
        "VtUnionGains": n(r.loc["union", "gains"]),
        "VtUnionGlobularM": mil(union_q["globular_like"], 2),
        "VtUnionTedHExact": n(r.loc["union", "ted_superfamily"]),
        "VtReconVoneUniverse": n(r.loc["v1", "universe"]),
        "VtReconVoneGains": n(r.loc["v1", "gains"]),
        "VtReconVoneTedH": n(r.loc["v1", "ted_superfamily"]),
    }


def assignment_evidence() -> dict[str, str]:
    """S20 benchmark, within-fold evaluation and evidence classes (Figs. 2, 3)."""
    a = tsv(OUT / "analysis/sequence_structure/benchmark_summaries/method_accuracy.tsv").set_index("key")
    b = tsv(OUT / "analysis/sequence_structure/benchmark_summaries/quartile_accuracy_source.tsv")
    a1 = read_json(OUT / "analysis/reference_evidence/within_fold_homology/a1_summary.json")
    bin_05_06 = next(b for b in a1["tm_bins_test"] if b["bin"] == "[0.5, 0.6)")
    e8 = tsv(OUT / "analysis/assignment_quality/benchmark_evidence/e8_evidence_classes.tsv")
    e8 = e8[e8.subset == "all"].set_index(["group", "quantity"])
    return {
        "VfTestN": n(b[(b.key == "ccl_ted") & (b.quartile == "all")].n.item()),
        "VfAccFull": f"{a.loc['ccl_ted', 'all']:.1f}",
        "VfAccFoldseekSens": f"{a.loc['foldseek_sens', 'all']:.1f}",
        "VfTrainCath": n(len((ROOT / "data/cath_s20_split/train_ids.txt").read_text().split())),
        "VfHaAuc": f"{bin_05_06['auc_d_trained']:.2f}",
        "VfHaAucFs": CONSTANTS["VfHaAucFs"],
        "VfHaQueries": n(a1["n_test_queries"]),
        "VfHaTopologies": n(a1["n_test_topologies"]),
        "VfHaPairs": n(a1["n_test_pairs"]),
        "VfEvN": n(e8.loc[("agreed", "share_of_queries")].n),
        "VfGSample": n(CONSTANTS["VfGSample"]),
        "VfExEligible": n(CONSTANTS["VfExEligible"]),
    }


def conformal_calibration() -> dict[str, str]:
    """Conformal calibration (Fig. 2d)."""
    d = OUT / "analysis/model_evaluation/conformal"
    known, withheld = tsv(d / "known_prod_s40.tsv"), tsv(d / "withheld_h50.tsv")
    at_cutoff = read_json(d / "final.json")["at_cutoff"]  # written by validation/conformal/evaluate_risk.py
    return {
        "CfPrec": pct(at_cutoff["known"]["precision"]),
        "CfRecall": pct(at_cutoff["known"]["coverage"]),
        "CfAbsentAssignedN": str(at_cutoff["absent"]["assigned"]),
        "CfAbsentRate": pct(at_cutoff["absent"]["rate"]),
        "CfKnownN": n(len(known)),
        "CfAbsentN": n(len(withheld)),
        "CfAbsentSf": str(withheld["true_sf"].nunique()),
    }


def functional_evidence() -> dict[str, str]:
    """Functional sites, EC agreement, first superfamilies and the L. donovani case (Fig. 4)."""
    v7 = OUT / "analysis/functional_evidence"
    out = {}
    for tag, path in (("Cat", v7 / "active_sites/e1b_summary.tsv"), ("Site", v7 / "functional_sites/e1b_summary.tsv")):
        t = tsv(path).set_index("group")
        out[f"Fq{tag}CoDiff"] = f"{t.loc['gain_co_ct', 'difference']:.2f}"
        out[f"Fq{tag}AgDiff"] = f"{t.loc['agreed_control', 'difference']:.2f}"
    e = tsv(v7 / "enzyme_classes/e11_summary.tsv")
    for analysis, name in (("ec3_agreement", "Three"), ("ec4_agreement", "Four")):
        r = e[(e.analysis == analysis) & (e.query_set == "ContrasTED additions") & (e.band == "all")].iloc[0]
        out[f"FqEc{name}CoDiff"] = f"{r['diff']:.2f}"
    buckets = tsv(OUT / "analysis/model_evaluation/groups_bucket_counts.tsv", index_col=0)
    human = buckets.loc["Human, reviewed proteins"]
    out["FqHumanBefore"] = f"{100 * human['b0'] / human.sum():.1f}"
    out["FqHumanAfter"] = f"{100 * (human['b0'] + human['b1']) / human.sum():.1f}"
    e6 = tsv(v7 / "first_assignments/summary.tsv")
    for group, name in (("human_reviewed", "Human"), ("ntd", "Ntd")):
        rows = e6[e6.group == group]
        out[f"Fq{name}First"] = n(rows.first_sf.sum())
        out[f"Fq{name}NoSf"] = n(rows.no_hit_proteins.sum())
    ldon = e6[(e6.group == "ntd") & (e6.species.astype(str) == "2559")]  # Leishmania donovani
    out["FqLdonFirst"] = n(ldon.first_sf.sum())
    out["FqLdonNoSf"] = n(ldon.no_hit_proteins.sum())
    tm = (v7 / "usb1_example/tm_ld.txt").read_text()
    out["FqCaseTm"] = f"{min(float(x) for x in re.findall(r'TM-score= ([0-9.]+)', tm)):.2f}"
    out["FqCaseId"] = f"{100 * float(re.search(r'Seq_ID=n_identical/n_aligned= ([0-9.]+)', tm).group(1)):.0f}"
    return out


def superfamily_discovery() -> dict[str, str]:
    """TED census, discovery pool and novel-superfamily protocol (Figs. 1, 5, 6)."""
    v9 = OUT / "analysis/superfamily_discovery"
    fd = read_json(v9 / "fig_data.json")
    u = fd["paper"]["universe"]
    total, unclassified, after = u["total"], u["unclassified"], u["after"]
    pool, pool_sf = u["pool_total"], u["pool_with_ted_v11_superfamily"]
    outcomes = tsv(v9 / "pool_outcomes.tsv")
    known_outside = outcomes[~outcomes.in_universe].set_index("cat").domains["known"]
    ts = read_json(v9 / "tseed_precedent.json")
    tier2 = fd["s2"]["0.35"]["tiers_by_s50"]["2"]
    report20 = next(r for r in fd["report"] if r["min_s50"] == 20)
    return {
        "NnTotalM": mil(total),
        "NnTotalMRound": f"{total / 1e6:.0f}",
        "NnUnclassMRound": f"{unclassified / 1e6:.0f}",
        "NnContrastedM": mil(after["ContrasTED superfamily"]),
        "NnFoldseekSfM": mil(after["Foldseek superfamily"]),
        "NnFoldseekSfPct": pct(after["Foldseek superfamily"] / unclassified),
        "NnPoolUnclassM": mil(after["Discovery pool (in unclassified)"]),
        "NnPool": n(pool),
        "NnPoolM": mil(pool),
        "NnPoolTedSf": n(pool_sf),
        "NnPoolTedSfM": mil(pool_sf),
        "NnPoolTedSfKnownPct": pct(known_outside / pool_sf, 0),
        "NnTseedPassM": mil(ts["tseeds_pass_filters"], 2),
        "NnPoolTedTopoM": mil(ts["pool_ted_topology"]["foldseek"] + ts["pool_ted_topology"]["foldclass"]),
        "NnEcodEntries": n(CONSTANTS["NnEcodEntries"]),
        "NnPdbEntries": n(CONSTANTS["NnPdbEntries"]),
        "NnSFiftyClustersM": CONSTANTS["NnSFiftyClustersM"],
        "NnUnits": n(CONSTANTS["NnUnits"]),
        "NnTedlhHmms": n(CONSTANTS["NnTedlhHmms"]),
        "NnFoldPairsM": f"{fd['s1']['unique_fold_pairs'] / 1e6:.0f}",
        "NnMergeClusters": n(fd["s2"]["0.35"]["clusters"]),
        "NnClusters": n(tier2["clusters"]),
        "NnClustersDomainsM": mil(tier2["domains"]),
        "NnStepThreeReps": n(fd["s3"]["representatives"]),
        "NnKnownClusters": n(fd["s4c"]["known"]),
        "NnNovelGroups": n(fd["s4d"]["novel_groups"]),
        "NnNovelTwenty": n(report20["novel_superfamilies"]),
        "NnNovelDomainsTwentyM": mil(report20["novel_domains"]),
        "NnPurityLinks": n(read_json(v9 / "purity.json")["reciprocal"]["links"]),
    }


def benchmark_evaluation() -> dict[str, str]:
    """Sparse superfamilies, sequence-invisible queries, structural support, species (Figs. 2-4)."""
    q1 = tsv(OUT / "analysis/model_evaluation/identity_quartiles.tsv")
    q1 = q1[q1.quartile == "Q1"].set_index("model")
    e10 = tsv(OUT / "analysis/functional_evidence/sequence_detectability/e10_by_detectability.tsv").set_index(["tier", "model"])
    hard = ("seq_prof_fail", "ContrasTED")
    out = {
        "NtSparseContrasted": f"{q1.loc['ContrasTED', 'acc']:.1f}",
        "NtSparseFoldseekSens": f"{q1.loc['Foldseek (sensitive)', 'acc']:.1f}",
        "NtSeqFailN": str(int(e10.loc[("seq_fails", "ContrasTED"), "n"])),
        "NtHardN": str(int(e10.loc[hard, "n"])),
        "NtHardContrasted": f"{e10.loc[hard, 'acc']:.1f}",
        "NtHardFoldseek": f"{e10.loc[('seq_prof_fail', 'Foldseek (sensitive)'), 'acc']:.1f}",
    }
    # Structural or profile support for 1,000 sampled ContrasTED-only midnight-zone domains (Fig. 3b).
    tiers = tsv(OUT / "analysis/functional_evidence/assignment_tiers/e2_tiers_by_domain.tsv")
    tiers = tiers[(tiers["class"] == "co_tonly") & tiers.globular_like & tiers.ptier.notna()]
    assert len(tiers) == 1000
    structure = tiers.tier.isin(["gate", "relaxed_e", "lower_rank", "exhaustive_only"])
    out["NtSupportAll"] = pct((structure | (tiers.ptier == "gate_same_sf")).mean())
    sp = tsv(OUT / "analysis/model_evaluation/species_coverage_v11.tsv")
    before, after = 100 * sp.b0 / sp.n, 100 * (sp.b0 + sp.b1) / sp.n
    for kingdom, name in (("Bacteria", "Bact"), ("Archaea", "Arch"), ("Eukaryota", "Euk")):
        k = sp.superkingdom == kingdom
        out[f"Nt{name}MedBefore"] = f"{before[k].median():.1f}"
        out[f"Nt{name}MedAfter"] = f"{after[k].median():.1f}"
    out["NtSpecies"] = n(sp.superkingdom.isin(["Bacteria", "Archaea", "Eukaryota"]).sum())
    return out


FILES = {
    "benchmark_summary": benchmark_summary,
    "remote_homology": remote_homology,
    "annotation_gains": annotation_gains,
    "assignment_evidence": assignment_evidence,
    "conformal_calibration": conformal_calibration,
    "functional_evidence": functional_evidence,
    "superfamily_discovery": superfamily_discovery,
    "benchmark_evaluation": benchmark_evaluation,
}


def render(macros: dict[str, str]) -> str:
    body = "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(macros.items()))
    return "% Generated by reproduce/tables/manuscript_macros.py; do not edit.\n" + body


def defined(path: Path) -> dict[str, str]:
    pattern = r"\\newcommand\{\\([A-Za-z]+)\}\{((?:[^{}]|\{[^{}]*\})*)\}"
    return dict(re.findall(pattern, path.read_text())) if path.exists() else {}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="Compare with the macro files on disk.")
    args = parser.parse_args()
    outputs = {name: build() for name, build in FILES.items()}
    if args.check:
        mismatches = [
            f"{name}: \\{key} = {value} (on disk: {defined(GEN / f'{name}.tex').get(key)})"
            for name, macros in outputs.items()
            for key, value in macros.items()
            if defined(GEN / f"{name}.tex").get(key) != value
        ]
        total = sum(map(len, outputs.values()))
        print(f"{total - len(mismatches)} of {total} macros match", *mismatches, sep="\n")
        return 1 if mismatches else 0
    GEN.mkdir(parents=True, exist_ok=True)
    for name, macros in outputs.items():
        (GEN / f"{name}.tex").write_text(render(macros))
    print(f"Wrote {sum(map(len, outputs.values()))} macros to {len(outputs)} files in {GEN}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
