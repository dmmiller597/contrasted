#!/usr/bin/env python3
"""E2: property-first accounting of TED's superfamily-unclassified domains (aggregate tables only, runs locally).

Re-orders the WS2 fate partition by domain property.  Every unclassified domain (121,851,827; TED v1.1 baseline) has
one fate (ContrasTED / Foldseek-only / TED topology / protocol stage) and three properties from the TED summary:
number of secondary-structure elements (nSSE), mean pLDDT and number of residues.  The question is how many
well-formed domains (nSSE >= 6 and mean pLDDT >= 70) there are and where they end up.

Inputs are the aggregate tables written by analysis/natcomms_v3/ws2_quality.py, ws1_gain_quality.py and ws6_mda_context.py;
per-domain arrays are not available here.  What is exact and what is bounded:

  * nSSE < 6 per fate           exact   (sse_cutoffs.tsv, cross-checked with the nSSE histogram bins)
  * mean pLDDT < 70 per fate    exact   (pLDDT histogram bins 0-50 + 50-70, cross-checked with the rounded share)
  * nres < 50 per fate          exact   (nres histogram bins), but not jointly with the other two properties
  * (nSSE < 6 or pLDDT < 70)    only as a share rounded to 4 decimals per fate, hence +-0.00005 * N per fate; the total
                                over all fates is exact (mda_by_fate.tsv, 62,838,732)
  So the split of the non-small domains into "pLDDT < 70" and "well-formed" is exact only in total and approximate per fate.

usage: uv run --frozen --no-sync python analysis/natcomms_v4/e2_property_partition.py
"""

import json
import math
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
V3 = ROOT / "outputs" / "natcomms_v3"
OUT = ROOT / "outputs" / "natcomms_v4" / "e2_property_partition"
MACROS = ROOT / "_contrasted-manuscript" / "resources" / "generated" / "natcomms_v3_stats.tex"

UNIVERSE = 121_851_827
TOTAL_DOMAINS = 296_093_143
TED_V11_SF = 174_241_316
CONTRASTED = 12_379_247
SMALL_TOTAL = 57_754_051
SHARE_ROUNDING = 0.00005  # shares in partition_quality.tsv are written with %.4f

# Grouped outcomes (code lists).  Order is the order of the summary table.
GROUPS = [
    ("ContrasTED superfamily", [1]),
    ("Foldseek-only superfamily", [2]),
    ("TED v1.1 topology only (Foldseek T)", [3]),
    ("TED v1.1 topology only (Foldclass T)", [4]),
    ("HomCheck T-seed, no superfamily", [5]),
    ("Protocol (a): fails globularity / nSSE filter", [10]),
    ("Protocol (b): fails pLDDT80 >= 90", [11]),
    ("Protocol (b'): not scored, rep mean pLDDT < 72", [12]),
    ("Matches a PDB chain (c)", [20]),
    ("Matches structure library (d)", [21]),
    ("Library: clustered with library (g)", [24]),
    ("Library: second library search (h)", [25]),
    ("Library: final embedding + TM-align (i)", [26]),
    ("High symmetry (e)", [22]),
    ("Low domain quality (f)", [23]),
    ("Novel-fold candidates (j)", [27]),
]
COMBINED = [
    ("Superfamily from ContrasTED or Foldseek (1-2)", [1, 2]),
    ("Fig 4a group: divergent relative / TED topology (1-5)", [1, 2, 3, 4, 5]),
    ("Fig 4a group: quality / model failure (a,b,b',f)", [10, 11, 12, 23]),
    ("TED v1.1 topology only, both (3-4)", [3, 4]),
    ("Protocol pLDDT filters, (b)+(b')", [11, 12]),
    ("Structure library, all stages (d)+(g)+(h)+(i)", [21, 24, 25, 26]),
    ("Any known structure: PDB + library (c,d,g,h,i)", [20, 21, 24, 25, 26]),
    ("Symmetry or low domain quality (e)+(f)", [22, 23]),
    ("All protocol filters before structure matching (a,b,b',e,f)", [10, 11, 12, 22, 23]),
]
CLASSES = ["small_lt6sse", "ge6sse_plddt_lt70", "well_formed"]


def read(path):
    return pd.read_csv(path, sep="\t")


def macro_values():
    text = MACROS.read_text()
    return {k: v for k, v in re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", text)}


def build_fate_table():
    quality = read(V3 / "ws2_v11" / "partition_quality.tsv").set_index("code")
    counts = read(V3 / "ws2_v11" / "partition_counts.tsv").set_index("code")
    bins = read(V3 / "ws2_v11" / "partition_quality_bins.tsv")
    cuts = read(V3 / "ws7" / "small_domains" / "sse_cutoffs.tsv")
    cuts["group"] = cuts["group"].astype(str)
    cuts6 = cuts[cuts["cutoff"] == 6].set_index("group")

    rows = []
    for code, q in quality.iterrows():
        n = int(q["domains"])
        b = bins[bins["code"] == code]

        def bin_sum(prop, hi_max):
            sel = b[(b["property"] == prop) & (b["bin_hi"] <= hi_max)]
            return int(sel["domains"].sum())

        small = int(cuts6.loc[str(code), "domains_below"])
        assert int(cuts6.loc[str(code), "domains"]) == n
        assert int(cuts6.loc[str(code), "missing_nsse"]) == 0
        small_bins = bin_sum("nsse", 6)
        plddt_lt70 = bin_sum("plddt", 70)
        nres_lt50 = bin_sum("nres", 50)
        for prop in ("plddt", "nsse", "nres"):
            assert int(b[b["property"] == prop]["domains"].sum()) == n, (code, prop)
        s_union = float(q["share_plddt_lt70_or_nsse_lt6"])
        s_small = float(q["share_nsse_lt6"])
        s_plddt = float(q["share_plddt_lt70"])
        # exact marginals must agree with the rounded shares within rounding
        assert small == small_bins, (code, small, small_bins)
        assert abs(small - n * s_small) <= n * SHARE_ROUNDING + 1, code
        assert abs(plddt_lt70 - n * s_plddt) <= n * SHARE_ROUNDING + 1, code
        # union bounds: Frechet bounds from the exact marginals, and the rounding of the 4-decimal share
        lo = max(small, plddt_lt70, math.ceil(n * (s_union - SHARE_ROUNDING)))
        hi = min(small + plddt_lt70, n, math.floor(n * (s_union + SHARE_ROUNDING)))
        point = min(max(round(n * s_union), lo), hi)
        rows.append({
            "code": code, "bucket": q["bucket"], "domains": n,
            "small": small, "plddt_lt70": plddt_lt70, "nres_lt50": nres_lt50,
            "union_point": point, "union_lo": lo, "union_hi": hi, "share_union_rounded": s_union,
        })
    fate = pd.DataFrame(rows).set_index("code")
    assert counts.loc[fate.index, "domains"].tolist() == fate["domains"].tolist()
    return fate


# ---------------------------------------------------------------------- RESULTS.md
def _n(x):
    return f"{int(round(x)):,}"


def _ap(x, h):
    """Approximate count rounded to the first digit its half-width h leaves meaningful."""
    unit = 10 ** math.ceil(math.log10(max(h, 1)))
    return f"~{round(x / unit) * unit:,.0f}"


def _pc(x, d=2):
    return f"{x:.{d}f}%"


def _md(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def write_results(repro, fate, summary, sens, mid_total, wf_total, union_exact, offset, sum_point):
    S = summary.set_index("outcome")
    c, fs = S.loc["ContrasTED superfamily"], S.loc["Foldseek-only superfamily"]
    fst, fct = S.loc["TED v1.1 topology only (Foldseek T)"], S.loc["TED v1.1 topology only (Foldclass T)"]
    top = S.loc["TED v1.1 topology only, both (3-4)"]
    novel, known = S.loc["Novel-fold candidates (j)"], S.loc["Any known structure: PDB + library (c,d,g,h,i)"]
    lib, pdb = S.loc["Structure library, all stages (d)+(g)+(h)+(i)"], S.loc["Matches a PDB chain (c)"]
    a, b = S.loc["Protocol (a): fails globularity / nSSE filter"], S.loc["Protocol pLDDT filters, (b)+(b')"]
    qual = S.loc["Fig 4a group: quality / model failure (a,b,b',f)"]
    sym = S.loc["Symmetry or low domain quality (e)+(f)"]
    sf = S.loc["Superfamily from ContrasTED or Foldseek (1-2)"]
    tot = S.loc["all unclassified"]
    hw = lambda r, k: (r[f"{k}_domains_hi"] - r[f"{k}_domains_lo"]) / 2  # noqa: E731

    answer = [
        f"**Of {wf_total / 1e6:.1f} million well-formed unclassified domains (>= 6 SSEs, mean pLDDT >= 70), ContrasTED places {_pc(c['wf_pct'])} "
        f"({_ap(c['wf_domains'], hw(c, 'wf'))}) in a superfamily and Foldseek alone another {_pc(fs['wf_pct'])} ({_ap(fs['wf_domains'], hw(fs, 'wf'))}); {_pc(top['wf_pct'])} carry only a TED v1.1 "
        f"topology; {_pc(known['wf_pct'])} match a known structure (PDB chain {_pc(pdb['wf_pct'])}, library {_pc(lib['wf_pct'])}); "
        f"{_pc(novel['wf_pct'])} ({_ap(novel['wf_domains'], hw(novel, 'wf'))}) are novel-fold candidates.**",
        f"**Of the {SMALL_TOTAL / 1e6:.1f} million small (< 6 SSE) domains, ContrasTED places {_pc(c['small_pct'])} ({_n(c['small_domains'])}), Foldseek alone "
        f"{_pc(fs['small_pct'])}, {_pc(top['small_pct'])} carry only a TED topology (Foldclass T {_pc(fct['small_pct'])}), {_pc(a['small_pct'])} fail the protocol's "
        f"globularity/nSSE filter, {_pc(known['small_pct'])} match a known structure and {_n(novel['small_domains'])} ({_pc(novel['small_pct'], 3)}) are novel-fold candidates.**",
        f"**Denominator: the ContrasTED rate is {_pc(c['all_pct'])} of all unclassified, {_pc(c['wf_pct'])} of well-formed and {_pc(c['small_pct'])} of small domains, so the headline "
        f"rate hardly depends on the choice (half of the 12.38 M gains, {_pc(c['pct_of_outcome_small'], 1)}, are small domains, as is {_pc(100 * SMALL_TOTAL / UNIVERSE, 1)} of the pool); "
        f"what changes is the remainder: novel-fold share {_pc(novel['all_pct'])} -> {_pc(novel['wf_pct'])} (still below 1%), known-structure match {_pc(known['all_pct'], 1)} -> "
        f"{_pc(known['wf_pct'], 1)}, Foldclass-T-only {_pc(fct['all_pct'], 1)} -> {_pc(fct['wf_pct'], 1)}.**",
    ]

    out = [f"- {line}" for line in answer]
    out += ["", "# E2: property-first partition of TED's unclassified domains", ""]
    out += ["Counts marked ~ are approximate (rounded to the digits their rounding interval supports); the exact-integer point estimates are in the tables. Generated by `analysis/natcomms_v4/e2_property_partition.py` from aggregate tables only (nothing fetched, nothing under `analysis/` or "
            "`outputs/natcomms_v3/` modified). Every number below is in a TSV next to this file: `reproduction_check.tsv`, `fate_properties.tsv`, "
            "`property_first.tsv`, `summary.tsv`, `nres_sensitivity.tsv`, `nres_sensitivity_by_fate.tsv`.", ""]

    out += ["## 0. Reproduction check (all pass)", "",
            _md(["check", "expected", "computed", "pass"],
                [[r.check, f"{r.expected:,.1f}" if float(r.expected) % 1 else _n(r.expected),
                  f"{r.computed:,.1f}" if float(r.computed) % 1 else _n(r.computed), "pass" if r["pass"] else "FAIL"]
                 for _, r in repro.iterrows()]), "",
            f"The exact count of unclassified domains with < 6 SSEs or pLDDT < 70 is {_n(union_exact)} ({_pc(100 * union_exact / UNIVERSE, 3)}), "
            f"from `ws6/mda_by_fate.tsv`. That file also produces the manuscript macro, so the macro match is a consistency check, not an independent one; the independent "
            f"re-derivation from the per-fate rounded shares gives {_n(sum_point['small'] + sum_point['mid'])}, {_n(abs(offset['mid']))} lower, inside the rounding interval.", ""]

    out += ["## 1. Property-first table per fate", "",
            f"Classes: small = < 6 SSEs (exact per fate); pLDDT<70 = >= 6 SSEs and mean pLDDT < 70 (approximate per fate); well-formed = >= 6 SSEs and mean pLDDT >= 70 "
            f"(approximate per fate). Only the three totals are exact: small {_n(SMALL_TOTAL)}, pLDDT<70 {_n(mid_total)}, well-formed {_n(wf_total)}. "
            f"Approximate counts are N x the 4-decimal share, half-width +-0.00005 N (column +-); the point estimates sum to {_n(sum_point['wf'])} "
            f"well-formed, {_n(offset['wf'])} above the exact total.", ""]
    rows = []
    for code, f in fate.iterrows():
        rows.append([code, f["bucket"], _n(f["domains"]), _n(f["small"]), _n(f["mid_point"]), _n(f["wf_point"]),
                     _n((f["wf_hi"] - f["wf_lo"]) / 2), _pc(100 * f["small"] / f["domains"], 1), _pc(100 * f["wf_point"] / f["domains"], 1)])
    rows.append(["all", "all unclassified", _n(UNIVERSE), _n(SMALL_TOTAL), _n(mid_total), _n(wf_total), "exact", _pc(100 * SMALL_TOTAL / UNIVERSE, 1),
                 _pc(100 * wf_total / UNIVERSE, 1)])
    out += [_md(["code", "fate", "domains", "< 6 SSE (exact)", ">= 6 SSE, pLDDT < 70 (approx.)", "well-formed (approx.)", "+-", "% small", "% well-formed"], rows), ""]

    g2, g3 = sens["gains_two_criteria_point"], sens["gains_three_criteria_exact"]
    out += ["### The 50-residue criterion", "",
            f"Well-formed here uses two criteria (>= 6 SSEs, pLDDT >= 70). The manuscript's globular-like set adds nres >= 50, which cannot be applied per fate "
            f"(the residue-count histogram is not joint with the other two properties). Only the ContrasTED fate has the three-criterion count: {_n(g3)} (exact, "
            f"`ws1_v11/gain_quality.tsv`) against {_n(g2)} +-{_n((sens['gains_two_criteria_hi'] - sens['gains_two_criteria_lo']) / 2)} on two criteria. "
            f"The discrepancy is {_n(sens['gains_wf_but_nres_lt50_point'])} domains ({_n(sens['gains_wf_but_nres_lt50_lo'])}-{_n(sens['gains_wf_but_nres_lt50_hi'])}), "
            f"{_pc(100 * sens['gains_wf_but_nres_lt50_point'] / g2)} of the two-criterion set and {_pc(100 * sens['anchor_rate_wf_among_nres_lt50'])} of the "
            f"{_n(sens['gains_nres_lt50_exact'])} ContrasTED domains with < 50 residues. Applying that rate to the other fates' nres < 50 counts (ASSUMPTION, not a "
            f"measurement) would remove about {_n(sens['anchor_estimate_drop_non_contrasted'])} more domains from the well-formed class "
            f"({_n(sens['anchor_estimate_drop_all_fates'])} in total, {_pc(100 * sens['anchor_estimate_drop_all_fates'] / wf_total)} of {_n(wf_total)}). "
            f"The only bound that needs no assumption is min(nres < 50, well-formed) per fate, which sums to {_n(sens['hard_upper_bound_on_drop_all_fates'])} "
            f"and is uninformative. Under the anchor assumption the ContrasTED share of the three-criterion well-formed set is "
            f"{_pc(100 * g3 / (wf_total - sens['anchor_estimate_drop_all_fates']))}, against {_pc(c['wf_pct'])} on two criteria. Per-fate numbers: `nres_sensitivity_by_fate.tsv`.", ""]

    out += ["## 2. Grouped outcomes", "",
            "Percentages are of each class total (exact denominators: small " + _n(SMALL_TOTAL) + ", well-formed " + _n(wf_total) + "). Approximate-count columns carry the "
            "summed worst-case rounding half-width; percentages are reliable to +-0.01 percentage points or better (largest group half-width "
            + _pc(max(100 * hw(r, 'wf') / wf_total for _, r in summary.iterrows() if r['kind'] != 'total'), 3) + " of the well-formed total). "
            "Fate codes (a)-(j) of the protocol are cluster-level: a domain takes the fate of its S50 cluster representative, while the property classes are the "
            "domain's own, so e.g. (a) well-formed means a well-formed domain whose representative failed the globularity/nSSE filter.", ""]
    rows = []
    for _, r in summary.iterrows():
        rows.append([r["outcome"] if r["kind"] != "combined" else f"*{r['outcome']}*", _n(r["small_domains"]), _pc(r["small_pct"]),
                     _n(r["mid_domains"]), _n(r["wf_domains"]), _n(hw(r, "wf")) if r["kind"] != "total" else "exact", _pc(r["wf_pct"]),
                     _pc(r["all_pct"]), _pc(r["pct_of_outcome_well_formed"], 1)])
    out += [_md(["outcome (italics = sums of the rows above)", "small, exact", "% of small", ">= 6 SSE, pLDDT<70 (approx.)", "well-formed (approx.)", "+-",
                 "% of well-formed", "% of all unclassified (fate-first)", "% of outcome that is well-formed"], rows), "",
            "The HomCheck T-seed row (code 5, 1,311 domains) is not part of 'TED topology only'; Fig 4a counts it in the divergent-relative group, as here. "
            "Library stages: (d) first search, (g) clustered with library members, (h) second library search, (i) final embedding + TM-align step.", ""]

    out += ["## 3. Does the property-first view change a conclusion?", "",
            f"- ContrasTED placement rate: {_pc(c['all_pct'], 2)} of all unclassified, {_pc(c['wf_pct'], 2)} of well-formed, {_pc(c['small_pct'], 2)} of small. No change to the "
            f"headline rate. ContrasTED and the pool are similarly small-domain-heavy ({_pc(c['pct_of_outcome_small'], 1)} against {_pc(100 * SMALL_TOTAL / UNIVERSE, 1)}), "
            f"so the {_n(c['small_domains'])} small-domain gains do not distort the rate; they do mean that about half of the gains are not well-formed domains.",
            f"- Superfamily from ContrasTED or Foldseek: {_pc(sf['all_pct'])} of all, {_pc(sf['wf_pct'])} of well-formed. Foldseek-only is much more concentrated in well-formed domains "
            f"({_pc(fs['pct_of_outcome_well_formed'], 1)} of its {_n(fs['all_domains'])}) than ContrasTED ({_pc(c['pct_of_outcome_well_formed'], 1)}).",
            f"- Novel-fold candidates: {_n(novel['all_domains'])} domains, {_pc(novel['all_pct'], 3)} of all unclassified, {_pc(novel['wf_pct'], 3)} of well-formed "
            f"({_n(novel['wf_domains'])} +-{_n(hw(novel, 'wf'))}; {_pc(novel['pct_of_outcome_well_formed'], 1)} of the candidates are well-formed). The share roughly doubles "
            f"because the denominator is halved, and is still below 1%.",
            f"- Known-structure matches (PDB + library) are the largest block among well-formed domains: {_n(known['wf_domains'])} ({_pc(known['wf_pct'], 1)}) against "
            f"{_pc(known['all_pct'], 1)} fate-first, because they are almost all well-formed ({_pc(known['pct_of_outcome_well_formed'], 1)}).",
            f"- 'Quality / model failure' (a, b, b', f) falls from {_pc(qual['all_pct'], 1)} to {_pc(qual['wf_pct'], 1)} of the denominator but does not vanish: "
            f"{_n(qual['wf_domains'])} well-formed domains (by their own SSE count and pLDDT) sit under a representative that failed a protocol filter, so for these the failure is inherited from the cluster "
            f"representative (and for (a) may be a packing or radius-of-gyration failure), not a property of the domain. "
            f"Of these, (a) is {_n(a['wf_domains'])} and the pLDDT filters (b)+(b') {_n(b['wf_domains'])}.",
            f"- Foldclass-T-only shrinks from {_pc(fct['all_pct'], 1)} to {_pc(fct['wf_pct'], 1)} ({_pc(fct['pct_of_outcome_well_formed'], 1)} of those domains are well-formed); "
            f"Foldseek-T-only is {_pc(fst['wf_pct'], 1)} of well-formed ({_pc(fst['pct_of_outcome_well_formed'], 1)} of its domains).",
            f"- Symmetry plus low domain quality: {_n(sym['wf_domains'])} well-formed domains ({_pc(sym['wf_pct'], 2)}).", ""]

    out += ["## 4. Assumptions", "",
            "1. Well-formed = nSSE >= 6 and domain mean pLDDT >= 70 (the manuscript's globular-like minus the 50-residue criterion). Same property arrays as the manuscript "
            "(TED summary props, store order).",
            f"2. Per-fate union (nSSE < 6 or pLDDT < 70) = round(N x share_plddt_lt70_or_nsse_lt6) from `partition_quality.tsv` (4 decimals), clamped to the Frechet bounds from the exact "
            f"marginals; for ContrasTED also capped by the exact three-criterion non-globular count {_n(CONTRASTED - sens['gains_three_criteria_exact'])}. Half-width +-0.00005 N per fate. Totals are exact.",
            "3. Summed intervals are worst-case (errors added, not combined in quadrature).",
            "4. Percentages use exact class totals as denominators; the per-fate points over-sum the well-formed class by "
            f"{_n(offset['wf'])} ({_pc(100 * offset['wf'] / wf_total, 4)}), so well-formed percentages over all fate rows sum to {_pc(100 * sum_point['wf'] / wf_total, 3)}.",
            "5. Protocol fates 10-27 are cluster-level and inherited from the S50 representative; fate precedence (ContrasTED > Foldseek-only > TED topology > protocol stage) "
            "is as in WS2 and unchanged. Code 10 also covers packing and radius-of-gyration failures, not only nSSE.",
            "6. 'TED topology only' = codes 3 (Foldseek T) and 4 (Foldclass T); code 5 (HomCheck T-seed, 1,311) is listed on its own. 'Library, all stages' = (d), (g), (h), (i).",
            "7. The 50-residue sensitivity for non-ContrasTED fates applies the ContrasTED rate and is an assumption.", ""]

    out += ["## 5. Not computable locally", "",
            "- The exact per-fate split of the non-small domains into low-pLDDT and well-formed (needs `props_*.npy` and `domain_bucket.npy` on Robin; only the totals are exact here).",
            "- The three-criterion (nres >= 50) well-formed count per fate other than ContrasTED, and the joint distribution of nres with nSSE and pLDDT.",
            "- Cluster-level counts (how many novel-fold clusters have a well-formed representative or are mostly well-formed members); the tables hold domain counts only.",
            "- Whether the well-formed share changes with a pLDDT cut other than 70 (the bins give < 50, < 70, < 80, < 90 per fate, so those could be added, but the union with nSSE < 6 would again be approximate).", ""]
    (OUT / "RESULTS.md").write_text("\n".join(out) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fate = build_fate_table()
    mda = read(V3 / "ws6" / "mda_by_fate.tsv").set_index("group")
    gain = read(V3 / "ws1_v11" / "gain_quality.tsv").set_index("metric")["value"]
    cuts = read(V3 / "ws7" / "small_domains" / "sse_cutoffs.tsv")
    summary_json = json.loads((V3 / "ws2_v11" / "partition_summary.json").read_text())
    counts_all = read(V3 / "ws2_v11" / "partition_counts.tsv")
    macros = macro_values()

    union_exact = int(mda.loc["unclassified_incomplete_nsse_lt6_or_plddt_lt70", "domains"])
    small_exact_total = int(cuts[(cuts["group"] == "unclassified") & (cuts["cutoff"] == 6)]["domains_below"].iloc[0])
    mid_total = union_exact - small_exact_total
    wf_total = UNIVERSE - union_exact

    # Three-criterion information that exists for the ContrasTED fate only
    g3 = int(gain["globular_like"])
    gains_a = int(gain["nsse_lt6"])
    gains_b = int(gain["plddt_lt70"])
    gains_c = int(gain["nres_lt50"])
    gains_abc = CONTRASTED - g3  # exact: domains failing at least one of the three criteria
    f1 = fate.loc[1]
    assert int(gain["gains"]) == CONTRASTED == f1["domains"]
    assert gains_a == f1["small"] and gains_b == f1["plddt_lt70"] and gains_c == f1["nres_lt50"]
    assert int(mda.loc["contrasted_gains_non_globular", "domains"]) == gains_abc
    # the two-criterion union is contained in the three-criterion union
    fate.loc[1, "union_hi"] = min(int(f1["union_hi"]), gains_abc)
    fate.loc[1, "union_point"] = min(int(f1["union_point"]), gains_abc)
    f1 = fate.loc[1]

    # ------------------------------------------------------------------ reproduction checks
    repro = []

    def check(name, expected, computed, tol=0, note=""):
        ok = abs(computed - expected) <= tol
        repro.append({"check": name, "expected": expected, "computed": computed, "pass": ok, "note": note})

    check("fates sum to unclassified universe", UNIVERSE, int(fate["domains"].sum()), note="partition_counts codes 1-27")
    check("partition_summary.json universe", UNIVERSE, int(summary_json["universe"]))
    check("TED v1.1 SF + unclassified = 296,093,143", TOTAL_DOMAINS,
          int(counts_all[counts_all["code"] == 0]["domains"].iloc[0]) + int(fate["domains"].sum()),
          note=f"TED v1.1 superfamily {TED_V11_SF:,} (code 0)")
    check("ContrasTED fate", CONTRASTED, int(fate.loc[1, "domains"]), note="partition_counts / partition_quality")
    check("ContrasTED fate = gains in gain_quality.tsv", CONTRASTED, int(gain["gains"]))
    check("< 6 SSEs, unclassified (sse_cutoffs, group 'unclassified')", SMALL_TOTAL, small_exact_total)
    check("< 6 SSEs, sum of per-fate counts", SMALL_TOTAL, int(fate["small"].sum()))
    check("< 6 SSEs, mda_by_fate unclassified_nsse_lt6", SMALL_TOTAL, int(mda.loc["unclassified_nsse_lt6", "domains"]))
    check("< 6 SSEs share rounds to 47.4%", 47.4, round(100 * small_exact_total / UNIVERSE, 1))
    check("macro VtFragUnclassM (57.8 M)", float(macros["VtFragUnclassM"]), round(small_exact_total / 1e6, 1))
    check("macro VtFragUnclassPct (47.4)", float(macros["VtFragUnclassPct"]), round(100 * small_exact_total / UNIVERSE, 1))
    check("macro VtFewSsePct (47.4)", float(macros["VtFewSsePct"]), round(100 * small_exact_total / UNIVERSE, 1))
    for tag, code in (("Contrasted", 1), ("FsT", 3), ("FcT", 4), ("Globularity", 10)):
        n_small = int(fate.loc[code, "small"])
        check(f"macro VtFrag{tag}M ({macros['VtFrag' + tag + 'M']} M, code {code})", float(macros[f"VtFrag{tag}M"]), round(n_small / 1e6, 1))
        check(f"macro VtFrag{tag}Pct ({macros['VtFrag' + tag + 'Pct']}%, code {code})", float(macros[f"VtFrag{tag}Pct"]),
              round(100 * n_small / int(fate.loc[code, "domains"]), 1))
    check("< 6 SSEs or pLDDT < 70: macro VtFragIncompleteM (62.8 M)", float(macros["VtFragIncompleteM"]),
          round(union_exact / 1e6, 1), note=f"exact count {union_exact:,} from mda_by_fate.tsv")
    check("< 6 SSEs or pLDDT < 70: macro VtFragIncompletePct (51.6)", float(macros["VtFragIncompletePct"]),
          round(100 * union_exact / UNIVERSE, 1))
    # independent re-derivation of the union total from the per-fate rounded shares
    est_total = int(fate["union_point"].sum())
    repro.append({"check": "union total re-derived from rounded per-fate shares (sum of N*share)", "expected": union_exact,
                  "computed": est_total, "pass": bool(fate["union_lo"].sum() <= union_exact <= fate["union_hi"].sum()),
                  "note": f"exact total lies inside the summed rounding interval [{int(fate['union_lo'].sum()):,}, "
                          f"{int(fate['union_hi'].sum()):,}]"})
    check("pLDDT < 70, ContrasTED: bins vs gain_quality", int(gain["plddt_lt70"]), int(f1["plddt_lt70"]))
    check("mda_by_fate nsse_ge6 + nsse_lt6 = universe", UNIVERSE,
          int(mda.loc["unclassified_nsse_lt6", "domains"] + mda.loc["unclassified_nsse_ge6", "domains"]))
    repro = pd.DataFrame(repro)
    repro.to_csv(OUT / "reproduction_check.tsv", sep="\t", index=False)

    # ------------------------------------------------------------------ per-fate property-first table
    fate["mid_point"] = fate["union_point"] - fate["small"]
    fate["mid_lo"] = fate["union_lo"] - fate["small"]
    fate["mid_hi"] = fate["union_hi"] - fate["small"]
    fate["wf_point"] = fate["domains"] - fate["union_point"]
    fate["wf_lo"] = fate["domains"] - fate["union_hi"]
    fate["wf_hi"] = fate["domains"] - fate["union_lo"]
    assert (fate[["mid_lo", "wf_lo", "mid_point", "wf_point"]] >= 0).all().all()

    sum_point = {"small": int(fate["small"].sum()), "mid": int(fate["mid_point"].sum()), "wf": int(fate["wf_point"].sum())}
    offset = {"mid": sum_point["mid"] - mid_total, "wf": sum_point["wf"] - wf_total}
    assert sum_point["small"] == SMALL_TOTAL
    # The exact total must lie inside the summed bounds
    assert fate["mid_lo"].sum() <= mid_total <= fate["mid_hi"].sum()
    assert fate["wf_lo"].sum() <= wf_total <= fate["wf_hi"].sum()

    names = {"small_lt6sse": "small", "ge6sse_plddt_lt70": "mid", "well_formed": "wf"}
    long_rows = []
    for code, f in fate.iterrows():
        for cls in CLASSES:
            key = names[cls]
            if key == "small":
                point, lo, hi, exact = int(f["small"]), int(f["small"]), int(f["small"]), True
            else:
                point, lo, hi, exact = int(f[f"{key}_point"]), int(f[f"{key}_lo"]), int(f[f"{key}_hi"]), False
            long_rows.append({
                "code": code, "bucket": f["bucket"], "property_class": cls, "domains": point, "domains_lo": lo, "domains_hi": hi,
                "exact": exact, "fate_domains": int(f["domains"]), "share_of_fate": point / int(f["domains"]),
            })
    for cls, total in zip(CLASSES, (SMALL_TOTAL, mid_total, wf_total)):
        long_rows.append({"code": "ALL", "bucket": "all unclassified", "property_class": cls, "domains": total, "domains_lo": total,
                          "domains_hi": total, "exact": True, "fate_domains": UNIVERSE, "share_of_fate": total / UNIVERSE})
    long = pd.DataFrame(long_rows)
    long.to_csv(OUT / "property_first.tsv", sep="\t", index=False, float_format="%.6f")

    wide = fate.reset_index()[["code", "bucket", "domains", "small", "plddt_lt70", "nres_lt50", "share_union_rounded", "union_point",
                                "union_lo", "union_hi", "mid_point", "mid_lo", "mid_hi", "wf_point", "wf_lo", "wf_hi"]]
    wide.to_csv(OUT / "fate_properties.tsv", sep="\t", index=False)

    # ------------------------------------------------------------------ grouped outcomes
    denom = {"small": SMALL_TOTAL, "mid": mid_total, "wf": wf_total}
    summary_rows = []

    def add_group(label, codes, kind):
        sub = fate.loc[codes]
        row = {"kind": kind, "outcome": label, "codes": ",".join(str(c) for c in codes), "all_domains": int(sub["domains"].sum())}
        for key in ("small", "mid", "wf"):
            if key == "small":
                point = int(sub["small"].sum())
                lo = hi = point
            else:
                point, lo, hi = int(sub[f"{key}_point"].sum()), int(sub[f"{key}_lo"].sum()), int(sub[f"{key}_hi"].sum())
            row[f"{key}_domains"] = point
            row[f"{key}_domains_lo"] = lo
            row[f"{key}_domains_hi"] = hi
            row[f"{key}_pct"] = 100 * point / denom[key]
            row[f"{key}_pct_lo"] = 100 * lo / denom[key]
            row[f"{key}_pct_hi"] = 100 * hi / denom[key]
        row["all_pct"] = 100 * row["all_domains"] / UNIVERSE
        row["pct_of_outcome_well_formed"] = 100 * row["wf_domains"] / row["all_domains"]
        row["pct_of_outcome_small"] = 100 * row["small_domains"] / row["all_domains"]
        summary_rows.append(row)

    for label, codes in GROUPS:
        add_group(label, codes, "fate")
    for label, codes in COMBINED:
        add_group(label, codes, "combined")
    summary = pd.DataFrame(summary_rows)
    total_row = {"kind": "total", "outcome": "all unclassified", "codes": "all", "all_domains": UNIVERSE, "all_pct": 100.0}
    for key, total in (("small", SMALL_TOTAL), ("mid", mid_total), ("wf", wf_total)):
        total_row.update({f"{key}_domains": total, f"{key}_domains_lo": total, f"{key}_domains_hi": total, f"{key}_pct": 100.0,
                          f"{key}_pct_lo": 100.0, f"{key}_pct_hi": 100.0})
    total_row["pct_of_outcome_well_formed"] = 100 * wf_total / UNIVERSE
    total_row["pct_of_outcome_small"] = 100 * SMALL_TOTAL / UNIVERSE
    summary = pd.concat([summary, pd.DataFrame([total_row])], ignore_index=True)
    summary.to_csv(OUT / "summary.tsv", sep="\t", index=False, float_format="%.4f")

    # ------------------------------------------------------------------ sensitivity to the 50-residue criterion
    f1 = fate.loc[1]
    sens = {
        "gains_two_criteria_point": int(f1["wf_point"]), "gains_two_criteria_lo": int(f1["wf_lo"]), "gains_two_criteria_hi": int(f1["wf_hi"]),
        "gains_three_criteria_exact": g3,
    }
    sens["gains_wf_but_nres_lt50_point"] = sens["gains_two_criteria_point"] - g3
    sens["gains_wf_but_nres_lt50_lo"] = sens["gains_two_criteria_lo"] - g3
    sens["gains_wf_but_nres_lt50_hi"] = sens["gains_two_criteria_hi"] - g3
    sens["gains_nres_lt50_exact"] = gains_c
    # hard bound on the effect of nres < 50 in each fate: at most min(nres < 50, well-formed) domains drop out
    fate["nres_drop_max"] = fate[["nres_lt50", "wf_hi"]].min(axis=1)
    sens["hard_upper_bound_on_drop_all_fates"] = int(fate["nres_drop_max"].sum())
    # anchor-based estimate: apply the ContrasTED rate (two-criterion well-formed domains with < 50 residues, as a share of
    # all domains with < 50 residues) to every fate.  This is an ASSUMPTION, not a measurement.
    rate = sens["gains_wf_but_nres_lt50_point"] / gains_c
    sens["anchor_rate_wf_among_nres_lt50"] = rate
    fate["nres_drop_anchor"] = fate["nres_lt50"] * rate
    sens["anchor_estimate_drop_all_fates"] = int(round(fate["nres_drop_anchor"].sum()))
    sens["anchor_estimate_drop_non_contrasted"] = int(round(fate.drop(index=1)["nres_drop_anchor"].sum()))
    sens["offset_sum_point_minus_exact_mid"] = offset["mid"]
    sens["offset_sum_point_minus_exact_wf"] = offset["wf"]
    sens["mid_total_exact"] = mid_total
    sens["wf_total_exact"] = wf_total
    sens["union_total_exact"] = union_exact
    pd.DataFrame([{"quantity": k, "value": v} for k, v in sens.items()]).to_csv(OUT / "nres_sensitivity.tsv", sep="\t", index=False)
    fate[["bucket", "nres_lt50", "wf_point", "nres_drop_max", "nres_drop_anchor"]].reset_index().to_csv(
        OUT / "nres_sensitivity_by_fate.tsv", sep="\t", index=False, float_format="%.1f")

    # ------------------------------------------------------------------ console report
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(repro.to_string(index=False))
    print()
    print(wide.to_string(index=False))
    print()
    show = summary[["kind", "outcome", "all_domains", "all_pct", "small_domains", "small_pct", "mid_domains", "mid_pct",
                    "wf_domains", "wf_pct", "wf_pct_lo", "wf_pct_hi", "pct_of_outcome_well_formed"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
    print()
    print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in sens.items()})
    print("sum of point estimates:", sum_point, "exact totals:", {"mid": mid_total, "wf": wf_total}, "offset:", offset)
    write_results(repro, fate, summary, sens, mid_total, wf_total, union_exact, offset, sum_point)
    assert repro["pass"].all(), "reproduction check failed"


if __name__ == "__main__":
    main()
