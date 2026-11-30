#!/usr/bin/env python3
"""E1: does ContrasTED discriminate analogues from homologues at TED scale?

Local, read-only on every input. Question: when ContrasTED upgrades a TED domain from
topology-only to a CATH superfamily, is it choosing among several superfamilies of the
topology, or are the upgrades trivial (single-superfamily topologies, or always the
largest superfamily)? And is a ContrasTED call better than Foldseek's rank-1 hit without
the E <= 0.01 gate?

Inputs (all existing files, none modified):
  outputs/natcomms_figures_2026-10-29/ws_b_ted_precision/{tables/domains_annotated.tsv.gz,
      data/sample.tsv, data/ted_info.tsv, data/inventory.json, data/gene3d_vocabulary.tsv,
      tables/agreement.tsv}
  outputs/natcomms_v2/ted_expansion/{sample_states.tsv, gene3d_tonly_v11.tsv}
  data/cath-domain-sf-list-c123-v4_4.txt

Outputs: outputs/natcomms_v4/e1_analogue_discrimination/*.tsv, summary.json

  uv run --frozen --no-sync python analysis/natcomms_v4/e1_analogue_discrimination.py

Bootstrap: 2,000 resamples of proteins (`accession`), default_rng(0) re-created for every
table (so each table is reproducible alone). Where several estimates share a table, they
are computed on the same resampled proteins (paired).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
WSB = REPO / "outputs/natcomms_figures_2026-10-29/ws_b_ted_precision"
V2 = REPO / "outputs/natcomms_v2/ted_expansion"
CATH_LIST = REPO / "data/cath-domain-sf-list-c123-v4_4.txt"
OUT = REPO / "outputs/natcomms_v4/e1_analogue_discrimination"
N_BOOT = 2000
SEED = 0
CHUNK = 200

UPGRADE_STATES = ("T_fs", "T_fc", "none")  # TED v1.1 state of an "upgrade" candidate
BINS = [("1", 1, 1), ("2-4", 2, 4), ("5-19", 5, 19), (">=20", 20, 10**9)]
SUMMARY: dict = {}
META: dict = {}
TT: dict = {}
NAN_DRAWS: list = []


# ----------------------------------------------------------------------------- helpers


def topo(code: pd.Series) -> pd.Series:
    """Topology (C.A.T) of a CATH code; '' stays ''."""
    return code.where(code == "", code.str.split(".").str[:3].str.join("."))


def bin_of(n: pd.Series) -> pd.Series:
    out = pd.Series("NA", index=n.index, dtype=object)
    for name, lo, hi in BINS:
        out[(n >= lo) & (n <= hi)] = name
    return out


def boot(
    df: pd.DataFrame,
    num_cols: list[str],
    den_col: str,
    *,
    weight: str | None = None,
    stratum: str | None = None,
    unit: str = "accession",
) -> dict:
    """Ratio-of-sums point estimates and paired percentile CIs over resampled proteins.

    num_cols are 0/1 (or counts) columns; each estimate is sum(w*num)/sum(w*den).
    `unit` clusters rows (all rows of a protein move together). With `stratum`,
    units are resampled within each stratum (stratified bootstrap) and `weight`
    carries the stratum's population weight per row.

    Returns {col: (point, lo, hi, draws)} and, via pairs, differences are computed by
    the caller from the draws (same resample for every column).
    """
    w = df[weight].to_numpy(float) if weight else np.ones(len(df))
    strat = df[stratum].to_numpy() if stratum else np.zeros(len(df), dtype=int)
    cols = {c: df[c].to_numpy(float) * w for c in num_cols}
    cols["__den__"] = df[den_col].to_numpy(float) * w
    key = pd.DataFrame({"s": strat, "u": df[unit].to_numpy()})
    codes = key.groupby(["s", "u"], sort=True).ngroup().to_numpy()
    n_units = codes.max() + 1
    agg = {c: np.bincount(codes, weights=v, minlength=n_units) for c, v in cols.items()}
    unit_s = pd.Series(strat).groupby(codes).first().to_numpy()
    rng = np.random.default_rng(SEED)
    draws = {c: np.zeros(N_BOOT) for c in agg}
    done = 0
    while done < N_BOOT:
        m = min(CHUNK, N_BOOT - done)
        acc = {c: np.zeros(m) for c in agg}
        for s in np.unique(unit_s):
            pos = np.flatnonzero(unit_s == s)
            idx = pos[rng.integers(0, len(pos), (m, len(pos)))]
            for c, a in agg.items():
                acc[c] += a[idx].sum(axis=1)
        for c in agg:
            draws[c][done : done + m] = acc[c]
        done += m
    den_pt = agg["__den__"].sum()
    res = {}
    for c in num_cols:
        pt = agg[c].sum() / den_pt if den_pt > 0 else np.nan
        with np.errstate(invalid="ignore", divide="ignore"):
            dr = draws[c] / draws["__den__"]
        NAN_DRAWS.append(int(np.isnan(dr).sum()))
        res[c] = (pt, *np.nanquantile(dr, [0.025, 0.975]), dr) if np.isfinite(dr).any() else (pt, np.nan, np.nan, dr)
    return res


def ci(res: dict, col: str) -> tuple[float, float, float]:
    return res[col][0], res[col][1], res[col][2]


def diff_ci(res: dict, a: str, b: str) -> tuple[float, float, float]:
    d = res[a][3] - res[b][3]
    return res[a][0] - res[b][0], *np.nanquantile(d, [0.025, 0.975])


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    z = 1.959964
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


# ----------------------------------------------------------------------------- loading


def load() -> tuple[pd.DataFrame, dict]:
    d = pd.read_csv(
        WSB / "tables/domains_annotated.tsv.gz", sep="\t", dtype=str, keep_default_na=False
    )
    s = pd.read_csv(WSB / "data/sample.tsv", sep="\t", dtype=str, keep_default_na=False)
    keep = ["domain", "contrasted_neighbor", "foldseek_neighbor", "evalue", "qtmscore", "ttmscore", "qcov", "tcov"]
    d = d.merge(s[keep], on="domain", how="left", validate="1:1")
    ti = pd.read_csv(WSB / "data/ted_info.tsv", sep="\t", dtype=str, keep_default_na=False)
    d = d.merge(
        ti[["domain", "ted_v1_label", "ted_v1_level", "ted_v1_method", "plddt"]],
        on="domain",
        how="left",
        validate="1:1",
    )
    st = pd.read_csv(V2 / "sample_states.tsv", sep="\t", dtype=str)
    d = d.merge(st[["domain", "v1_state", "v11_state"]], on="domain", how="left", validate="1:1")
    assert d["v11_state"].notna().all() and len(d) == 240_000
    d["evaluable"] = d["evaluable"] == "True"
    d["gold"] = d["gold"] == "True"
    d["distance"] = pd.to_numeric(d["distance"], errors="coerce")

    cath = pd.read_csv(CATH_LIST, sep=r"\s+", header=None, names=["dom", "sf"], dtype=str)
    voc = pd.read_csv(WSB / "data/gene3d_vocabulary.tsv", sep="\t", dtype=str)
    vocab = {x[len("G3DSA:") :] for x in voc["signature"] if x.startswith("G3DSA:")}
    inv = json.loads((WSB / "data/inventory.json").read_text())
    meta = {"cath": cath, "vocab": vocab, "inventory": inv}
    return d, meta


def topology_tables(cath: pd.DataFrame, vocab: set) -> dict:
    """Per-superfamily domain counts and per-topology structure from the CATH v4.4 list."""
    sf_n = cath.groupby("sf").size().rename("n_dom")
    tab = sf_n.reset_index()
    tab["topology"] = tab["sf"].str.split(".").str[:3].str.join(".")
    tab["in_vocab"] = tab["sf"].isin(vocab)
    # largest superfamily per topology: most domains; ties -> lexicographically smallest code
    srt = tab.sort_values(["topology", "n_dom", "sf"], ascending=[True, False, True])
    largest = srt.groupby("topology").first()["sf"].to_dict()
    n_ties = int(
        (srt.groupby("topology")["n_dom"].apply(lambda x: (x == x.max()).sum() > 1)).sum()
    )
    v = srt[srt["in_vocab"]]
    largest_v = v.groupby("topology").first()["sf"].to_dict()
    n_sf = tab.groupby("topology").size().to_dict()
    full_int = tab.groupby("topology")["in_vocab"].all().to_dict()
    frac_int = tab.groupby("topology")["in_vocab"].mean().to_dict()
    return {
        "n_sf": n_sf,
        "largest": largest,
        "largest_vocab": largest_v,
        "full_int": full_int,
        "frac_int": frac_int,
        "n_ties_topologies": n_ties,
        "sf_n": sf_n.to_dict(),
        "n_topologies": len(n_sf),
    }


def add_features(d: pd.DataFrame, tt: dict, vocab: set) -> pd.DataFrame:
    d = d.copy()
    d["c_topo"] = topo(d["contrasted_h"])
    d["c_nsf"] = d["c_topo"].map(tt["n_sf"]).fillna(0).astype(int)
    d["c_bin"] = bin_of(d["c_nsf"].where(d["contrasted_h"] != "", -1))
    d["c_rep"] = d["contrasted_h"].isin(vocab)
    d["g3d"] = d["g3d_primary"]
    d["g3d_topo"] = topo(d["g3d"])
    d["covered"] = d["evaluable"] & (d["g3d"] != "")
    d["c_ok"] = (d["contrasted_h"] == d["g3d"]).astype(int)
    d["same_topo"] = (d["c_topo"] == d["g3d_topo"]).astype(int)
    # baseline (i): largest CATH v4.4 superfamily in the topology of the ContrasTED call
    d["b1_label"] = d["c_topo"].map(tt["largest"]).fillna("")
    d["b1_ok"] = (d["b1_label"] == d["g3d"]).astype(int)
    d["b1_label_v"] = d["c_topo"].map(tt["largest_vocab"]).fillna("")
    d["b1v_ok"] = (d["b1_label_v"] == d["g3d"]).astype(int)
    d["c_is_largest"] = (d["contrasted_h"] == d["b1_label"]).astype(int)
    d["c_topo_full_int"] = d["c_topo"].map(tt["full_int"]).fillna(False).astype(bool)
    # TED topology label (see RESULTS): foldclass T (exact v1.1 T_fc label) > TED v1 level-T
    # label > HomCheck Foldseek T-band code. The H-level TED v1 label's topology is a
    # sensitivity source.
    ted_t = pd.Series("", index=d.index, dtype=object)
    src = pd.Series("none", index=d.index, dtype=object)
    m = d["foldclass_topology"] != ""
    ted_t[m], src[m] = d.loc[m, "foldclass_topology"], "foldclass_topology"
    m = (ted_t == "") & (d["ted_v1_level"] == "T") & (d["ted_v1_label"] != "-")
    ted_t[m], src[m] = d.loc[m, "ted_v1_label"], "ted_v1_label_T"
    m = (ted_t == "") & (d["foldseek_code"] != "") & (d["class"] == "contrasted_h_foldseek_t")
    ted_t[m], src[m] = topo(d.loc[m, "foldseek_code"]), "foldseek_code_Tband"
    d["ted_topo"], d["ted_topo_src"] = ted_t, src
    ted_t2, src2 = ted_t.copy(), src.copy()
    m = (ted_t2 == "") & (d["ted_v1_level"] == "H") & (d["ted_v1_label"] != "-")
    ted_t2[m], src2[m] = topo(d.loc[m, "ted_v1_label"]), "ted_v1_label_H_topology"
    d["ted_topo2"], d["ted_topo2_src"] = ted_t2, src2
    for suf, col in (("", "ted_topo"), ("2", "ted_topo2")):
        lab = d[col].map(tt["largest"]).fillna("")
        d[f"b2{suf}_label"] = lab
        d[f"b2{suf}_ok"] = ((lab == d["g3d"]) & (lab != "")).astype(int)
        d[f"has_ted_topo{suf}"] = ((d[col] != "") & (lab != "")).astype(int)
    d["ted_topo_nsf"] = d["ted_topo"].map(tt["n_sf"]).fillna(0).astype(int)
    d["ted_topo_matches_c"] = (d["ted_topo"] == d["c_topo"]).astype(int)
    return d


# ----------------------------------------------------------------------------- task 0


def task0(d: pd.DataFrame) -> pd.DataFrame:
    """Reproduce reported Gene3D agreement numbers from the inputs."""
    ag = pd.read_csv(WSB / "tables/agreement.tsv", sep="\t")
    ag = ag[(ag["rule"] == "primary") & (ag["stratum"] == "all") & (ag["level"] == "H")]
    ag = ag[ag["restriction"] == "representable"]
    rows = []
    todo = [
        ("agreed", "contrasted_h", "agreed", "both", 99.4),
        ("contrasted_only", "contrasted_h", "ContrasTED-only", "contrasted", 97.9),
        ("contrasted_h_foldseek_t", "contrasted_h", "ContrasTED + Foldseek T", "contrasted", 98.2),
        ("foldseek_only", "foldseek_h", "Foldseek-only", "foldseek", 97.7),
    ]
    for cls, col, name, method, quoted in todo:
        sub = d[
            (d["class"] == cls)
            & d["evaluable"]
            & (d["g3d"] != "")
            & (d[col] != "")
            & d[col].isin(META["vocab"])
        ]
        n, k = len(sub), int((sub[col] == sub["g3d"]).sum())
        ref = ag[(ag["class"] == cls) & (ag["method"] == method)].iloc[0]
        rows.append(
            {
                "quantity": f"{name} H agreement (covered, representable)",
                "source_file": "tables/domains_annotated.tsv.gz",
                "quoted_pct": quoted,
                "reference_n": int(ref["n_covered"]),
                "reference_agree": int(ref["n_agree"]),
                "recomputed_n": n,
                "recomputed_agree": k,
                "recomputed_pct": round(100 * k / n, 3),
                "diff_pct_points_vs_reference": round(100 * k / n - 100 * ref["agreement"], 4),
                "diff_pct_points_vs_quoted": round(100 * k / n - quoted, 3),
            }
        )
    ref = pd.read_csv(V2 / "gene3d_tonly_v11.tsv", sep="\t")
    for cls, lab in (
        ("contrasted_only+contrasted_h_foldseek_t", "ContrasTED calls on TED v1.1 T-only (pooled)"),
        ("contrasted_only", "ContrasTED-only on TED v1.1 T-only (T_fs+T_fc)"),
        ("contrasted_h_foldseek_t", "ContrasTED + Foldseek T on TED v1.1 T-only (T_fs+T_fc)"),
    ):
        classes = cls.split("+")
        sub = d[
            d["class"].isin(classes)
            & d["v11_state"].isin(["T_fs", "T_fc"])
            & d["evaluable"]
            & (d["g3d"] != "")
            & (d["contrasted_h"] != "")
            & d["contrasted_h"].isin(META["vocab"])
        ]
        n, k = len(sub), int((sub["contrasted_h"] == sub["g3d"]).sum())
        r = ref[(ref["class"] == cls) & (ref["ted_state"] == "T-only")].iloc[0]
        rows.append(
            {
                "quantity": lab,
                "source_file": "tables/domains_annotated.tsv.gz + sample_states.tsv",
                "quoted_pct": 96.7 if "pooled" in lab else np.nan,
                "reference_n": int(r["n"]),
                "reference_agree": int(r["n_agree"]),
                "recomputed_n": n,
                "recomputed_agree": k,
                "recomputed_pct": round(100 * k / n, 3),
                "diff_pct_points_vs_reference": round(100 * k / n - 100 * r["agreement"], 4),
                "diff_pct_points_vs_quoted": round(100 * k / n - 96.7, 3) if "pooled" in lab else np.nan,
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "t0_reproduction.tsv", sep="\t", index=False)
    return out



# ----------------------------------------------------------------------------- cohorts


def add_weights(d: pd.DataFrame, inv: dict) -> pd.DataFrame:
    """Population weight per sampled domain = non-training class size / 30,000."""
    d = d.copy()
    w = {c: (v["rows"] - v["training"]) / 30_000 for c, v in inv["classes"].items()}
    d["w"] = d["class"].map(w).astype(float)
    d["one"] = 1
    return d


C4 = ["agreed", "contrasted_only", "contrasted_h_foldseek_t", "disagree"]
COH = ["contrasted_only", "contrasted_h_foldseek_t"]


def cohort_defs(upg: pd.DataFrame) -> list[tuple[str, pd.DataFrame, str | None, str | None]]:
    """(name, frame, weight col, stratum col). Frames are subsets of the upgrade population."""
    out = [
        ("A_all4_classes_pooled_unweighted", upg, None, None),
        ("B_conly_plus_chft_pooled_unweighted", upg[upg["class"].isin(COH)], None, None),
        (
            "B2_conly_plus_chft_Tonly_(T_fs+T_fc)",
            upg[upg["class"].isin(COH) & upg["v11_state"].isin(["T_fs", "T_fc"])],
            None,
            None,
        ),
        ("C_all4_classes_population_weighted", upg, "w", "class"),
    ]
    for c in C4:
        out.append((f"class={c}", upg[upg["class"] == c], None, None))
    return out


def with_bins(sub: pd.DataFrame, bins=BINS):
    yield "all", sub
    yield ">=2 (multi-superfamily)", sub[sub["c_nsf"] >= 2]
    for name, lo, hi in bins:
        yield name, sub[(sub["c_nsf"] >= lo) & (sub["c_nsf"] <= hi)]


def sums(sub: pd.DataFrame, weight: str | None) -> tuple[int, float, int]:
    w = sub[weight] if weight else pd.Series(1.0, index=sub.index)
    return len(sub), float(w.sum()), sub["accession"].nunique()


# ----------------------------------------------------------------------------- task 1


def task1(upg: pd.DataFrame) -> None:
    """Agreement by number of superfamilies in the ContrasTED topology."""
    cov = upg[upg["covered"] & upg["c_rep"]].copy()
    rows, rows_b = [], []
    for name, frame, wcol, scol in cohort_defs(cov):
        for bname, sub in with_bins(frame):
            if len(sub) == 0:
                continue
            n, wn, nprot = sums(sub, wcol)
            r = boot(sub, ["c_ok", "b1_ok", "b1v_ok", "c_is_largest"], "one", weight=wcol, stratum=scol)
            d1 = diff_ci(r, "c_ok", "b1_ok")
            d1v = diff_ci(r, "c_ok", "b1v_ok")
            rows.append(
                {
                    "cohort": name,
                    "n_superfamilies_in_topology": bname,
                    "n_domains": n,
                    "n_proteins": nprot,
                    "weighted_n": wn if wcol else np.nan,
                    "contrasted_agree": r["c_ok"][0],
                    "contrasted_lo": r["c_ok"][1],
                    "contrasted_hi": r["c_ok"][2],
                    "base1_largest_sf_agree": r["b1_ok"][0],
                    "base1_lo": r["b1_ok"][1],
                    "base1_hi": r["b1_ok"][2],
                    "diff_contrasted_minus_base1": d1[0],
                    "diff1_lo": d1[1],
                    "diff1_hi": d1[2],
                    "base1v_largest_gene3d_representable_sf_agree": r["b1v_ok"][0],
                    "diff_contrasted_minus_base1v": d1v[0],
                    "diff1v_lo": d1v[1],
                    "diff1v_hi": d1v[2],
                    "share_contrasted_names_largest_sf": r["c_is_largest"][0],
                    "share_named_largest_lo": r["c_is_largest"][1],
                    "share_named_largest_hi": r["c_is_largest"][2],
                }
            )
            # baseline (ii): largest SF of the TED topology label, on domains where one exists
            sub2 = sub[sub["has_ted_topo"] == 1]
            if len(sub2) == 0:
                continue
            n2, wn2, np2 = sums(sub2, wcol)
            r2 = boot(sub2, ["c_ok", "b2_ok", "ted_topo_matches_c"], "one", weight=wcol, stratum=scol)
            d2 = diff_ci(r2, "c_ok", "b2_ok")
            cov_r = boot(sub.assign(h=sub["has_ted_topo"]), ["h"], "one", weight=wcol, stratum=scol)
            # sensitivity: TED topology extended with the H-level TED v1 label's topology
            sub3 = sub[sub["has_ted_topo2"] == 1]
            r3 = boot(sub3, ["c_ok", "b22_ok"], "one", weight=wcol, stratum=scol)
            d3 = diff_ci(r3, "c_ok", "b22_ok")
            rows_b.append(
                {
                    "cohort": name,
                    "n_superfamilies_in_topology": bname,
                    "n_domains_in_bin": n,
                    "n_with_ted_topology": n2,
                    "ted_topology_coverage": cov_r["h"][0],
                    "coverage_lo": cov_r["h"][1],
                    "coverage_hi": cov_r["h"][2],
                    "contrasted_agree_on_subset": r2["c_ok"][0],
                    "contrasted_lo": r2["c_ok"][1],
                    "contrasted_hi": r2["c_ok"][2],
                    "base2_largest_sf_of_ted_topology_agree": r2["b2_ok"][0],
                    "base2_lo": r2["b2_ok"][1],
                    "base2_hi": r2["b2_ok"][2],
                    "diff_contrasted_minus_base2": d2[0],
                    "diff2_lo": d2[1],
                    "diff2_hi": d2[2],
                    "share_ted_topology_equals_contrasted_topology": r2["ted_topo_matches_c"][0],
                    "sens_ext_n_with_ted_topology": len(sub3),
                    "sens_ext_contrasted_agree": r3["c_ok"][0],
                    "sens_ext_base2_agree": r3["b22_ok"][0],
                    "sens_ext_diff": d3[0],
                    "sens_ext_diff_lo": d3[1],
                    "sens_ext_diff_hi": d3[2],
                }
            )
    pd.DataFrame(rows).to_csv(OUT / "t1_agreement_by_topology_size.tsv", sep="\t", index=False)
    pd.DataFrame(rows_b).to_csv(OUT / "t1b_ted_topology_baseline.tsv", sep="\t", index=False)
    # where the TED topology label comes from
    comp = (
        upg.groupby(["v11_state", "ted_topo_src"]).size().rename("n_domains").reset_index()
    )
    comp["share_within_state"] = comp["n_domains"] / comp.groupby("v11_state")["n_domains"].transform("sum")
    cov_comp = (
        upg[upg["covered"] & upg["c_rep"]]
        .groupby(["v11_state", "ted_topo_src"])
        .size()
        .rename("n_covered_representable")
        .reset_index()
    )
    comp = comp.merge(cov_comp, on=["v11_state", "ted_topo_src"], how="left")
    comp.to_csv(OUT / "t1c_ted_topology_label_source.tsv", sep="\t", index=False)


# ----------------------------------------------------------------------------- task 2


def task2(upg: pd.DataFrame) -> None:
    """Share of upgrades in single-superfamily topologies, by class and population-weighted."""
    u = upg.copy()
    for name, lo, hi in BINS:
        u[f"bin_{name}"] = ((u["c_nsf"] >= lo) & (u["c_nsf"] <= hi)).astype(int)
    u["nontrivial"] = 1 - u["c_is_largest"]
    u["multi_largest"] = ((u["c_nsf"] >= 2) & (u["c_is_largest"] == 1)).astype(int)
    u["multi_notlargest"] = ((u["c_nsf"] >= 2) & (u["c_is_largest"] == 0)).astype(int)
    # TED-topology view: the TED topology label alone fixes the superfamily
    u["has_ted"] = u["has_ted_topo"]
    u["ted_single"] = ((u["has_ted_topo"] == 1) & (u["ted_topo_nsf"] == 1)).astype(int)
    cols = [f"bin_{b[0]}" for b in BINS] + ["multi_largest", "multi_notlargest", "c_is_largest"]
    state_sets = {
        "T_fs+T_fc+none": ["T_fs", "T_fc", "none"],
        "T_fs+T_fc (topology only)": ["T_fs", "T_fc"],
        "none (no v1.1 label)": ["none"],
    }
    rows = []
    for name, frame, wcol, scol in cohort_defs(u):
        for sname, states in state_sets.items():
            sub = frame[frame["v11_state"].isin(states)]
            if len(sub) == 0:
                continue
            n, wn, nprot = sums(sub, wcol)
            r = boot(sub, cols + ["has_ted"], "one", weight=wcol, stratum=scol)
            sub_t = sub[sub["has_ted"] == 1]
            rt = boot(sub_t, ["ted_single"], "one", weight=wcol, stratum=scol) if len(sub_t) else None
            row = {
                "cohort": name,
                "v11_state": sname,
                "n_upgrade_domains": n,
                "n_proteins": nprot,
                "est_population_domains": wn if wcol else np.nan,
            }
            for c, label in zip(
                cols,
                [f"share_topology_has_{b[0]}_sf" for b in BINS]
                + [
                    "share_multi_sf_topology_named_largest_sf",
                    "share_multi_sf_topology_named_other_sf",
                    "share_named_largest_sf_incl_single",
                ],
                strict=True,
            ):
                row[label], row[label + "_lo"], row[label + "_hi"] = ci(r, c)
            row["share_with_ted_topology_label"] = r["has_ted"][0]
            row["n_with_ted_topology"] = len(sub_t)
            if rt is not None:
                row["share_ted_topology_single_sf"] = rt["ted_single"][0]
                row["share_ted_topology_single_sf_lo"] = rt["ted_single"][1]
                row["share_ted_topology_single_sf_hi"] = rt["ted_single"][2]
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "t2_upgrades_single_vs_multi.tsv", sep="\t", index=False)

    # population estimates of upgrade counts by class (weights are class size / 30,000)
    est = (
        u[u["v11_state"].isin(["T_fs", "T_fc"])]
        .groupby("class")
        .agg(n_sample=("one", "sum"), est_population=("w", "sum"))
        .reset_index()
    )
    est["est_population_single_sf"] = (
        u[u["v11_state"].isin(["T_fs", "T_fc"])].assign(x=lambda f: f["w"] * f["bin_1"])
        .groupby("class")["x"].sum().reindex(est["class"]).to_numpy()
    )
    est.to_csv(OUT / "t2b_population_estimates_Tonly.tsv", sep="\t", index=False)


# ----------------------------------------------------------------------------- task 3


def task3(upg: pd.DataFrame, d: pd.DataFrame) -> None:
    """Error anatomy: is the Gene3D superfamily in the topology of the ContrasTED call?"""

    def anatomy(sub: pd.DataFrame, wcol, scol) -> dict:
        sub = sub.assign(dis=1 - sub["c_ok"])
        sub = sub.assign(dis_same=sub["dis"] * sub["same_topo"], dis_diff=sub["dis"] * (1 - sub["same_topo"]))
        r = boot(sub, ["dis", "dis_same", "dis_diff"], "one", weight=wcol, stratum=scol)
        r2 = boot(sub, ["dis_same", "dis_diff"], "dis", weight=wcol, stratum=scol)
        return {
            "n_covered_representable": len(sub),
            "n_disagree": int(sub["dis"].sum()),
            "disagreement_rate": r["dis"][0],
            "disagreement_lo": r["dis"][1],
            "disagreement_hi": r["dis"][2],
            "n_disagree_same_topology": int(sub["dis_same"].sum()),
            "n_disagree_other_topology": int(sub["dis_diff"].sum()),
            "share_of_disagreements_same_topology": r2["dis_same"][0],
            "share_same_lo": r2["dis_same"][1],
            "share_same_hi": r2["dis_same"][2],
            "share_of_disagreements_other_topology": r2["dis_diff"][0],
            "share_other_lo": r2["dis_diff"][1],
            "share_other_hi": r2["dis_diff"][2],
            "analogue_confusions_per_100_covered": 100 * r["dis_same"][0],
            "analogue_confusions_per_100_lo": 100 * r["dis_same"][1],
            "analogue_confusions_per_100_hi": 100 * r["dis_same"][2],
        }

    rows = []
    cov_u = upg[upg["covered"] & upg["c_rep"]]
    for name, frame, wcol, scol in cohort_defs(cov_u):
        for bname, sub in with_bins(frame):
            if len(sub) == 0:
                continue
            rows.append(
                {"population": "upgrades (v1.1 T_fs/T_fc/none)", "cohort": name, "bin": bname}
                | anatomy(sub, wcol, scol)
            )
    # all v1.1 states, per ContrasTED-bearing class (larger n)
    allc = d[d["class"].isin(C4) & (d["contrasted_h"] != "") & d["covered"] & d["c_rep"]]
    for c in C4:
        for bname, sub in with_bins(allc[allc["class"] == c]):
            if len(sub) == 0:
                continue
            rows.append(
                {"population": "all v1.1 states", "cohort": f"class={c}", "bin": bname}
                | anatomy(sub, None, None)
            )
    pd.DataFrame(rows).to_csv(OUT / "t3_error_anatomy.tsv", sep="\t", index=False)

    # most frequent same-topology confusions among upgrades (pooled, unweighted)
    e = cov_u[(cov_u["c_ok"] == 0) & (cov_u["same_topo"] == 1)]
    top = (
        e.groupby(["contrasted_h", "g3d", "c_topo"]).size().rename("n").reset_index()
        .sort_values("n", ascending=False)
    )
    top["n_sf_in_topology"] = top["c_topo"].map(TT["n_sf"])
    top["contrasted_is_largest_sf"] = (top["contrasted_h"] == top["c_topo"].map(TT["largest"])).astype(int)
    top["gene3d_is_largest_sf"] = (top["g3d"] == top["c_topo"].map(TT["largest"])).astype(int)
    top.head(30).to_csv(OUT / "t3b_top_same_topology_confusions_upgrades_A.tsv", sep="\t", index=False)
    # direction: is the Gene3D superfamily the largest one in the topology?
    dirn = e.assign(
        gene3d_is_largest=lambda f: (f["g3d"] == f["b1_label"]).astype(int),
        contrasted_is_largest=lambda f: f["c_is_largest"],
    )
    SUMMARY["t3_same_topology_confusion_direction_A"] = {
        "n": len(dirn),
        "gene3d_largest_sf": int(dirn["gene3d_is_largest"].sum()),
        "contrasted_largest_sf": int(dirn["contrasted_is_largest"].sum()),
    }


# ----------------------------------------------------------------------------- task 4


def task4(d: pd.DataFrame, upg: pd.DataFrame) -> None:
    """Class contrasted_h_foldseek_t: Foldseek rank-1 hit superfamily versus ContrasTED call."""
    x = d[d["class"] == "contrasted_h_foldseek_t"].copy()
    cath_sf = dict(zip(META["cath"]["dom"], META["cath"]["sf"], strict=True))
    x["fs_sf_from_neighbour"] = x["foldseek_neighbor"].map(cath_sf).fillna("")
    check = {
        "n_class_sample": len(x),
        "foldseek_neighbour_mapped_to_cath_v4_4": int((x["fs_sf_from_neighbour"] != "").sum()),
        "foldseek_code_equals_neighbour_superfamily": int(
            (x["fs_sf_from_neighbour"] == x["foldseek_code"]).sum()
        ),
        "foldseek_h_column_nonempty": int((x["foldseek_h"] != "").sum()),
        "evalue_min": float(x["evalue"].astype(float).min()),
        "evalue_max": float(x["evalue"].astype(float).max()),
        "qtm_min": float(x["qtmscore"].astype(float).min()),
        "ttm_min": float(x["ttmscore"].astype(float).min()),
        "qcov_min": float(x["qcov"].astype(float).min()),
        "tcov_min": float(x["tcov"].astype(float).min()),
    }
    SUMMARY["t4_input_checks"] = check
    x["fs_sf"] = x["fs_sf_from_neighbour"]
    x["fs_rep"] = x["fs_sf"].isin(META["vocab"])
    x["fs_ok"] = (x["fs_sf"] == x["g3d"]).astype(int)
    x["same_sf"] = (x["fs_sf"] == x["contrasted_h"]).astype(int)
    x["fs_topo"] = topo(x["fs_sf"])
    x["same_topo_pair"] = (x["fs_topo"] == x["c_topo"]).astype(int)
    x["c_only_right"] = ((x["c_ok"] == 1) & (x["fs_ok"] == 0)).astype(int)
    x["fs_only_right"] = ((x["c_ok"] == 0) & (x["fs_ok"] == 1)).astype(int)
    x["both_right"] = ((x["c_ok"] == 1) & (x["fs_ok"] == 1)).astype(int)
    x["neither_right"] = ((x["c_ok"] == 0) & (x["fs_ok"] == 0)).astype(int)
    x["differ"] = 1 - x["same_sf"]
    x["differ_same_topo"] = x["differ"] * x["same_topo_pair"]
    x["one"] = 1
    from scipy.stats import binomtest

    cov = x[x["covered"]]
    denoms = {
        "D1 both labels representable (primary)": cov[cov["c_rep"] & cov["fs_rep"]],
        "D2 ContrasTED label representable": cov[cov["c_rep"]],
        "D3 Foldseek label representable": cov[cov["fs_rep"]],
        "D4 both representable, v1.1 T_fs/T_fc/none": cov[
            cov["c_rep"] & cov["fs_rep"] & cov["v11_state"].isin(UPGRADE_STATES)
        ],
        "D5 both representable, v1.1 T_fs/T_fc": cov[
            cov["c_rep"] & cov["fs_rep"] & cov["v11_state"].isin(["T_fs", "T_fc"])
        ],
    }
    rows = []
    for dname, sub in denoms.items():
        for bname, s2 in with_bins(sub):
            if len(s2) == 0:
                continue
            r = boot(
                s2,
                ["c_ok", "fs_ok", "same_sf", "c_only_right", "fs_only_right", "both_right",
                 "neither_right", "differ", "differ_same_topo"],
                "one",
            )
            dd = diff_ci(r, "c_ok", "fs_ok")
            row = {"denominator": dname, "n_superfamilies_in_contrasted_topology": bname,
                   "n_domains": len(s2), "n_proteins": s2["accession"].nunique()}
            for c, lab in (("c_ok", "contrasted"), ("fs_ok", "foldseek_rank1")):
                row[f"{lab}_agree"], row[f"{lab}_lo"], row[f"{lab}_hi"] = ci(r, c)
            row["diff_contrasted_minus_foldseek"], row["diff_lo"], row["diff_hi"] = dd
            for c in ("same_sf", "differ", "differ_same_topo"):
                row[f"share_{c}"], row[f"share_{c}_lo"], row[f"share_{c}_hi"] = ci(r, c)
            for c in ("both_right", "c_only_right", "fs_only_right", "neither_right"):
                row[f"n_{c}"] = int(s2[c].sum())
            b_, c_ = row["n_c_only_right"], row["n_fs_only_right"]
            row["exact_mcnemar_p"] = float(binomtest(b_, b_ + c_, 0.5).pvalue) if b_ + c_ else np.nan
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "t4_foldseek_rank1_vs_contrasted.tsv", sep="\t", index=False)

    # agreement inside the subset where the two name the same / different superfamily (D1)
    s1 = denoms["D1 both labels representable (primary)"]
    rows2 = []
    for lab, s2 in (
        ("same superfamily", s1[s1["same_sf"] == 1]),
        ("different superfamily, same topology", s1[(s1["differ"] == 1) & (s1["same_topo_pair"] == 1)]),
        ("different superfamily, different topology", s1[(s1["differ"] == 1) & (s1["same_topo_pair"] == 0)]),
    ):
        rows2.append(
            {
                "subset": lab,
                "n_domains": len(s2),
                "contrasted_agree_n": int(s2["c_ok"].sum()),
                "foldseek_rank1_agree_n": int(s2["fs_ok"].sum()),
                "both_right_n": int(s2["both_right"].sum()),
                "contrasted_only_right_n": int(s2["c_only_right"].sum()),
                "foldseek_only_right_n": int(s2["fs_only_right"].sum()),
                "neither_right_n": int(s2["neither_right"].sum()),
                "gene3d_sf_equals_other_unlisted_n": int(len(s2) - s2["both_right"].sum() - s2["c_only_right"].sum() - s2["fs_only_right"].sum() - s2["neither_right"].sum()),
            }
        )
    pd.DataFrame(rows2).to_csv(OUT / "t4b_same_vs_different_superfamily.tsv", sep="\t", index=False)

    # sign test / exact McNemar on discordant pairs in the primary denominator
    b, c = int(s1["c_only_right"].sum()), int(s1["fs_only_right"].sum())
    SUMMARY["t4_mcnemar_D1"] = {
        "contrasted_only_right": b,
        "foldseek_only_right": c,
        "exact_two_sided_p": float(binomtest(b, b + c, 0.5).pvalue) if b + c else None,
    }
    # Foldseek identification of the evidence in discordant cases
    disc = s1[s1["differ"] == 1][
        ["domain", "v11_state", "contrasted_neighbor", "contrasted_h", "fs_sf", "g3d", "distance", "evalue", "qtmscore", "ttmscore", "qcov", "tcov", "same_topo_pair", "c_ok", "fs_ok"]
    ]
    disc.to_csv(OUT / "t4c_discordant_domains_D1.tsv", sep="\t", index=False)
    # sensitivity: drop the single-reference artefact (ContrasTED 1.25.40.10 vs Foldseek 1.10.260.40)
    art = (s1["contrasted_h"] == "1.25.40.10") & (s1["fs_sf"] == "1.10.260.40")
    s1x = s1[~art]
    r = boot(s1x, ["c_ok", "fs_ok"], "one")
    dd = diff_ci(r, "c_ok", "fs_ok")
    SUMMARY["t4_D1_excluding_TPR_vs_HTH_pair"] = {
        "n_excluded": int(art.sum()),
        "excluded_neighbours": s1[art]["contrasted_neighbor"].value_counts().to_dict(),
        "n": len(s1x),
        "contrasted_agree": r["c_ok"][0],
        "foldseek_agree": r["fs_ok"][0],
        "diff": dd[0],
        "diff_lo": dd[1],
        "diff_hi": dd[2],
        "contrasted_only_right": int(s1x["c_only_right"].sum()),
        "foldseek_only_right": int(s1x["fs_only_right"].sum()),
        "v11_state_of_excluded": s1[art]["v11_state"].value_counts().to_dict(),
    }
    SUMMARY["t4_discordant_by_v11_state_D1"] = (
        s1[s1["differ"] == 1].groupby("v11_state").size().to_dict()
    )


# ----------------------------------------------------------------------------- task 5 (exploratory)


def task5(d: pd.DataFrame, upg: pd.DataFrame) -> None:
    """Exploratory cuts, all labelled exploratory in RESULTS."""
    cov = upg[upg["covered"] & upg["c_rep"]].copy()
    sel = ["A_all4_classes_pooled_unweighted", "B2_conly_plus_chft_Tonly_(T_fs+T_fc)",
           "C_all4_classes_population_weighted"]
    coh = [c for c in cohort_defs(cov) if c[0] in sel]

    # in-sample oracle prior: most frequent Gene3D superfamily per topology among every
    # covered domain of the 240,000 sample (favours the baseline; an upper bound for any
    # topology-only prior)
    g = d[d["covered"] & (d["g3d"] != "")]
    mode = (
        g.groupby(["g3d_topo", "g3d"]).size().rename("n").reset_index()
        .sort_values(["g3d_topo", "n", "g3d"], ascending=[True, False, True])
        .groupby("g3d_topo").first()["g3d"].to_dict()
    )
    cov["b3_label"] = cov["c_topo"].map(mode).fillna("")
    cov["b3_ok"] = ((cov["b3_label"] == cov["g3d"]) & (cov["g3d"] != "")).astype(int)
    coh = [(n, cov.loc[f.index], w, s) for n, f, w, s in coh]

    rows = []
    # 5a conditional on the Gene3D topology equalling the ContrasTED topology;
    # 5b topologies whose every CATH superfamily is in the Gene3D vocabulary;
    # 5c both; 5d oracle-prior baseline on all covered representable
    variants = {
        "5a_conditional_on_gene3d_topology_equal": lambda f: f[f["same_topo"] == 1],
        "5b_fully_integrated_topologies": lambda f: f[f["c_topo_full_int"]],
        "5c_fully_integrated_and_topology_equal": lambda f: f[f["c_topo_full_int"] & (f["same_topo"] == 1)],
        "5d_all_covered_representable_oracle_prior": lambda f: f,
    }
    for vname, fn in variants.items():
        for name, frame, wcol, scol in coh:
            fr = fn(frame)
            for bname, sub in with_bins(fr):
                if len(sub) == 0:
                    continue
                r = boot(sub, ["c_ok", "b1_ok", "b3_ok"], "one", weight=wcol, stratum=scol)
                d1 = diff_ci(r, "c_ok", "b1_ok")
                d3 = diff_ci(r, "c_ok", "b3_ok")
                rows.append(
                    {
                        "cut": vname,
                        "cohort": name,
                        "n_superfamilies_in_topology": bname,
                        "n_domains": len(sub),
                        "n_proteins": sub["accession"].nunique(),
                        "contrasted_agree": r["c_ok"][0],
                        "contrasted_lo": r["c_ok"][1],
                        "contrasted_hi": r["c_ok"][2],
                        "base1_largest_sf_agree": r["b1_ok"][0],
                        "base1_lo": r["b1_ok"][1],
                        "base1_hi": r["b1_ok"][2],
                        "diff_vs_base1": d1[0],
                        "diff_vs_base1_lo": d1[1],
                        "diff_vs_base1_hi": d1[2],
                        "base3_oracle_prior_agree": r["b3_ok"][0],
                        "base3_lo": r["b3_ok"][1],
                        "base3_hi": r["b3_ok"][2],
                        "diff_vs_base3": d3[0],
                        "diff_vs_base3_lo": d3[1],
                        "diff_vs_base3_hi": d3[2],
                    }
                )
    pd.DataFrame(rows).to_csv(OUT / "t5a_conditional_and_integrated_cuts.tsv", sep="\t", index=False)

    # 5e: calls that name the largest superfamily versus another one, multi-SF topologies
    rows = []
    for name, frame, wcol, scol in coh:
        for bname, sub in with_bins(frame[frame["c_nsf"] >= 2]):
            for lab, s2 in (("names largest SF", sub[sub["c_is_largest"] == 1]),
                            ("names another SF", sub[sub["c_is_largest"] == 0])):
                if len(s2) == 0:
                    continue
                r = boot(s2, ["c_ok", "same_topo"], "one", weight=wcol, stratum=scol)
                rows.append(
                    {
                        "cohort": name,
                        "n_superfamilies_in_topology": bname,
                        "call": lab,
                        "n_domains": len(s2),
                        "contrasted_agree": r["c_ok"][0],
                        "lo": r["c_ok"][1],
                        "hi": r["c_ok"][2],
                        "gene3d_topology_equal": r["same_topo"][0],
                        "topo_lo": r["same_topo"][1],
                        "topo_hi": r["same_topo"][2],
                    }
                )
    pd.DataFrame(rows).to_csv(OUT / "t5b_largest_vs_other_calls.tsv", sep="\t", index=False)

    # 5f: concentration of upgrades over superfamilies and topologies (no Gene3D needed)
    rows = []
    for name, wcol in (("A_all4_classes_pooled_unweighted", None), ("C_all4_classes_population_weighted", "w")):
        w = upg[wcol] if wcol else pd.Series(1.0, index=upg.index)
        tot = w.sum()
        by_sf = w.groupby(upg["contrasted_h"]).sum().sort_values(ascending=False)
        by_t = w.groupby(upg["c_topo"]).sum().sort_values(ascending=False)
        for k in (1, 5, 10, 20, 50, 100):
            rows.append(
                {
                    "cohort": name,
                    "n_upgrade_domains": len(upg),
                    "distinct_superfamilies": int(upg["contrasted_h"].nunique()),
                    "distinct_topologies": int(upg["c_topo"].nunique()),
                    "top_k": k,
                    "share_in_top_k_superfamilies": float(by_sf.head(k).sum() / tot),
                    "share_in_top_k_topologies": float(by_t.head(k).sum() / tot),
                }
            )
    pd.DataFrame(rows).to_csv(OUT / "t5c_concentration.tsv", sep="\t", index=False)
    w = upg["w"]
    top = (
        upg.assign(w=w).groupby("contrasted_h")
        .agg(n_sample=("one", "sum"), est_population=("w", "sum"), n_sf_in_topology=("c_nsf", "first"),
             cath_domains=("contrasted_h", lambda x: TT["sf_n"].get(x.iloc[0], 0)))
        .sort_values("est_population", ascending=False).head(25).reset_index()
    )
    top["is_largest_in_topology"] = (top["contrasted_h"] == top["contrasted_h"].map(
        lambda x: TT["largest"].get(".".join(x.split(".")[:3])))).astype(int)
    top.to_csv(OUT / "t5d_top_upgrade_superfamilies.tsv", sep="\t", index=False)

    # 5g: t_seed (Foldseek T-band hit, ContrasTED beyond its gate): ungated Foldseek rank-1
    # superfamily versus the ContrasTED 1-NN superfamily (distance > 0.25 or length ratio < 0.6)
    t = d[(d["class"] == "t_seed") & d["covered"] & (d["foldseek_code"] != "")].copy()
    t["fs_rep"] = t["foldseek_code"].isin(META["vocab"])
    t = t[t["fs_rep"] & (t["neighbour_sf"] != "")]
    t["fs_ok"] = (t["foldseek_code"] == t["g3d"]).astype(int)
    t["nn_ok"] = (t["neighbour_sf"] == t["g3d"]).astype(int)
    t["nn_same_sf"] = (t["neighbour_sf"] == t["foldseek_code"]).astype(int)
    t["nn_same_topo_diff_sf"] = ((topo(t["neighbour_sf"]) == topo(t["foldseek_code"])) & (t["nn_same_sf"] == 0)).astype(int)
    t["nn_other_topo"] = ((topo(t["neighbour_sf"]) != topo(t["foldseek_code"]))).astype(int)
    t["fs_nsf"] = topo(t["foldseek_code"]).map(TT["n_sf"]).fillna(0).astype(int)
    t["one"] = 1
    rows = []
    groups = [("all t_seed (covered, Foldseek label representable)", t),
              ("ContrasTED 1-NN has the Foldseek superfamily", t[t["nn_same_sf"] == 1]),
              ("1-NN: other superfamily, same topology", t[t["nn_same_topo_diff_sf"] == 1]),
              ("1-NN: other topology", t[t["nn_other_topo"] == 1])]
    for lab, s2 in groups:
        r = boot(s2, ["fs_ok", "nn_ok"], "one")
        dd = diff_ci(r, "fs_ok", "nn_ok")
        rows.append(
            {
                "subset": lab,
                "n_domains": len(s2),
                "foldseek_rank1_agree": r["fs_ok"][0],
                "fs_lo": r["fs_ok"][1],
                "fs_hi": r["fs_ok"][2],
                "contrasted_1nn_agree": r["nn_ok"][0],
                "nn_lo": r["nn_ok"][1],
                "nn_hi": r["nn_ok"][2],
                "diff_foldseek_minus_1nn": dd[0],
                "diff_lo": dd[1],
                "diff_hi": dd[2],
            }
        )
    pd.DataFrame(rows).to_csv(OUT / "t5e_tseed_foldseek_rank1_vs_contrasted_nn.tsv", sep="\t", index=False)


# ----------------------------------------------------------------------------- main


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    d, meta = load()
    META.update(meta)
    TT.update(topology_tables(meta["cath"], meta["vocab"]))
    d = add_features(d, TT, meta["vocab"])
    d = add_weights(d, meta["inventory"])
    SUMMARY["cath_list"] = {
        "domains": int(len(meta["cath"])),
        "superfamilies": int(meta["cath"]["sf"].nunique()),
        "topologies": TT["n_topologies"],
        "topologies_with_tied_largest_sf": TT["n_ties_topologies"],
        "superfamilies_in_gene3d_vocab": int(sum(1 for s in meta["cath"]["sf"].unique() if s in meta["vocab"])),
    }
    SUMMARY["gene3d_vocabulary"] = len(meta["vocab"])
    rep = task0(d)
    SUMMARY["t0_max_abs_diff_vs_reference_pct_points"] = float(rep["diff_pct_points_vs_reference"].abs().max())
    upg = d[(d["contrasted_h"] != "") & d["v11_state"].isin(UPGRADE_STATES)].copy()
    SUMMARY["upgrade_population_sample"] = {
        "n_domains": len(upg),
        "by_class": upg["class"].value_counts().to_dict(),
        "by_state": upg["v11_state"].value_counts().to_dict(),
        "n_covered_representable": int((upg["covered"] & upg["c_rep"]).sum()),
        "by_class_covered_representable": upg[upg["covered"] & upg["c_rep"]]["class"].value_counts().to_dict(),
    }
    task1(upg)
    task2(upg)
    task3(upg, d)
    task4(d, upg)
    task5(d, upg)
    (OUT / "summary.json").write_text(json.dumps(SUMMARY, indent=2, default=str))
    print(json.dumps(SUMMARY, indent=2, default=str))


if __name__ == "__main__":
    main()
