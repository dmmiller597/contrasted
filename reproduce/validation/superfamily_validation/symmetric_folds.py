#!/usr/bin/env python3
"""Verify Check 1 (v15): Symmetric E2 fold-match geometry and topology enrichment directly from full hits parquets.

Fixes the asymmetric hit-selection bug in fig6_pairs_remote.py / fold_breakdown.py:
- Previously, closest_cath_matches.tsv kept only ONE CATH hit per novel group by max(qTM, tTM) across all superfamilies,
  whereas known clusters were restricted to sf == assigned_sf. That let tiny high-tTM CATH motifs (zinc ribbons,
  single helices, helix hairpins) steal the single hit slot from genuine full-domain matches in novel groups.
- Here we read ALL hits from s3_cathfold/hits.parquet, v11/struct95_ecod.parquet, and v11/struct95_pdb.parquet,
  classify each unit's true best structural geometry (bidirectional full-domain vs query-covered vs target-only),
  and compute unbiased, symmetric topology enrichment (novel vs known) with 95% bootstrap CIs.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))  # repository root
from reproduce.paths import SAN, SAN_PLM  # noqa: E402  (set in .env)

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(f"{SAN_PLM}/ted_v6/unassigned_protocol_v1/nsf_pipeline_2026-11-19")
REPO = Path(SAN)
OUT = Path(sys.argv[1])
E2_UNITS = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(20261125)

print("Loading cluster/group metadata...", flush=True)
cl = pd.read_parquet(W / "s4_homology/clusters_step4.parquet", columns=["cluster", "status", "sf", "s50", "domains", "group"])
ga = pd.read_parquet(W / "s6_annotate/groups_annot.parquet", columns=["group", "status", "s50", "domains"])
nov = ga[(ga.status == "novel") & (ga.s50 >= 20)][["group", "s50", "domains"]].copy()
nov["unit"] = "G" + nov.group.astype(int).astype(str)
ncl = cl[(cl.status == "unassigned") & cl.group.isin(set(nov.group))][["cluster", "group"]].copy()
ncl["group"] = ncl.group.astype(int)
ncl["unit"] = "G" + ncl.group.astype(str)

kcl = cl[(cl.status == "known") & (cl.s50 >= 20)][["cluster", "sf", "s50", "domains"]].copy()
kcl["unit"] = "K" + kcl.cluster.astype(int).astype(str)
kcl["assigned_T"] = kcl.sf.str.rsplit(".", n=1).str[0]

u = pd.read_csv(E2_UNITS, sep="\t")
u_map = u.set_index("unit")
nov_meta = nov.set_index("unit").join(u_map[["top20_dark_strict", "top20_any", "dark_strict", "any_hit", "nsse", "nres", "plddt"]], how="left")
kn_meta = kcl.set_index("unit").join(u_map[["top20_dark_strict", "top20_any", "dark_strict", "any_hit", "nsse", "nres", "plddt"]], how="left")
print(f"Novel groups >=20: {len(nov):,}; Known clusters >=20: {len(kcl):,}", flush=True)

# CATH names & superfamily counts per topology
IN_DIR = E2_UNITS.parent
names = {}
for cname_path in (IN_DIR / "cath-names-v4_4_0.txt", REPO / "reproduce/data/cath-names-v4_4_0.txt"):
    if cname_path.exists():
        for line in open(cname_path):
            if not line.startswith("#"):
                parts = line.split(None, 2)
                if len(parts) == 3:
                    names[parts[0]] = parts[2].strip().lstrip(":")
        break
sfl_path = IN_DIR / "cath-domain-sf-list-v4_4.txt"
if not sfl_path.exists():
    sfl_path = REPO / "data/cath-domain-sf-list-v4_4.txt"
sfl = pd.read_csv(sfl_path, sep=r"\s+", header=None, names=["dom", "sf"], comment="#")
n_sf = sfl.sf.drop_duplicates().str.rsplit(".", n=1).str[0].value_counts().to_dict()


def classify_hits(df: pd.DataFrame, unit_col: str = "unit") -> pd.DataFrame:
    """For each unit, summarize match geometry flags across ALL hits."""
    qtm = df["qtm"].to_numpy()
    ttm = df["ttm"].to_numpy()
    qcov = df["qcov"].to_numpy()
    tcov = df["tcov"].to_numpy()
    min_tm = np.minimum(qtm, ttm)
    min_cov = np.minimum(qcov, tcov)
    g = pd.DataFrame({
        unit_col: df[unit_col].values,
        "any_hit": True,
        "bidir_tm50_cov70": (min_tm >= 0.5) & (min_cov >= 0.7),
        "bidir_tm50_cov60": (min_tm >= 0.5) & (min_cov >= 0.6),
        "bidir_tm50": min_tm >= 0.5,
        "qcov70_qtm50": (qtm >= 0.5) & (qcov >= 0.7),
        "qtm50": qtm >= 0.5,
        "tcov70_ttm50": (ttm >= 0.5) & (tcov >= 0.7),
    })
    return g.groupby(unit_col, sort=False).any()


def geom_counts(flags: pd.DataFrame, all_units: pd.Index) -> dict:
    f = flags.reindex(all_units, fill_value=False)
    n = len(all_units)
    b70 = f["bidir_tm50_cov70"]
    b60 = f["bidir_tm50_cov60"]
    b50 = f["bidir_tm50"]
    q70 = f["qcov70_qtm50"]
    any_h = f["any_hit"]
    # Mutually exclusive hierarchy (using min_tm>=0.5 & min_cov>=0.7 as strict bidir)
    cat_bidir70 = int(b70.sum())
    cat_qonly70 = int((~b70 & q70).sum())
    cat_tonly70 = int((~b70 & ~q70 & any_h).sum())
    cat_none = int((~any_h).sum())
    # Alternative hierarchy using min_tm>=0.5 (any cov that passed step-3)
    cat_bidir50 = int(b50.sum())
    cat_qonly50 = int((~b50 & q70).sum())
    cat_tonly50 = int((~b50 & ~q70 & any_h).sum())
    return {
        "n_units": n,
        "any_match": int(any_h.sum()),
        "any_match_pct": round(100 * any_h.mean(), 2),
        "bidir_tm50_cov70": cat_bidir70,
        "bidir_tm50_cov70_pct": round(100 * cat_bidir70 / n, 2),
        "bidir_tm50_cov60": int(b60.sum()),
        "bidir_tm50_cov60_pct": round(100 * b60.mean(), 2),
        "bidir_tm50": cat_bidir50,
        "bidir_tm50_pct": round(100 * cat_bidir50 / n, 2),
        "qcov70_qtm50": int(q70.sum()),
        "qcov70_qtm50_pct": round(100 * q70.mean(), 2),
        "qtm50": int(f["qtm50"].sum()),
        "qtm50_pct": round(100 * f["qtm50"].mean(), 2),
        "excl_strict_bidir70": cat_bidir70,
        "excl_qcovered_not_bidir70": cat_qonly70,
        "excl_tonly_motif_70": cat_tonly70,
        "excl_no_match": cat_none,
        "excl_bidir50": cat_bidir50,
        "excl_qcovered_not_bidir50": cat_qonly50,
        "excl_tonly_motif_50": cat_tonly50,
    }


# 1. Load CATH S95 hits
print("Reading s3_cathfold/hits.parquet...", flush=True)
keep_clusters = set(ncl.cluster) | set(kcl.cluster)
hc = pd.read_parquet(W / "s3_cathfold/hits.parquet", columns=["t", "qtm", "ttm", "qcov", "tcov", "sf", "cluster"])
hc = hc[hc.cluster.isin(keep_clusters)].copy()
c2u_nov = dict(zip(ncl.cluster, ncl.unit))
c2u_kn = dict(zip(kcl.cluster, kcl.unit))
c2sf_kn = dict(zip(kcl.cluster, kcl.sf))

hc_nov = hc[hc.cluster.isin(c2u_nov)].copy()
hc_nov["unit"] = hc_nov.cluster.map(c2u_nov)
hc_kn_all = hc[hc.cluster.isin(c2u_kn)].copy()
hc_kn_all["unit"] = hc_kn_all.cluster.map(c2u_kn)
hc_kn_own = hc_kn_all[hc_kn_all.sf == hc_kn_all.cluster.map(c2sf_kn)].copy()
print(f"CATH hits: novel={len(hc_nov):,}, known_all={len(hc_kn_all):,}, known_own_sf={len(hc_kn_own):,}", flush=True)

cath_flags_nov = classify_hits(hc_nov)
cath_flags_kn_all = classify_hits(hc_kn_all)
cath_flags_kn_own = classify_hits(hc_kn_own)

# 2. Load ECOD and PDB hits for novel groups
print("Reading v11/struct95_ecod.parquet and struct95_pdb.parquet...", flush=True)
he = pd.read_parquet(W / "v11/struct95_ecod.parquet", columns=["target", "qtm", "ttm", "qcov", "tcov", "cluster"])
he_nov = he[he.cluster.isin(c2u_nov)].copy()
he_nov["unit"] = he_nov.cluster.map(c2u_nov)
ecod_flags_nov = classify_hits(he_nov)

hp = pd.read_parquet(W / "v11/struct95_pdb.parquet", columns=["target", "qtm", "ttm", "qcov", "tcov", "cluster"])
hp_nov = hp[hp.cluster.isin(c2u_nov)].copy()
hp_nov["unit"] = hp_nov.cluster.map(c2u_nov)
pdb_flags_nov = classify_hits(hp_nov)

nov_idx = nov_meta.index
kn_idx = kn_meta.index

union_flags_nov = (
    cath_flags_nov.reindex(nov_idx, fill_value=False)
    | ecod_flags_nov.reindex(nov_idx, fill_value=False)
    | pdb_flags_nov.reindex(nov_idx, fill_value=False)
)

# Restrict to nsse >= 6 as well
nov_ge6 = nov_idx[nov_meta["nsse"] >= 6]
kn_ge6 = kn_idx[kn_meta["nsse"] >= 6]

summary = {
    "geometry": {
        "novel_cath_all24298": geom_counts(cath_flags_nov, nov_idx),
        "novel_cath_within_cath_tier": geom_counts(cath_flags_nov, cath_flags_nov.index),
        "known_cath_unconstrained": geom_counts(cath_flags_kn_all, kn_idx),
        "known_cath_own_sf": geom_counts(cath_flags_kn_own, kn_idx),
        "novel_ecod_all24298": geom_counts(ecod_flags_nov, nov_idx),
        "novel_pdb_all24298": geom_counts(pdb_flags_nov, nov_idx),
        "novel_union_cath_ecod_pdb": geom_counts(union_flags_nov, nov_idx),
        "novel_union_nsse_ge6": geom_counts(union_flags_nov, nov_ge6),
        "novel_cath_nsse_ge6": geom_counts(cath_flags_nov, nov_ge6),
        "known_cath_unconstrained_nsse_ge6": geom_counts(cath_flags_kn_all, kn_ge6),
    }
}

# Print geometry summary
print("\n=== GEOMETRY SUMMARY ===", flush=True)
for k, v in summary["geometry"].items():
    print(f"{k:36s}: n={v['n_units']:5d} | any={v['any_match_pct']:5.1f}% | bidir(tm>=.5,cov>=.7)={v['bidir_tm50_cov70_pct']:5.1f}% | bidir(tm>=.5)={v['bidir_tm50_pct']:5.1f}% | qcov>=.7&qtm>=.5={v['qcov70_qtm50_pct']:5.1f}% | t_only(50)={v['excl_tonly_motif_50']:5d} ({100*v['excl_tonly_motif_50']/v['n_units']:4.1f}%)", flush=True)

# 3. Symmetric best-hit topology tables
def best_hit_table(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    x = df.copy()
    x["min_tm"] = np.minimum(x.qtm, x.ttm)
    x["max_tm"] = np.maximum(x.qtm, x.ttm)
    x["min_cov"] = np.minimum(x.qcov, x.tcov)
    if rule == "bidir_cov70":
        x = x[(x.min_tm >= 0.5) & (x.min_cov >= 0.7)]
        key = "min_tm"
    elif rule == "bidir_tm50":
        x = x[x.min_tm >= 0.5]
        key = "min_tm"
    elif rule == "qcovered":
        x = x[(x.qtm >= 0.5) & (x.qcov >= 0.7)]
        key = "qtm"
    elif rule == "max_tm_unconstrained":
        key = "max_tm"
    else:
        raise ValueError(rule)
    best = x.sort_values(key, ascending=False).drop_duplicates("unit")[["unit", "t", "sf", "qtm", "ttm", "qcov", "tcov", "min_tm", "max_tm"]]
    best["T"] = best.sf.str.rsplit(".", n=1).str[0]
    return best.set_index("unit")


def ratio_ci(a: np.ndarray, b: np.ndarray, n: int = 1000) -> tuple[float, float]:
    r = []
    na, nb = len(a), len(b)
    for _ in range(n):
        pa = a[rng.integers(0, na, na)].mean()
        pb = b[rng.integers(0, nb, nb)].mean()
        r.append(pa / pb if pb > 0 else np.nan)
    lo, hi = np.nanpercentile(r, [2.5, 97.5])
    return float(lo), float(hi)


def build_topology_comparison(nov_best: pd.DataFrame, kn_best: pd.DataFrame, label: str, nsse_ge6: bool = False) -> pd.DataFrame:
    nm = nov_best.join(nov_meta[["top20_dark_strict", "top20_any", "nsse", "nres"]], how="inner")
    km = kn_best.join(kn_meta[["top20_dark_strict", "top20_any", "nsse", "nres", "assigned_T"]], how="inner")
    if nsse_ge6:
        nm = nm[nm.nsse >= 6]
        km = km[km.nsse >= 6]
    # Use symmetric T from kn_best (also check concordance with assigned_T)
    same_as_assigned = float((km["T"] == km["assigned_T"]).mean()) if len(km) else np.nan
    dark = nm[nm.top20_dark_strict == True]
    t = pd.DataFrame({
        "novel": nm["T"].value_counts(),
        "novel_dark": dark["T"].value_counts(),
        "known": km["T"].value_counts(),
    }).fillna(0).astype(int)
    t["novel_share"] = t.novel / len(nm)
    t["known_share"] = t.known / len(km)
    t["ratio"] = t.novel_share / t.known_share.replace(0, np.nan)
    t["dark_share_in_T"] = t.novel_dark / t.novel.replace(0, np.nan)
    t["cath_sf_count"] = t.index.map(lambda k: int(n_sf.get(k, 0)))
    t["name"] = t.index.map(lambda k: names.get(k, ""))
    t = t.sort_values("novel", ascending=False)
    for T_id in t.index[:25]:
        lo, hi = ratio_ci((nm["T"] == T_id).to_numpy(), (km["T"] == T_id).to_numpy())
        t.loc[T_id, "ratio_lo"] = lo
        t.loc[T_id, "ratio_hi"] = hi
    t.index.name = "topology"
    t.to_csv(OUT / f"topo_{label}.tsv", sep="\t")
    summary.setdefault("topology_runs", {})[label] = {
        "n_novel": int(len(nm)),
        "n_known": int(len(km)),
        "novel_dark_top20": round(float(nm.top20_dark_strict.mean()), 4),
        "known_dark_top20": round(float(km.top20_dark_strict.mean()), 4),
        "novel_nohit_top20": round(float(1 - nm.top20_any.mean()), 4),
        "known_nohit_top20": round(float(1 - km.top20_any.mean()), 4),
        "known_best_matches_assigned_T_pct": round(100 * same_as_assigned, 2),
        "novel_median_qtm": round(float(nm.qtm.median()), 3),
        "novel_median_ttm": round(float(nm.ttm.median()), 3),
        "rossmann_ratio": round(float(t.loc["3.40.50", "ratio"]), 3) if "3.40.50" in t.index else None,
        "ig_ratio": round(float(t.loc["2.60.40", "ratio"]), 3) if "2.60.40" in t.index else None,
        "zinc_ribbon_ratio": round(float(t.loc["2.20.25", "ratio"]), 3) if "2.20.25" in t.index else None,
        "single_helix_ratio": round(float(t.loc["1.20.5", "ratio"]), 3) if "1.20.5" in t.index else None,
        "helix_hairpin_ratio": round(float(t.loc["1.10.287", "ratio"]), 3) if "1.10.287" in t.index else None,
    }
    print(f"\n=== TOP 15 TOPOLOGIES: {label} (novel={len(nm):,}, known={len(km):,}, kn==assigned_T: {100*same_as_assigned:.1f}%) ===", flush=True)
    cols = ["novel", "novel_dark", "known", "novel_share", "known_share", "ratio", "ratio_lo", "ratio_hi", "dark_share_in_T", "cath_sf_count", "name"]
    print(t[cols].head(15).round(3).to_string(), flush=True)
    return t


for rule in ("bidir_cov70", "bidir_tm50", "qcovered", "max_tm_unconstrained"):
    nb = best_hit_table(hc_nov, rule)
    kb = best_hit_table(hc_kn_all, rule)
    build_topology_comparison(nb, kb, f"{rule}_all", nsse_ge6=False)
    if rule in ("bidir_cov70", "bidir_tm50", "qcovered"):
        build_topology_comparison(nb, kb, f"{rule}_nsse6", nsse_ge6=True)

# Also compare novel bidir_cov70 against known ASSIGNED topology (for bidir_cov70 known clusters)
nb_bc = best_hit_table(hc_nov, "bidir_cov70")
kb_own_bc = best_hit_table(hc_kn_own, "bidir_cov70")
build_topology_comparison(nb_bc, kb_own_bc, "bidir_cov70_vs_known_ownsf_nsse6", nsse_ge6=True)

# Pfam-dark across mutually exclusive geometry tiers (novel CATH+ECOD+PDB)
tier_label = pd.Series("no_match", index=nov_idx)
tier_label[union_flags_nov["any_hit"]] = "motif_only_tTM"
tier_label[union_flags_nov["qcov70_qtm50"]] = "subdomain_qTM"
tier_label[union_flags_nov["bidir_tm50_cov70"]] = "bidir_full_domain"
geo_pfam = nov_meta.assign(geom=tier_label).groupby("geom").agg(
    groups=("s50", "size"),
    domains=("domains", "sum"),
    dark_top20=("top20_dark_strict", "mean"),
    nohit_top20=("top20_any", lambda s: 1 - s.mean()),
    med_nsse=("nsse", "median"),
    med_nres=("nres", "median"),
    frac_lt6=("nsse", lambda s: (s < 6).mean()),
).round(3)
print("\n=== NOVEL GROUPS BY STRUCTURAL MATCH GEOMETRY (CATH u ECOD u PDB) ===", flush=True)
print(geo_pfam.to_string(), flush=True)
geo_pfam.to_csv(OUT / "novel_geometry_pfam.tsv", sep="\t")
summary["novel_geometry_pfam"] = geo_pfam.to_dict(orient="index")

json.dump(summary, open(OUT / "summary.json", "w"), indent=1, default=float)
print("\nSaved summary.json", flush=True)
