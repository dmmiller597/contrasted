#!/usr/bin/env python3
"""Verify Check 4 (v15): Pfam-dark gap under identical known-cluster merging + full G2989 multidomain architecture on Robin.

1. Pfam-dark merge parity (review.md critique #6):
   Uses qc_purity/groups.parquet (exact same reciprocal-profile + fold-match connected-component merge rule applied
   to the 102,089 known clusters) + v11/summary/pfam_domain.tsv to recompute the size-matched (top 20 largest S50
   representatives) Pfam-dark rate for MERGED known groups vs unmerged known clusters vs merged novel groups.
2. Full G2989 domain architectures across ALL 653 member domains (zero HTTP 429s!):
   Extracts every protein containing a G2989 domain from s6_annotate/domains.parquet, pulls all TED v6 domains on
   those proteins from projected_s20_seed40/ids.txt + natcomms_v3_2026-11-08/arrays/{sf_ted_h,sf_contrasted}.npy,
   and summarizes domain count, N/C-terminal position, and exact neighbouring superfamilies.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))  # repository root
from reproduce.paths import SAN_PLM  # noqa: E402  (set in .env)

import json
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(f"{SAN_PLM}/ted_v6/unassigned_protocol_v1/nsf_pipeline_2026-11-19")
V3 = Path(f"{SAN_PLM}/ted_v6/unassigned_protocol_v1/natcomms_v3_2026-11-08")
IDS = Path(f"{SAN_PLM}/ted_v6/projected_s20_seed40/ids.txt")
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)

# ================= PART A: PFAM-DARK MERGE PARITY =================
print("=== PART A: Pfam-dark rate under identical reciprocal-profile merging of known clusters ===", flush=True)
kg = pd.read_parquet(W / "qc_purity/groups.parquet")
print(f"Known clusters in qc_purity/groups.parquet: {len(kg):,}", flush=True)
print(f"Unique group_reciprocal: {kg.group_reciprocal.nunique():,}", flush=True)

dm = pd.read_csv(W / "v11/summary/pfam_domain.tsv", sep="\t", keep_default_na=False)
dm["cov"] = dm.families != ""
dm["any"] = dm.relation != "none"

# Unmerged known clusters in pfam_domain.tsv
dm_kn = dm[dm.set == "known"].copy()
scanned_k_clusters = set(dm_kn.cluster.unique())
print(f"Known clusters scanned in v11 Pfam: {len(scanned_k_clusters):,}", flush=True)

# Map known clusters -> group_reciprocal
c2gr = dict(zip(kg.cluster, kg.group_reciprocal))
dm_kn["gr"] = dm_kn.cluster.map(c2gr)
assert dm_kn["gr"].notna().all(), "Some scanned known clusters missing from qc_purity/groups.parquet"

# Also check which group_reciprocal groups have total s50 >= 20, and how many of their clusters were scanned
kg["is_scanned"] = kg.cluster.isin(scanned_k_clusters).astype(np.int64)
kg["scanned_s50_val"] = kg.s50 * kg.is_scanned
grp_tot = kg.groupby("group_reciprocal").agg(
    total_s50=("s50", "sum"),
    n_clusters=("cluster", "size"),
    n_scanned_clusters=("is_scanned", "sum"),
    scanned_s50=("scanned_s50_val", "sum"),
    n_sfs=("sf", "nunique"),
)
grp_ge20 = grp_tot[grp_tot.total_s50 >= 20]
print(f"Merged known groups with total s50>=20: {len(grp_ge20):,}", flush=True)
print(f"  of which >=1 cluster scanned in v11 Pfam: {(grp_ge20.n_scanned_clusters >= 1).sum():,}", flush=True)
print(f"  of which ALL clusters scanned (i.e. all members had s50>=20): {(grp_ge20.n_scanned_clusters == grp_ge20.n_clusters).sum():,}", flush=True)
print(f"  of which merged (>=2 scanned clusters combined): {(grp_ge20.n_scanned_clusters >= 2).sum():,}", flush=True)

def pfam_rates(df_sub: pd.DataFrame, group_col: str) -> dict:
    s = df_sub.sort_values([group_col, "s50_size"], ascending=[True, False])
    rows = []
    for g_id, grp in s.groupby(group_col, sort=False):
        t20 = grp.head(20)
        rows.append((len(grp), len(t20), not t20["cov"].any(), not t20["any"].any(), not grp["cov"].any(), not grp["any"].any()))
    r = pd.DataFrame(rows, columns=["n_reps", "n_top20", "dark20", "nohit20", "dark_all", "nohit_all"])
    return {
        "n_groups": int(len(r)),
        "median_reps_scanned": float(r.n_reps.median()),
        "frac_with_20_reps": round(float((r.n_top20 == 20).mean()), 4),
        "top20_dark_strict_pct": round(100 * float(r.dark20.mean()), 2),
        "top20_nohit_pct": round(100 * float(r.nohit20.mean()), 2),
        "all_scanned_dark_strict_pct": round(100 * float(r.dark_all.mean()), 2),
        "all_scanned_nohit_pct": round(100 * float(r.nohit_all.mean()), 2),
    }

# Compare:
# 1. Unmerged known clusters (baseline in paper, 17,776)
r_kn_unmerged = pfam_rates(dm_kn, "cluster")
# 2. Merged known groups (all scanned known clusters grouped by group_reciprocal)
r_kn_merged_all = pfam_rates(dm_kn, "gr")
# 3. Merged known groups where >=2 scanned clusters merged (multi-cluster merged known groups only)
multi_gr = set(grp_ge20[grp_ge20.n_scanned_clusters >= 2].index)
r_kn_merged_multi = pfam_rates(dm_kn[dm_kn.gr.isin(multi_gr)], "gr")
# 4. Merged known groups where ALL member clusters were scanned (exact apples-to-apples, no unscanned small members)
exact_gr = set(grp_ge20[grp_ge20.n_scanned_clusters == grp_ge20.n_clusters].index)
r_kn_merged_exact = pfam_rates(dm_kn[dm_kn.gr.isin(exact_gr)], "gr")

# Also recompute novel >=20 for direct side-by-side table
cl_s4 = pd.read_parquet(W / "s4_homology/clusters_step4.parquet", columns=["cluster", "status", "group"])
ga = pd.read_parquet(W / "s6_annotate/groups_annot.parquet", columns=["group", "status", "s50"])
nov20 = set(ga[(ga.status == "novel") & (ga.s50 >= 20)].group.astype(int))
c2g_nov = dict(zip(cl_s4[cl_s4.status == "unassigned"].cluster, cl_s4[cl_s4.status == "unassigned"].group))
dm_nov = dm[dm.set == "novel"].copy()
dm_nov["g"] = dm_nov.cluster.map(c2g_nov)
dm_nov = dm_nov[dm_nov["g"].isin(nov20)].copy()
r_nov = pfam_rates(dm_nov, "g")
# Novel groups split into singleton-cluster vs multi-cluster merged groups
n_cl_per_nov = cl_s4[(cl_s4.status == "unassigned") & (cl_s4.group.isin(nov20))].groupby("group").size()
nov_multi = set(n_cl_per_nov[n_cl_per_nov >= 2].index)
r_nov_multi = pfam_rates(dm_nov[dm_nov["g"].isin(nov_multi)], "g")

pfam_parity = {
    "known_unmerged_clusters_ge20": r_kn_unmerged,
    "known_merged_reciprocal_all_with_scanned": r_kn_merged_all,
    "known_merged_reciprocal_all_members_scanned": r_kn_merged_exact,
    "known_merged_reciprocal_multi_cluster_only": r_kn_merged_multi,
    "novel_merged_groups_ge20": r_nov,
    "novel_merged_multi_cluster_only": r_nov_multi,
}
print(json.dumps(pfam_parity, indent=1), flush=True)

# ================= PART B: FULL G2989 DOMAIN ARCHITECTURES =================
print("\n=== PART B: Full G2989 multidomain architecture across ALL member domains ===", flush=True)
g2989_clusters = set(cl_s4[(cl_s4.status == "unassigned") & (cl_s4.group == 2989)].cluster)
doms = pd.read_parquet(W / "s6_annotate/domains.parquet")
g_doms = doms[doms.cluster.isin(g2989_clusters)].copy()
print(f"G2989 clusters: {len(g2989_clusters)}, domains in domains.parquet: {len(g_doms)}, unique proteins: {g_doms.acc.nunique()}", flush=True)
g_accs = sorted(set(g_doms.acc))
g_dom_set = set(g_doms.id)

# Search projected_s20_seed40/ids.txt for ALL TED domains on these accessions
with tempfile.NamedTemporaryFile("w", delete=False) as fh:
    for a in g_accs:
        fh.write(f"AF-{a}-F1-\n")
    pat_file = fh.name

out = subprocess.run(["grep", "-n", "-F", "-f", pat_file, str(IDS)], capture_output=True, text=True, check=True).stdout
Path(pat_file).unlink(missing_ok=True)
matched = []
for line in out.splitlines():
    ln, did = line.split(":", 1)
    acc = did.split("-")[1]
    if acc in g_accs:
        # Parse TED domain index (e.g. TED01 -> 1)
        tidx = int(did.rsplit("_TED", 1)[1])
        matched.append((int(ln) - 1, did, acc, tidx))
print(f"Found {len(matched):,} total TED domains across {len(set(x[2] for x in matched)):,} G2989 proteins in TED v6", flush=True)

# Load SF codes and arrays
sf_codes = [line.strip() for line in open(V3 / "arrays/sf_codes.txt")]
sf_ted = np.load(V3 / "arrays/sf_ted_h.npy", mmap_mode="r")
sf_con = np.load(V3 / "arrays/sf_contrasted.npy", mmap_mode="r")
nres_arr = np.load(V3 / "partition/props_nres.npy", mmap_mode="r")
nsse_arr = np.load(V3 / "partition/props_nsse.npy", mmap_mode="r")
plddt_arr = np.load(V3 / "partition/props_plddt.npy", mmap_mode="r")

print("sf_codes[:5]:", sf_codes[:5], "len:", len(sf_codes), "sf_ted dtype/min/max:", sf_ted.dtype, int(sf_ted.min()), int(sf_ted.max()), "sf_con dtype/min/max:", sf_con.dtype, int(sf_con.min()), int(sf_con.max()), flush=True)
if (V3 / "arrays/sf_arrays_checks.tsv").exists():
    print("sf_arrays_checks.tsv:\n", (V3 / "arrays/sf_arrays_checks.tsv").read_text().strip(), flush=True)

# 0-based index into sf_codes.txt (-1 or >= len(sf_codes) is unlabeled).
# Verified against TED API on A0A1G3A264: 2.60.40.2890;3.40.390.10;-
def decode_sf_code(c: int) -> str:
    if c < 0 or c >= len(sf_codes):
        return "-"
    return sf_codes[c]

for row_i, did, acc, tidx in matched:
    if acc == "A0A1G3A264":
        print(f"SANITY A0A1G3A264: {did} raw_ted={int(sf_ted[row_i])}->{decode_sf_code(int(sf_ted[row_i]))} raw_con={int(sf_con[row_i])}->{decode_sf_code(int(sf_con[row_i]))}", flush=True)

# Group by protein
by_prot: dict[str, list[dict]] = {}
for row_i, did, acc, tidx in matched:
    s_ted = decode_sf_code(int(sf_ted[row_i]))
    s_con = decode_sf_code(int(sf_con[row_i]))
    by_prot.setdefault(acc, []).append({
        "id": did,
        "tidx": tidx,
        "is_g2989": did in g_dom_set,
        "sf_ted": s_ted,
        "sf_con": s_con,
        "sf_any": s_ted if s_ted not in ("-", "") else s_con,
        "nres": int(nres_arr[row_i]),
        "nsse": int(nsse_arr[row_i]),
        "plddt": float(plddt_arr[row_i]),
    })

ndom_c = Counter()
pos_c = Counter()
prev_ted_c, next_ted_c = Counter(), Counter()
prev_any_c, next_any_c = Counter(), Counter()
co_any_c = Counter()
arch_rows = []
for acc, dlist in sorted(by_prot.items()):
    dlist.sort(key=lambda x: x["tidx"])
    nd = len(dlist)
    g_idxs = [i for i, d in enumerate(dlist) if d["is_g2989"]]
    if not g_idxs:
        continue
    gi = g_idxs[0]
    ndom_c[nd] += 1
    if nd == 1:
        pos = "single"
    elif gi == 0:
        pos = "N-term"
    elif gi == nd - 1:
        pos = "C-term"
    else:
        pos = "internal"
    pos_c[pos] += 1
    prev_ted = dlist[gi - 1]["sf_ted"] if gi > 0 else "NONE"
    next_ted = dlist[gi + 1]["sf_ted"] if gi + 1 < nd else "NONE"
    prev_any = dlist[gi - 1]["sf_any"] if gi > 0 else "NONE"
    next_any = dlist[gi + 1]["sf_any"] if gi + 1 < nd else "NONE"
    prev_ted_c[prev_ted] += 1
    next_ted_c[next_ted] += 1
    prev_any_c[prev_any] += 1
    next_any_c[next_any] += 1
    other_sfs = {d["sf_any"] for i, d in enumerate(dlist) if i != gi and d["sf_any"] not in ("-", "", "NONE")}
    for s in other_sfs:
        co_any_c[s] += 1
    arch_rows.append({
        "acc": acc,
        "g2989_id": dlist[gi]["id"],
        "n_dom": nd,
        "position": pos,
        "prev_ted": prev_ted,
        "prev_any": prev_any,
        "next_ted": next_ted,
        "next_any": next_any,
        "chain_ted": ";".join(d["sf_ted"] for d in dlist),
        "chain_any": ";".join(d["sf_any"] for d in dlist),
    })

arch_df = pd.DataFrame(arch_rows)
arch_df.to_csv(OUT / "g2989_full_architectures.tsv", sep="\t", index=False)
n_prots = len(arch_df)
# Also check Pfam / Gene3D annotations on G2989 proteins in domains.parquet (for the G2989 domain itself)
print(f"\nG2989 full architecture summary (n={n_prots} proteins):", flush=True)
print("Domain count distribution:", dict(sorted(ndom_c.items())), flush=True)
print("Position distribution:", {k: f"{v} ({100*v/n_prots:.1f}%)" for k, v in pos_c.most_common()}, flush=True)
print("Prev domain (TED v1.1) top 10:", prev_ted_c.most_common(10), flush=True)
print("Prev domain (TED v1.1 + ContrasTED) top 10:", prev_any_c.most_common(10), flush=True)
print("Next domain (TED v1.1 + ContrasTED) top 10:", next_any_c.most_common(10), flush=True)
print("Any co-occurring SF on same protein (TED + ContrasTED) top 15:", co_any_c.most_common(15), flush=True)

res = {
    "pfam_merge_parity": pfam_parity,
    "g2989_full_architecture": {
        "n_proteins": n_prots,
        "n_domains_in_g2989": int(len(g_doms)),
        "n_dom_counts": {str(k): int(v) for k, v in sorted(ndom_c.items())},
        "position_counts": dict(pos_c),
        "prev_ted_top15": prev_ted_c.most_common(15),
        "prev_any_top15": prev_any_c.most_common(15),
        "next_any_top15": next_any_c.most_common(15),
        "cooccurring_any_top15": co_any_c.most_common(15),
    },
}
json.dump(res, open(OUT / "summary.json", "w"), indent=1)
print("\nSaved summary.json", flush=True)
