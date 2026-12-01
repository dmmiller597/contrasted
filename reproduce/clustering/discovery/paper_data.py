"""Data for the revised Fig. 5 and the new Fig. 6 (post-processing; no searches). Writes WORK/paper/.

  sankey_crosstab.tsv     every TED v1.1 domain without a superfamily (121.85 M): TED v1.1 label x one outcome, first that applies:
                          ContrasTED superfamily; Foldseek-only superfamily; discovery pool -> its novel-superfamily outcome; short (< 6 SSEs);
                          failed quality (consensus, pLDDT, globularity); fold label only (TED v1.1 topology or HomCheck T-seed; since
                          2026-11-23 after the quality outcome, so it holds only fold-labelled domains that pass the pool filters).
  pool_outcomes.tsv       the 32.5 M pool by novel-superfamily outcome, inside / outside the Fig. 5 universe (TED v1.1 superfamily)
  ted_sf_agreement.tsv    pool domains that already had a TED v1.1 superfamily: our outcome and superfamily / topology agreement
  exemplars.json          Fig. 6e: groups passing the fixed rule, top 3 by S50, with member clusters, kingdoms, HHblits pairs, TED novel-fold overlap
  gallery_candidates.tsv  Fig. 5b: typical step-3 representative units of known / structural-precedent / no-precedent outcomes
  checks.json             small counts quoted in the figure legends
Usage: paper_data.py CONFIG
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))  # repository root
from reproduce.paths import SAN_PLM  # noqa: E402  (set in .env)

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s6_tiers import no_precedent, precedent, tf  # noqa: E402

CFG = json.load(open(sys.argv[1])); P, PAR, AN = CFG["paths"], CFG["params"], CFG["annotation"]
W = Path(P["work"]); O = W / "paper"; O.mkdir(exist_ok=True)
TED = f"{SAN_PLM}/ted_v6/"; UP = TED + "unassigned_protocol_v1/"
V3 = UP + "natcomms_v3_2026-11-08/"; A = UP + "assignment_audit_2026-11-05/aligned_296M/"
CV, TM = PAR["homology_coverage"], PAR["fold_tm"]
SEED = 20261114
log = lambda m: print(f"[paper] {m}", flush=True)
checks = {}

# ------------------------------------------------------------------ pool -> outcome
prow = np.load(O / "pool_store_rows.npy")                       # pool position -> store row (pool_vs_fig5.py)
t = PAR["merge_threshold"]; lab = np.load(W / f"s2_merge/labels_t{t}.npy"); unit_pos = np.load(P["unit_rep_pos"])
upos = np.unique(unit_pos); unit_of = np.searchsorted(upos, unit_pos); clus = lab[unit_of]
hc = pd.read_parquet(W / "s4_homology/clusters_step4.parquet")
ga = pd.read_parquet(W / "s6_annotate/groups_annot.parquet").set_index("group")
nov = ga.status == "novel"
ga["cat"] = np.select([~nov, nov & precedent(ga), nov & tf(ga.tm_like)], ["related", "novel_precedent", "novel_membrane"], "novel_no_precedent")
hc["cat"] = np.select([hc.status == "known", hc.status == "related", hc.status == "no_hmm"], ["known", "related", "related"], "")
un = hc.status == "unassigned"; hc.loc[un, "cat"] = hc.group[un].astype(int).map(ga.cat).values
CATS = ["known", "related", "novel_precedent", "novel_membrane", "novel_no_precedent", "small_family"]
cat_of_cluster = dict(zip(hc.cluster, hc.cat))
pcat = pd.Series(clus).map(cat_of_cluster).fillna("small_family").values
checks["no_hmm_clusters_counted_as_related"] = int((hc.status == "no_hmm").sum())

# ------------------------------------------------------------------ Sankey over the Fig. 5 universe
b = np.load(V3 + "partition_v11/domain_bucket.npy")
v11 = np.load(A + "v11_state.npy", mmap_mode="r")
nsse = np.load(V3 + "partition/props_nsse.npy", mmap_mode="r")
N = len(b); out = np.full(N, "", object)
out[b == 1] = "ContrasTED superfamily"; out[b == 2] = "Foldseek superfamily"
in_pool = np.zeros(N, bool); in_pool[prow] = True
pool_out = np.full(N, "", object); pool_out[prow] = pcat
m = (out == "") & in_pool; out[m] = "pool:" + pool_out[m]
hr = np.load(TED + "unassigned_hdbscan_v1/rows.npy").astype(np.int64)
assert np.all(np.diff(hr) > 0), "HomCheck-unassigned rows not sorted"
is_t = np.zeros(N, bool); is_t[hr] = np.load(TED + "unassigned_hdbscan_v1/is_tseed.npy")
q = {k: np.load(UP + f"step1/{k}.npy") for k in ["consensus", "plddt", "packing_density", "norm_rg"]}
cons_pool = np.unique(q["consensus"][np.searchsorted(hr, prow)]); checks["pool_consensus_codes"] = cons_pool.tolist()
passq = np.isin(q["consensus"], cons_pool) & (q["plddt"] > 70) & (q["packing_density"] > 10.333) & (q["norm_rg"] < 0.356)
rebuilt = int((passq & ~np.load(TED + "unassigned_hdbscan_v1/is_tseed.npy")).sum()); checks["pool_rebuilt_from_filters"] = rebuilt
fail = np.zeros(N, bool); fail[hr] = ~passq
uni = b != 0
short_all = (nsse >= 0) & (nsse < 6)
m = (out == "") & uni & short_all; out[m] = "Short"
m = (out == "") & uni & fail; out[m] = "Failed quality filters"           # before the fold label (2026-11-23): a fold-labelled domain that fails
m = (out == "") & uni & (np.isin(b, [3, 4, 5]) | is_t); out[m] = "Fold label only"   # the filters is a quality failure; fold label only = passes them
m = (out == "") & uni; out[m] = "other"; checks["sankey_other"] = int(m.sum())
src = np.where(v11 == 2, "Foldseek topology", np.where(v11 == 3, "Foldclass topology", "No label"))
ct = pd.crosstab(pd.Series(src[uni], name="source"), pd.Series(out[uni], name="outcome"))
ct.to_csv(O / "sankey_crosstab.tsv", sep="\t"); log("sankey\n" + ct.T.to_string())
checks["universe"] = int(uni.sum())
# short domains inside the pool, by outcome (they stay in the pool in the Sankey)
po = pd.DataFrame({"cat": pcat, "in_universe": b[prow] != 0, "short": short_all[prow]})
pt = po.groupby(["cat", "in_universe"]).agg(domains=("short", "size"), short=("short", "sum")).reset_index()
pt.to_csv(O / "pool_outcomes.tsv", sep="\t", index=False); log("pool\n" + pt.to_string())
del out, pool_out, in_pool, fail, is_t, q

# ------------------------------------------------------------------ TED v1.1 superfamily agreement (pool domains outside the universe)
codes = [l.rstrip("\n") for l in open(V3 + "arrays/sf_codes.txt")]
sfh = np.load(V3 + "arrays/sf_ted_h.npy", mmap_mode="r")
sel = np.flatnonzero(b[prow] == 0)
ted_sf = pd.Series(np.array(codes, object)[sfh[prow[sel]]])
sf_of_cluster = dict(zip(hc.cluster, hc.sf))
our_sf = pd.Series(clus[sel]).map(sf_of_cluster)
ag = pd.DataFrame({"cat": pcat[sel], "ted_sf": ted_sf.values, "our_sf": our_sf.values})
top = lambda s, n: s.str.split(".").str[:n].str.join(".")
ag["same_sf"] = ag.ted_sf == ag.our_sf; ag["same_topology"] = top(ag.ted_sf, 3) == top(ag.our_sf.fillna(""), 3)
agr = ag.groupby("cat").agg(domains=("cat", "size"), same_sf=("same_sf", "mean"), same_topology=("same_topology", "mean")).reset_index()
agr.to_csv(O / "ted_sf_agreement.tsv", sep="\t", index=False); log("TED v1.1 SF agreement\n" + agr.to_string())
checks["ted_sf_codes_example"] = ted_sf.head(3).tolist()

# ------------------------------------------------------------------ groups: SSE check and exemplars
n = ga[nov].copy(); n["np_"] = no_precedent(n)
g20 = n[(n.s50 >= 20) & n.np_]
checks["no_precedent_ge20"] = len(g20); checks["no_precedent_ge20_median_sse_lt6"] = int((g20.median_sse < 6).sum())
ch = pd.read_parquet(W / "s6_chopping_audit/novel_group_chopping.parquet").set_index("group")
e = g20.join(ch[["any_straddling", "any_near_miss", "any_fold_asym"]])
e["clean"] = ~e.any_straddling & ~e.any_near_miss & ~e.any_fold_asym
e["tednf_overlap"] = (e.tednf_members > 0) | tf(e.tednf_covered)
rule = e.clean & e.novel_fold & (e.clusters >= 2) & (e.n_superkingdoms >= 2) & (e.median_plddt >= 85)
cand = e[rule].sort_values("s50", ascending=False); checks["exemplar_rule_groups"] = len(cand)
checks["exemplar_rule_groups_without_tednf"] = int((~cand.tednf_overlap).sum())
pick = list(cand.index[:3])
if cand.loc[pick, "tednf_overlap"].all():   # at least one exemplar outside TED's published novel-fold set: the largest such group replaces the third
    pick[2] = cand.index[~cand.tednf_overlap][0]
log(f"exemplar rule: {len(cand)} groups; picks {pick}")
fg = pd.read_parquet(W / "s4_homology/final_groups.parquet").set_index("group")
ca = pd.read_parquet(W / "s6_annotate/clusters_annot.parquet").set_index("name")
kc = np.load(UP + "step1/kingdom_code.npy"); kn = [l.strip() for l in open(UP + "step1/kingdom_names.txt")]
pool_k = kc[np.searchsorted(hr, prow)]
hits = pd.read_csv(W / "s4_homology/hits_clusters.tsv.gz", sep="\t")
ex = []
for gid in pick:
    import re
    mem = re.split(r"[ ,;|]+", fg.loc[gid, "members"].strip()) if isinstance(fg.loc[gid, "members"], str) else list(fg.loc[gid, "members"])
    cl = hc.set_index("name").loc[mem]
    rows_ = []
    for name, r in cl.iterrows():
        kk = pd.Series(pool_k[clus == r.cluster]).map(dict(enumerate(kn))).value_counts(normalize=True)
        rows_.append({"name": name, "cluster": int(r.cluster), "s50": int(r.s50), "domains": int(r.domains), "rep_pos": int(r.rep_pos),
                      "kingdoms": {k: round(float(v), 3) for k, v in kk.items()}, "top_pfam": ca.loc[name, "top_pfam"],
                      "top_pfam_share": float(ca.loc[name, "top_pfam_share"] or 0), "median_nres": float(ca.loc[name, "median_nres"]),
                      "median_plddt": float(ca.loc[name, "median_plddt"]), "tednf_members": int(ca.loc[name, "tednf_members"])})
    h = hits[hits["query"].isin(mem) & hits.target.isin(mem) & (hits["query"] != hits.target)].copy()
    h["qcov"] = (h.qend - h.qstart + 1) / h.qlen; h["tcov"] = (h.tend - h.tstart + 1) / h.tlen
    h = h[["query", "target", "prob", "evalue", "qcov", "tcov"]].to_dict("records")
    r = e.loc[gid]
    ex.append({"group": int(gid), "clusters": rows_, "hh_pairs": h, "s50": int(r.s50), "domains": int(r.domains), "n_clusters": int(r.clusters),
               "median_nres": float(r.median_nres), "median_plddt": float(r.median_plddt), "median_sse": float(r.median_sse),
               "superkingdoms": r.superkingdoms, "n_phyla": int(r.n_phyla), "n_genera": int(r.n_genera), "top_pfam": r.top_pfam,
               "top_pfam_share": float(r.top_pfam_share), "pfam_frac": float(r.pfam_frac), "in_uniprot": int(r.in_uniprot),
               "tednf_members": int(r.tednf_members), "tednf_covered": bool(tf(pd.Series([r.tednf_covered]))[0]),
               "tednf_best": r.tednf_best, "tednf_tm": None if pd.isna(r.tednf_tm) else float(r.tednf_tm),
               "ecod_best": r.ecod_best, "ecod_tm": None if pd.isna(r.ecod_tm) else float(r.ecod_tm),
               "pdb_best": r.pdb_best, "pdb_tm": None if pd.isna(r.pdb_tm) else float(r.pdb_tm)})
cand.reset_index()[["group", "clusters", "s50", "domains", "median_nres", "median_plddt", "superkingdoms", "top_pfam", "tednf_overlap"]].to_csv(
    O / "exemplar_candidates.tsv", sep="\t", index=False)

# ------------------------------------------------------------------ gallery candidates (step-3 representative units)
rp = pd.read_parquet(W / "s3_cathfold/reps.parquet")
rp["pos"] = upos[rp.unit.values]; rp["row"] = prow[rp.pos.values]
rp["cat"] = rp.cluster.map(cat_of_cluster)
nres = np.load(V3 + "partition/props_nres.npy", mmap_mode="r"); pl = np.load(V3 + "partition/props_plddt.npy", mmap_mode="r")
rp["nres"] = nres[rp.row.values]; rp["nsse"] = nsse[rp.row.values]; rp["plddt"] = np.nan_to_num(pl[rp.row.values].astype(np.float32))
s3 = pd.read_parquet(W / "s3_cathfold/hits.parquet", columns=["t", "qtm", "qcov", "unit", "sf"])
known_sf = dict(zip(hc.cluster, hc.sf))
ec = pd.read_parquet(W / "s6_annotate/struct_ecod.parquet", columns=["target", "qtm", "qcov", "unit"])
ec = ec[(ec.qcov >= CV) & (ec.qtm >= TM)].sort_values("qtm", ascending=False).drop_duplicates("unit").set_index("unit")
rng = np.random.default_rng(SEED); gal = []
for key, pool_ in [("known", rp[rp.cat == "known"]), ("precedent", rp[(rp.cat == "novel_precedent") & rp.unit.isin(ec.index)]),
                   ("no_precedent", rp[rp.cat == "novel_no_precedent"])]:
    s = pool_[pool_.plddt >= 70]
    if key == "known":     # its best step-3 CATH hit must be in the assigned superfamily
        hh = s3[s3.unit.isin(s.unit)].copy(); hh = hh[hh.sf.values == hh.unit.map(dict(zip(s.unit, s.cluster.map(known_sf)))).values]
        hh = hh[(hh.qcov >= CV) & (hh.qtm >= TM)].sort_values("qtm", ascending=False).drop_duplicates("unit").set_index("unit")
        s = s[s.unit.isin(hh.index)]
    s = s.iloc[rng.choice(len(s), min(20000, len(s)), replace=False)]
    f = s[["nres", "nsse", "plddt"]].to_numpy(float); r_ = np.argsort(np.argsort(f, axis=0), axis=0) / len(s)
    s = s.assign(score=np.abs(r_ - 0.5).sum(1)).sort_values("score").head(8)
    for k, (_, r) in enumerate(s.iterrows()):
        ref = hh.loc[r.unit, "t"] if key == "known" else (ec.loc[r.unit, "target"] if key == "precedent" else None)
        tmq = hh.loc[r.unit, "qtm"] if key == "known" else (ec.loc[r.unit, "qtm"] if key == "precedent" else None)
        gal.append({"key": key, "rank": k, "unit": int(r.unit), "cluster": int(r.cluster), "pos": int(r.pos), "store_row": int(r.row),
                    "nres": int(r.nres), "nsse": int(r.nsse), "plddt": float(r.plddt), "ref": ref, "ref_qtm": tmq})
gal = pd.DataFrame(gal)
# domain ids for gallery units, exemplar cluster representatives
need = set(gal.pos) | {c["rep_pos"] for x in ex for c in x["clusters"]}
ids = {}
with gzip.open(P["pool_ids"], "rt") as fh:
    for i, l in enumerate(fh):
        if i in need:
            ids[i] = l.rstrip("\n")
gal["id"] = gal.pos.map(ids); gal.to_csv(O / "gallery_candidates.tsv", sep="\t", index=False); log("gallery\n" + gal.to_string())
for x in ex:
    for c in x["clusters"]:
        c["rep_id"] = ids[c["rep_pos"]]
json.dump(ex, open(O / "exemplars.json", "w"), indent=1, default=str)
json.dump(checks, open(O / "checks.json", "w"), indent=1, default=str); log("checks " + json.dumps(checks, default=str))
log("DONE")
