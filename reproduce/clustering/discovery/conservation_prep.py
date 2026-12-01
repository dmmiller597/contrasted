"""v11 section 5 preparation (PRESPEC_novel_utility.md, with Amendment 1).

Tasks:
  novel       every novel group with >= 20 S50 clusters. Anchor = representative domain of the representative unit of the group's largest
              cluster; members = the S50 representatives of all the group's clusters.
  validation  known clusters with >= 5 S50 clusters holding an S50 representative from a reviewed Swiss-Prot protein with an active-site or
              short (<= 5 residue) binding-site residue inside the domain. Anchor = that representative (largest S50 cluster if several);
              members = the cluster's S50 representatives. Site positions are mapped to anchor residue indices through the TED chopping.
Members are capped at 1,500 (anchor excluded; sorted ids, random.Random(0).sample, as step3_star_msa.align_domain).
Writes WORK/v11/conservation/: tasks.parquet, seqs/<task>.{aa,3di}.fasta (anchor first), anchors_ca/<task>.npy (novel anchors, Calpha
coordinates from the unit structure database via foldseek convert2pdb), val_anchor_ids.txt (validation anchors whose structures are fetched
from the TED API off robin and placed in val_pdb/). Usage: conservation_prep.py CONFIG
"""

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))  # repository root
from reproduce.paths import SAN_PLM  # noqa: E402  (set in .env)
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CFG = json.load(open(sys.argv[1])); P, PAR, T, R = CFG["paths"], CFG["params"], CFG["tools"], CFG["resources"]
W = Path(P["work"]); O = W / "v11" / "conservation"; (O / "seqs").mkdir(parents=True, exist_ok=True); (O / "anchors_ca").mkdir(exist_ok=True)
U = Path(f"{SAN_PLM}/ted_v6/unassigned_protocol_v1")
MAX_REPS = 1500
log = lambda m: print(f"[v11cp] {m}", flush=True)

d = pd.read_parquet(W / "s6_annotate/domains.parquet", columns=["pos", "row", "cluster", "id", "chopping", "plddt"])
s50 = np.load(P["s50_rep_pos"]); d["s50_size"] = np.bincount(s50, minlength=len(s50))[d.pos.values]
hm = pd.read_csv(W / "s4_homology/hmm_clusters.tsv", sep="\t")
hc = pd.read_parquet(W / "s4_homology/clusters_step4.parquet")
ga = pd.read_parquet(W / "s6_annotate/groups_annot.parquet")
un = hc[hc.status == "unassigned"].copy(); un["group"] = un.group.astype(int)
pos2id = dict(zip(d.pos, d.id))

# novel tasks
nov = ga[(ga.status == "novel") & (ga.s50 >= 20)]
u2 = un[un.group.isin(set(nov.group))].copy()          # clusters_step4 already carries rep_pos / rep_unit from hmm_clusters.tsv
chk = u2.merge(hm[["cluster", "rep_pos", "rep_unit"]], on="cluster", suffixes=("", "_hm"))
assert (chk.rep_pos == chk.rep_pos_hm).all() and (chk.rep_unit == chk.rep_unit_hm).all()
lead = u2.sort_values(["group", "s50", "cluster"], ascending=[True, False, True]).drop_duplicates("group")
tasks = []
mem_by_cluster = d.groupby("cluster").id.apply(list).to_dict()
grp_clusters = u2.groupby("group").cluster.apply(list).to_dict()
for r in lead.itertuples():
    a = pos2id[r.rep_pos]
    mem = sorted(m for c in grp_clusters[r.group] for m in mem_by_cluster.get(c, []) if m != a)
    tasks.append({"task": f"N{r.group}", "set": "novel", "group": int(r.group), "cluster": int(r.cluster), "anchor": a,
                  "rep_unit": int(r.rep_unit), "members": mem})

# validation tasks
s = pd.read_csv(U / "natcomms_v7_2026-11-12/sprot/sites.tsv", sep="\t", dtype={"start": str, "end": str})
s = s[s.long == 0].copy(); s["p"] = pd.to_numeric(s.start.str.strip("<>"), errors="coerce"); s = s.dropna(subset=["p"])
sites = s.groupby("acc").p.apply(lambda v: sorted(set(int(x) for x in v))).to_dict()
d["acc"] = d.id.str.split("-").str[1]


def chop_positions(ch):
    out = []
    for seg in str(ch).split("_"):
        if "-" in seg:
            lo, hi = map(int, seg.split("-")); out += list(range(lo, hi + 1))
    return out


known = hc[(hc.status == "known") & (hc.s50 >= 5)].set_index("cluster")
cand = d[d.cluster.isin(known.index) & d.acc.isin(sites)].copy()
cand["site_idx"] = [[i for i, p in enumerate(chop_positions(r.chopping)) if p in set(sites[r.acc])] for r in cand.itertuples()]
cand = cand[cand.site_idx.map(len) > 0].sort_values(["cluster", "s50_size", "id"], ascending=[True, False, True]).drop_duplicates("cluster")
for r in cand.itertuples():
    mem = sorted(m for m in mem_by_cluster[r.cluster] if m != r.id)
    tasks.append({"task": f"V{r.cluster}", "set": "validation", "group": -1, "cluster": int(r.cluster), "anchor": r.id, "rep_unit": -1,
                  "members": mem, "site_idx": r.site_idx, "sf": known.loc[r.cluster, "sf"]})
log(f"novel tasks {sum(t['set'] == 'novel' for t in tasks):,}; validation tasks {len(cand):,}")
for t in tasks:
    if len(t["members"]) > MAX_REPS:
        t["members"] = sorted(random.Random(0).sample(t["members"], MAX_REPS))
tb = pd.DataFrame(tasks)
plddt = dict(zip(d.id, d.plddt)); tb["anchor_plddt"] = tb.anchor.map(plddt)
tb["n_members"] = tb.members.map(len)

# sequences: one pass over each FASTA
row_of = dict(zip(d.id, d.row.astype(int)))
need = {row_of[x]: x for t in tasks for x in [t["anchor"], *t["members"]]}
log(f"{len(need):,} sequences to read")
for kind, path in (("aa", P["aa_fasta"]), ("3di", P["aa_fasta"].replace("aa.fasta", "3di.fasta"))):
    seq, r, k = {}, -1, None
    with open(path) as f:
        for line in f:
            if line[0] == ">":
                r += 1; k = need.get(r)
            elif k is not None:
                seq[k] = seq.get(k, "") + line.strip()
    miss = len(need) - len(seq); assert miss <= 0.001 * len(need), f"{kind}: {miss} missing"
    for t in tasks:
        ids = [x for x in [t["anchor"], *t["members"]] if x in seq]
        with open(O / "seqs" / f"{t['task']}.{kind}.fasta", "w") as o:
            o.write("".join(f">{x}\n{seq[x]}\n" for x in ids))
    log(f"{kind}: wrote {len(tasks):,} task files")
    del seq

# Calpha of novel anchors from the unit structure database
names = [l.rstrip("\n") for l in open(P["unit_reps"])]
key = {}
for l in open(P["unit_structdb"] + ".lookup"):
    k, nm, _ = l.split("\t", 2); key[nm.removesuffix(".pdb").removesuffix(".cif")] = k
nt = tb[tb.set == "novel"]
SH = Path(R["shm"]) / "v11_ca"; subprocess.run(["rm", "-rf", str(SH)]); SH.mkdir(parents=True)
open(SH / "keys.txt", "w").write("\n".join(sorted({key[names[u]] for u in nt.rep_unit}, key=int)) + "\n")
for suf in ["", "_ss", "_ca", "_h"]:
    subprocess.run([T["foldseek"], "createsubdb", SH / "keys.txt", P["unit_structdb"] + suf, SH / f"q{suf}", "--subdb-mode", "1", "-v", "1"], check=True)
subprocess.run([T["foldseek"], "convert2pdb", SH / "q", SH / "all.pdb", "-v", "1"], check=True)   # one file; entries start with TITLE <name>
by_name, nm, xyz = {}, None, []
for l in open(SH / "all.pdb"):
    if l.startswith("TITLE"):
        if nm is not None:
            by_name[nm] = np.array(xyz, np.float32)
        nm, xyz = l[10:].strip().removesuffix(".pdb").removesuffix(".cif"), []
    elif l.startswith("ATOM") and l[12:16].strip() == "CA":
        xyz.append([float(l[30:38]), float(l[38:46]), float(l[46:54])])
if nm is not None:
    by_name[nm] = np.array(xyz, np.float32)
log(f"convert2pdb: {len(by_name):,} structures")
aa_len = {}
bad = 0
for t in nt.itertuples():
    nm = names[t.rep_unit]; x = by_name.get(nm)
    first = open(O / "seqs" / f"{t.task}.aa.fasta").read().split("\n")[1]
    if x is None or len(x) != len(first):
        bad += 1; continue
    np.save(O / "anchors_ca" / f"{t.task}.npy", x)
log(f"novel anchors with Calpha matching the sequence: {len(nt) - bad:,} of {len(nt):,}")
subprocess.run(["rm", "-rf", str(SH)])
tb.drop(columns=["members"]).to_parquet(O / "tasks.parquet")
open(O / "val_anchor_ids.txt", "w").write("\n".join(tb.anchor[tb.set == "validation"]) + "\n")
log("DONE")
