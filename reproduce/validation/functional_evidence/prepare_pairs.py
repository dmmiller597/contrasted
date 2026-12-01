#!/usr/bin/env python3
"""E1b / E5 inputs: site and variant positions inside TED domains, query / target lists, and FASTA subsets for Foldseek (AA+3Di) pair alignments.

Needs: sp_frame.tsv, chopping.tsv, sprot/sites.tsv, humsavar.txt (in code/), seqs/all_{aa,3di}.fasta.
Outputs (OUT/pairs/): dom_table.tsv, dom_sites.tsv (id, idx, kind), dom_vars.tsv (id, idx, cat), lists e1b_q_gain.txt, e1b_q_ctrl.txt, e1b_pool.txt, e5_human.txt,
FASTA pairs {e1b_q_gain, e1b_q_ctrl, e1b_pool, e5_human}_{aa,3di}.fasta.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from residue_mapping import dom_len, parse_chopping, parse_humsavar, prot_to_dom
from domain_data import OUT, SEED, log

D = OUT / "pairs"
D.mkdir(exist_ok=True)
sp = pd.read_csv(OUT / "sp_frame.tsv", sep="\t", dtype={"acc": str, "sf_c": str, "sf_h": str})
ch = pd.read_csv(OUT / "chopping.tsv", sep="\t", dtype={"id": str})
sp = sp.merge(ch[["id", "chopping"]], on="id", how="left")
sp["sf"] = np.where(sp["bucket"] == 0, sp["sf_h"].fillna(""), np.where(sp["bucket"] == 1, sp["sf_c"].fillna(""), ""))
sp["segs"] = sp["chopping"].map(parse_chopping)
sp["len_ok"] = [dom_len(s) == n for s, n in zip(sp["segs"], sp["nres"], strict=True)]
log(f"domains {len(sp):,}; chopping length equals nres for {sp['len_ok'].mean():.4f}")
sp = sp[sp["len_ok"]].copy()
sp[["id", "acc", "row", "bucket", "hc", "d", "sf", "tax", "nsse", "nres", "plddt", "chopping"]].to_csv(D / "dom_table.tsv", sep="\t", index=False)
byacc = {}
for r in sp.itertuples():
    byacc.setdefault(r.acc, []).append((r.id, r.segs))

# sites: Swiss-Prot ACT_SITE and BINDING (<= 5 residues)
st = pd.read_csv(OUT / "sprot/sites.tsv", sep="\t", dtype={"acc": str, "ligand": str}, keep_default_na=False)
st = st[(st["kind"] == "ACT_SITE") | ((st["kind"] == "BINDING") & (st["long"] == 0))]
rows = []
for r in st.itertuples():
    for did, segs in byacc.get(r.acc, ()):
        for pos in range(r.start, r.end + 1):
            i = prot_to_dom(segs, pos)
            if i is not None:
                rows.append((did, i, r.kind))
ds = pd.DataFrame(rows, columns=["id", "idx", "kind"]).drop_duplicates()
ds.to_csv(D / "dom_sites.tsv", sep="\t", index=False)
log(f"site residues inside domains: {len(ds):,} in {ds['id'].nunique():,} domains")

# variants: humsavar missense, human reviewed domains
hv = pd.DataFrame(parse_humsavar(Path(__file__).parent / "humsavar.txt"), columns=["gene", "acc", "pos", "cat"])
hv = hv[hv["cat"] != "US"]
rows = []
for r in hv.itertuples():
    for did, segs in byacc.get(r.acc, ()):
        i = prot_to_dom(segs, r.pos)
        if i is not None:
            rows.append((did, i, r.cat))
dv = pd.DataFrame(rows, columns=["id", "idx", "cat"]).drop_duplicates()
dv.to_csv(D / "dom_vars.tsv", sep="\t", index=False)
log(f"variants inside domains: {len(dv):,} in {dv['id'].nunique():,} domains; LP/P {int((dv.cat == 'LP/P').sum()):,}")

rng = np.random.default_rng(SEED)
has_site = sp["id"].isin(set(ds["id"]))
q_gain = sp[(sp["bucket"] == 1) & sp["hc"].isin((3, 5)) & has_site & (sp["nres"] <= 1000)]["id"]
ctrl_all = sp[(sp["bucket"] == 0) & (sp["hc"] == 1) & has_site & (sp["nres"] <= 1000)]["id"].to_numpy()
q_ctrl = pd.Series(rng.choice(ctrl_all, size=min(6000, len(ctrl_all)), replace=False))
pool = sp[(sp["bucket"] == 0) & has_site & (sp["nres"] <= 1000)]["id"]
e5 = sp[(sp["tax"] == 9606) & sp["id"].isin(set(dv["id"])) & (sp["sf"] != "")]["id"]
lists = {"e1b_q_gain": q_gain, "e1b_q_ctrl": q_ctrl, "e1b_pool": pool, "e5_human": e5}
for k, v in lists.items():
    (D / f"{k}.txt").write_text("\n".join(v) + "\n")
    log(f"{k}: {len(v):,}")


def read_fasta(path, want):
    out, cur, keep = {}, None, False
    with open(path) as fh:
        for line in fh:
            if line[0] == ">":
                cur = line[1:].strip()
                keep = cur in want
            elif keep:
                out[cur] = line.strip()
    return out


allids = set().union(*[set(v) for v in lists.values()])
aa = read_fasta(OUT / "seqs/all_aa.fasta", allids)
di = read_fasta(OUT / "seqs/all_3di.fasta", allids)
log(f"sequences found: aa {len(aa):,} 3di {len(di):,} of {len(allids):,}")
for k, v in lists.items():
    ids = [i for i in v if i in aa and i in di and len(aa[i]) == len(di[i])]
    with open(D / f"{k}_aa.fasta", "w") as fa, open(D / f"{k}_3di.fasta", "w") as fd:
        for i in ids:
            fa.write(f">{i}\n{aa[i]}\n")
            fd.write(f">{i}\n{di[i]}\n")
    log(f"{k}: {len(ids):,} sequences written")
