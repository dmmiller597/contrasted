"""Step 4a: member sequences for one profile HMM per putative superfamily (TEDLH construction).

For every cluster with >= hmm_min_s50 S50 clusters: its S50 representative sequences (largest S50 clusters first, at most
max_input), the cluster's representative domain first. Sequences are read in one pass over the TED sequence store.
Writes one FASTA per cluster to SHM/hits/C<k> (short names: ffindex and HHR truncate long TED ids) and hmm_clusters.tsv.
Usage: s4a_members.py CONFIG
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

CFG = json.load(open(sys.argv[1]))
P, PAR, R = CFG["paths"], CFG["params"], CFG["resources"]
W = Path(P["work"]); OUT = W / "s4_homology"; OUT.mkdir(parents=True, exist_ok=True)
HITS = Path(R["shm"]) / "s4" / "hits"; HITS.mkdir(parents=True, exist_ok=True)
MAX_INPUT = 1000  # sequences handed to the MSA step; the TEDLH reduction (70% identity, <= 300) is applied afterwards
t0 = time.time(); log = lambda m: print(f"[s4a {time.time() - t0:7.0f}s] {m}", flush=True)


def main() -> None:
    t = PAR["merge_threshold"]
    lab = np.load(W / f"s2_merge/labels_t{t}.npy"); cl = pd.read_parquet(W / f"s2_merge/clusters_t{t}.parquet")
    unit_pos = np.load(P["unit_rep_pos"]); s50_pos = np.load(P["s50_rep_pos"]); rows = np.load(P["store_rowmap"])
    reps = np.unique(unit_pos); dom_u = np.searchsorted(reps, unit_pos)
    elig = cl[cl.s50 >= PAR["hmm_min_s50"]].sort_values(["s50", "cluster"], ascending=[False, True])
    if os.environ.get("NSF_LIMIT"):  # smoke tests only: the largest N putative superfamilies
        elig = elig.head(int(os.environ["NSF_LIMIT"]))
    elig = elig.reset_index(drop=True)
    elig["name"] = [f"C{k}" for k in range(len(elig))]
    elig["rep_pos"] = reps[elig.rep_unit.values]                       # representative domain of the representative unit
    s50_size = np.bincount(s50_pos, minlength=len(s50_pos))
    is_s50rep = s50_pos == np.arange(len(s50_pos))
    d = pd.DataFrame({"pos": np.flatnonzero(is_s50rep)}); d["cluster"] = lab[dom_u[d.pos.values]]; d["size"] = s50_size[d.pos.values]
    d = d[d.cluster.isin(set(elig.cluster))].sort_values(["cluster", "size"], ascending=[True, False])
    d = d.groupby("cluster").head(MAX_INPUT)
    members = {c: g.pos.tolist() for c, g in d.groupby("cluster")}
    need = np.zeros(len(rows), bool); need[d.pos.values] = True; need[elig.rep_pos.values] = True
    want_rows = {int(r): int(p) for p, r in zip(np.flatnonzero(need), rows[need])}
    log(f"{len(elig):,} clusters; {len(want_rows):,} sequences to read")
    seq, r, keep = {}, -1, False
    with open(P["aa_fasta"]) as f:
        for line in f:
            if line[0] == ">":
                r += 1; keep = r in want_rows
            elif keep:
                seq[want_rows[r]] = seq.get(want_rows[r], "") + line.strip()
    log(f"read {len(seq):,} sequences")
    missing = len(want_rows) - len(seq)
    assert missing <= 0.001 * len(want_rows), f"{missing:,} member sequences not found in the sequence store"
    for name, c, rp in zip(elig.name, elig.cluster, elig.rep_pos):
        order = [rp] + [p for p in members.get(c, []) if p != rp]
        with open(HITS / name, "w") as o:
            o.write("".join(f">{name if j == 0 else name + '_' + str(j)}\n{seq[p]}\n" for j, p in enumerate(order) if p in seq))
    elig[["name", "cluster", "units", "domains", "s50", "rep_unit", "rep_pos"]].to_csv(OUT / "hmm_clusters.tsv", sep="\t", index=False)
    log("DONE")


if __name__ == "__main__":
    main()
