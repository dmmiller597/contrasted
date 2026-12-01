"""Step 2: average-linkage merge of units into putative superfamilies.

Clusters merge, closest first, while their mean pairwise ContrasTED distance over all member domains is <= thr and a
fold-matched unit pair between them lies within thr (so only pairs with d <= thr are passed to the merge as links).
Exact mean distance from unit sum vectors: 1 - S_A.S_B / (n_A n_B). C++ implementation (gavg); the main threshold and
the sensitivity thresholds run in parallel (one core each).

Outputs per threshold t: labels_t{t}.npy (cluster root per unit), clusters_t{t}.parquet (one row per cluster: units,
domains, S50 clusters, representative unit = unit with most domains) and a summary with size tiers.
Usage: s2_merge.py CONFIG
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

CFG = json.load(open(sys.argv[1]))
P, PAR, T = CFG["paths"], CFG["params"], CFG["tools"]
W = Path(P["work"]); OUT = W / "s2_merge"; OUT.mkdir(parents=True, exist_ok=True)
SHM = Path(CFG["resources"]["shm"]) / "s2"; SHM.mkdir(parents=True, exist_ok=True)
t0 = time.time()
log = lambda m: print(f"[s2 {time.time() - t0:7.0f}s] {m}", flush=True)


def main() -> None:
    unit_pos = np.load(P["unit_rep_pos"]); s50_pos = np.load(P["s50_rep_pos"])
    reps = np.unique(unit_pos); U = len(reps); dom_u = np.searchsorted(reps, unit_pos); n = len(unit_pos)
    dom_per_u = np.bincount(dom_u, minlength=U).astype(np.float64)
    s50_u = np.bincount((np.unique(dom_u.astype(np.int64) * n + s50_pos) // n).astype(np.int64), minlength=U)
    S = np.load(P["unit_sums"]).astype(np.float32)
    assert S.shape[0] == U, "unit sums do not match the unit set"
    assert sum(1 for _ in open(P["unit_reps"])) == U, "unit_reps.txt does not match the unit set (pair indices would be wrong)"
    S.tofile(SHM / "S.bin"); dom_per_u.tofile(SHM / "n.bin")
    z = np.load(W / "s1_pairs/pairs.npz"); a, b, d = z["a"], z["b"], z["d"]
    k0 = d <= max([PAR["merge_threshold"], *PAR["sensitivity_thresholds"]]); a, b, d = a[k0], b[k0], d[k0]
    log(f"{U:,} units, {len(a):,} fold-matched pairs within the largest threshold")
    thresholds = [PAR["merge_threshold"], *PAR["sensitivity_thresholds"]]
    procs = {}
    for t in thresholds:
        k = d <= t
        np.stack([a[k], b[k]], 1).astype(np.int32).tofile(SHM / f"edges_{t}.bin")
        log(f"t={t}: {k.sum():,} links")
        procs[t] = subprocess.Popen([T["gavg"], str(U), str(S.shape[1]), str(t), str(SHM / f"edges_{t}.bin"), str(SHM / "S.bin"),
                                     str(SHM / "n.bin"), str(SHM / f"lab_{t}.bin"), str(OUT / f"merges_t{t}.tsv")],
                                    stderr=open(OUT / f"gavg_t{t}.log", "w"))
    del a, b, d, z
    summary = {}
    for t, p in procs.items():
        if p.wait() != 0:
            raise SystemExit(f"gavg failed for t={t}")
        lab = np.fromfile(SHM / f"lab_{t}.bin", np.int32); np.save(OUT / f"labels_t{t}.npy", lab)
        cl = pd.DataFrame({"cluster": lab, "domains": dom_per_u.astype(np.int64), "s50": s50_u, "unit": np.arange(U)})
        g = cl.groupby("cluster")
        tab = pd.DataFrame({"units": g.size(), "domains": g.domains.sum(), "s50": g.s50.sum(),
                            "rep_unit": cl.sort_values("domains", ascending=False).drop_duplicates("cluster").set_index("cluster").unit})
        tab["rep_unit_name_line"] = tab.rep_unit  # line number in unit_reps.txt
        tab.reset_index().to_parquet(OUT / f"clusters_t{t}.parquet")
        tiers = {str(k): {"clusters": int((tab.s50 >= k).sum()), "domains": int(tab.domains[tab.s50 >= k].sum())}
                 for k in [PAR["report_min_s50"], *PAR["report_tiers"]]}
        summary[str(t)] = {"clusters": int(len(tab)), "largest_domains": int(tab.domains.max()),
                           "largest_frac_pool": float(tab.domains.max() / n), "tiers_by_s50": tiers}
        log(f"t={t}: {summary[str(t)]}")
    json.dump(summary, open(OUT / "summary.json", "w"), indent=1)
    subprocess.run(["rm", "-rf", str(SHM)])
    log("DONE")


if __name__ == "__main__":
    main()
