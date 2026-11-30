#!/usr/bin/env python3
"""Fig. 5d near misses under the full assignment rule (review.md M15, 2026-11-16; runs on Robin).

The calibrated rule is d <= cutoff AND length ratio >= 0.60, but the Fig. 5d near-miss curve counts by distance only.
This script (1) writes the 1-NN length ratio of every TED v6 domain in ContrasTED store order (column 5 of the kNN
annotations, the same file that gave dist_contrasted.npy), checking row order and distances against the stored arrays,
and (2) recounts the near misses with the length criterion, and (3) places the domains with d < 0.25 that failed only
the length criterion in the Fig. 5a outcomes.

usage: 34_fig5_nearmiss_length.py OUTDIR
"""

import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

S = "/SAN/orengolab/cath_plm/contrasted/ted_v6/"
V3 = S + "unassigned_protocol_v1/natcomms_v3_2026-11-08/"
A = S + "unassigned_protocol_v1/assignment_audit_2026-11-05/aligned_296M/"
KNN = (
    S
    + "assignments/s95_knn1_d0.26948_len0.60/ted_v6_s95_knn1_d0.26948_len0.60_annotations.tsv"
)
IDS = S + "projected_s20_seed40/ids.txt"
N = 296_093_143
MIN_RATIO = 0.60
NAMES = [
    "ContrasTED superfamily",
    "Foldseek superfamily",
    "Candidate novel fold",
    "Near miss",
    "Short",
    "Fold only",
    "Low confidence or non-globular",
    "Matches known structure",
]


def length_ratio_array(path: str) -> np.ndarray:
    if os.path.exists(path):
        return np.load(path, mmap_mode="r")
    with open(IDS, "rb") as f:
        ids = f.read().decode().split("\n")
    if ids[-1] == "":
        ids.pop()
    assert len(ids) == N
    dist = np.load(V3 + "arrays/dist_contrasted.npy", mmap_mode="r")
    ratio = np.full(N, np.nan, np.float32)
    proc = subprocess.Popen(f"cut -f1,4,5 {KNN}", shell=True, stdout=subprocess.PIPE)
    k = 0
    for ch in pd.read_csv(
        proc.stdout, sep="\t", dtype={"query_id": str}, chunksize=10_000_000
    ):
        n = len(ch)
        if ch["query_id"].tolist() != ids[k : k + n]:
            raise SystemExit(f"kNN row order differs from the store at row {k}")
        stored = dist[k : k + n].astype(np.float32)
        if not np.allclose(ch["distance"].to_numpy(np.float32), stored, atol=1e-3):
            raise SystemExit(f"distance differs from dist_contrasted.npy near row {k}")
        ratio[k : k + n] = ch["length_ratio"].to_numpy(np.float32)
        k += n
        print(f"rows {k:,}", flush=True)
    assert proc.wait() == 0 and k == N and not np.isnan(ratio).any()
    np.save(path, ratio)
    return ratio


def main(out: str) -> None:
    os.makedirs(out, exist_ok=True)
    ratio = length_ratio_array(V3 + "arrays/length_ratio_contrasted.npy")
    b = np.load(V3 + "partition_v11/domain_bucket.npy")
    unc = np.flatnonzero(b != 0)
    b = b[unc]
    d = np.load(V3 + "arrays/dist_contrasted.npy", mmap_mode="r")[unc].astype(
        np.float32
    )
    r = np.asarray(ratio[unc], dtype=np.float32)
    ns = np.load(V3 + "partition/props_nsse.npy", mmap_mode="r")[unc]
    # Fig. 5a outcomes, as in 30_fig5_outcomes.py
    o = np.full(len(b), -1, np.int8)
    rules = [
        b == 1,
        b == 2,
        b == 27,
        (d >= 0.25) & (d < 0.30),
        (ns >= 0) & (ns < 6),
        np.isin(b, [3, 4, 5]),
        np.isin(b, [10, 11, 12, 22, 23]),
        np.isin(b, [20, 21, 24, 25, 26]),
    ]
    for k, m in enumerate(rules):
        o[(o < 0) & m] = k
    assert (o >= 0).all()

    pool = (b != 1) & (b != 2)  # the Fig. 5d population
    ok = r >= MIN_RATIO
    res = {"pool": int(pool.sum())}
    for lo, hi, tag in ((0.25, 0.30, "d_0.25_0.30"), (0.25, 0.35, "d_0.25_0.35")):
        band = pool & (d >= lo) & (d < hi)
        res[tag] = {
            "all": int(band.sum()),
            "length_ok": int((band & ok).sum()),
            "length_ok_ge6sse": int((band & ok & (ns >= 6)).sum()),
        }
    near = o == 3
    res["fig5a_near_miss"] = {
        "all": int(near.sum()),
        "length_ok": int((near & ok).sum()),
    }
    below = pool & (d < 0.25)
    res["d_below_0.25"] = {
        "all": int(below.sum()),
        "length_fail": int((below & ~ok).sum()),
        "outcomes": {
            NAMES[k]: int(((o == k) & below).sum())
            for k in range(len(NAMES))
            if ((o == k) & below).any()
        },
    }
    edges = np.round(np.arange(0.25, 0.4501, 0.005), 3)
    h_all, _ = np.histogram(d[pool], edges)
    h_ok, _ = np.histogram(d[pool & ok], edges)
    pd.DataFrame(
        {
            "d_lo": edges[:-1],
            "d_hi": edges[1:],
            "domains": h_all,
            "domains_length_ok": h_ok,
        }
    ).to_csv(
        out + "/nearmiss_curve_length.tsv", sep="\t", index=False, float_format="%.3f"
    )
    json.dump(res, open(out + "/nearmiss_length.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
