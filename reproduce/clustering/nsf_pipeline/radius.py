"""Step 1 (candidates): exact radius search over unit centroids on the GPU.

Unit centroid = L2-normalised sum of the member domains' ContrasTED embeddings (production head). Every unordered pair
(i < j) with cosine distance d = 1 - c_i.c_j <= R is found exactly (fp32 matrix products, no TF32, no approximation).

Work is split into query blocks of the upper triangle; each worker (one GPU) takes every n-th block, so two GPUs share
the work evenly. Output per worker: pairs_<rank>_<part>.npz with int32 a, b (a < b) and float16 d, or only counts.

Usage:
  radius.py --sums unit_sums.npy --out DIR --radius 0.40 --rank 0 --world 2 --device cuda:0 [--count-only]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

THRESHOLDS = (0.20, 0.24, 0.30, 0.35, 0.40)


def load_centroids(path: str) -> np.ndarray:
    s = np.load(path, mmap_mode="r")
    c = np.array(s, dtype=np.float32)  # writable copy
    c /= np.linalg.norm(c, axis=1, keepdims=True)
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sums", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--radius", type=float, default=0.40)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--qblock", type=int, default=8192)
    ap.add_argument("--ttile", type=int, default=262144)
    ap.add_argument("--part-pairs", type=int, default=250_000_000, help="pairs per output file")
    ap.add_argument("--count-only", action="store_true")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    t0 = time.time()
    C = torch.from_numpy(load_centroids(args.sums)).to(dev)
    n = C.shape[0]
    sim_min = 1.0 - args.radius
    blocks = list(range(0, n, args.qblock))[args.rank::args.world]
    counts = {t: 0 for t in THRESHOLDS}
    degree = torch.zeros(n, dtype=torch.int64, device=dev)  # pairs within R per unit
    buf_a, buf_b, buf_d, nbuf, part = [], [], [], 0, 0

    def flush():
        nonlocal buf_a, buf_b, buf_d, nbuf, part
        if nbuf == 0:
            return
        np.savez(out / f"pairs_{args.rank}_{part:04d}.npz", a=np.concatenate(buf_a), b=np.concatenate(buf_b), d=np.concatenate(buf_d))
        part += 1; buf_a, buf_b, buf_d, nbuf = [], [], [], 0

    for bi, qs in enumerate(blocks):
        qe = min(qs + args.qblock, n)
        Q = C[qs:qe]
        for ts in range(qs, n, args.ttile):           # upper triangle only: targets from the block start onwards
            te = min(ts + args.ttile, n)
            S = Q @ C[ts:te].T                         # cosine similarity
            ii, jj = torch.nonzero(S >= sim_min, as_tuple=True)
            if ii.numel() == 0:
                continue
            gi = ii + qs; gj = jj + ts
            keep = gi < gj
            gi, gj = gi[keep], gj[keep]
            d = 1.0 - S[ii[keep], jj[keep]]
            for t in THRESHOLDS:
                counts[t] += int((d <= t).sum())
            degree.index_add_(0, gi, torch.ones_like(gi)); degree.index_add_(0, gj, torch.ones_like(gj))
            if not args.count_only:
                buf_a.append(gi.to(torch.int32).cpu().numpy()); buf_b.append(gj.to(torch.int32).cpu().numpy())
                buf_d.append(d.to(torch.float16).cpu().numpy()); nbuf += gi.numel()
                if nbuf >= args.part_pairs:
                    flush()
        if bi % 25 == 0:
            print(f"[rank {args.rank}] block {bi + 1}/{len(blocks)} rows {qs:,} pairs<= {args.radius}: {counts[args.radius]:,} "
                  f"{time.time() - t0:.0f}s", flush=True)
    flush()
    deg = degree.cpu().numpy()
    np.save(out / f"degree_{args.rank}.npy", deg)
    summary = {"rank": args.rank, "world": args.world, "n_units": int(n), "radius": args.radius, "counts": {str(k): v for k, v in counts.items()},
               "seconds": round(time.time() - t0, 1), "parts": part, "count_only": args.count_only}
    json.dump(summary, open(out / f"summary_{args.rank}.json", "w"), indent=1)
    print(f"[rank {args.rank}] DONE {summary}", flush=True)


if __name__ == "__main__":
    main()
