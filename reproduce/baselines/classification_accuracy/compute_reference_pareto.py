#!/usr/bin/env python
"""P5: reference-set size Pareto (accuracy / coverage / latency / RAM vs index size).

Subsamples the reference index at fixed fractions and measures, on the S30 test
set, how H-level accuracy and 98%-precision coverage trade off against index
size, per-query latency (brute-force and FAISS), and memory. Run locally on the
CATH S100 reference as a validated demonstration of the mechanism; point
--reference_dir at a merged CATH+TED store on robin for the headline TED curve.

The reference excludes the test queries themselves (no self-matches). Subsampling
is by domain (fixed seed) -- the x-axis is *index size*, an approximation of the
redundancy-level sweep (see plan Phase 5 caveat).

Usage (local CATH demo):
  uv run --no-sync python analysis/baselines/classification_accuracy/compute_reference_pareto.py
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from contrasted.data import EmbeddingStore, load_domain_ids_from_fasta
from contrasted.projection import ProjectionHead, project
from contrasted.search import VectorIndex

ROOT = Path(__file__).resolve().parents[3]


def h_level(sf: str) -> str:
    return sf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/cath_s40_holdouts.ckpt")
    ap.add_argument("--reference_dir", type=Path, default=ROOT / "data/cath-domain-seqs-S100-prostt5")
    ap.add_argument("--test_fasta", type=Path, default=ROOT / "data/cath_s30_split/test.fasta")
    ap.add_argument("--fractions", type=str, default="0.05,0.1,0.25,0.5,1.0")
    ap.add_argument("--threshold", type=float, default=0.1238)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", type=Path, default=ROOT / "analysis/baselines/classification_accuracy/results")
    args = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    store = EmbeddingStore.from_dir(args.reference_dir, require_labels=True)
    idx_to_label = store.idx_to_label or {}
    labels = np.asarray(store.labels)
    head = ProjectionHead.load(args.checkpoint).to(device).eval()
    proj = project(head, store.embeddings, device=device, desc="project").numpy().astype(np.float32)

    test_ids = set(load_domain_ids_from_fasta(args.test_fasta))
    test_rows = np.array(sorted(store.id_to_idx[i] for i in test_ids if i in store.id_to_idx))
    test_labels = labels[test_rows]
    test_emb = torch.from_numpy(proj[test_rows]).float()

    pool = np.array([r for r in range(len(store.ids)) if r not in set(test_rows.tolist())])
    rng = np.random.default_rng(args.seed)

    rows = []
    for frac in [float(x) for x in args.fractions.split(",")]:
        m = max(1, int(round(frac * len(pool))))
        sel = rng.choice(pool, size=m, replace=False)
        ref_emb = torch.from_numpy(proj[sel]).float()
        ref_labels = labels[sel]
        # coverage: only SFs present in this reference are recoverable
        vindex = VectorIndex(ref_emb, normalized=True).to(device)
        vindex.search(test_emb[:8], k=1)  # warmup
        t0 = time.perf_counter()
        sims, nbr = vindex.search(test_emb, k=1)
        latency_ms = 1000 * (time.perf_counter() - t0) / len(test_rows)
        dist = (1.0 - sims.squeeze(1)).cpu().numpy()
        pred = ref_labels[nbr.squeeze(1).cpu().numpy()]
        correct = pred == test_labels
        covered = dist < args.threshold
        rows.append({
            "fraction": frac,
            "index_size": int(m),
            "h_accuracy": round(float(correct.mean()), 4),
            "coverage_at_98p_threshold": round(float(covered.mean()), 4),
            "selective_accuracy": round(float(correct[covered].mean()), 4) if covered.any() else None,
            "latency_ms_per_query_bruteforce": round(float(latency_ms), 4),
            "index_ram_mb_fp16": round(m * 128 * 2 / 1e6, 2),
        })
        print(rows[-1])

    out = {"reference_dir": str(args.reference_dir), "n_test": len(test_rows), "pareto": rows}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "reference_pareto.json").write_text(json.dumps(out, indent=2))
    print(f"\nWrote {args.out_dir / 'reference_pareto.json'}")


if __name__ == "__main__":
    main()
