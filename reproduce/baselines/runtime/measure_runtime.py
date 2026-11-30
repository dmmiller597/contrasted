#!/usr/bin/env python
"""P8: per-stage runtime / scalability of the ContrasTED inference pipeline.

Measures, on the local machine (hardware recorded in the output), the stages
that substantiate the "single forward pass + lookup, no MSA/alignment" claim:
  - projection throughput (domains/s) through the 2-layer head
  - FAISS index build time
  - 1-NN query latency, brute-force (search.py) vs FAISS IndexFlatIP
  - index memory footprint (128-d x N x dtype)

The 21M-scale graph-build / Leiden timings are read from the discovery
run_summary.json (already computed). Baseline head-to-head wall-clock
(Foldseek/MMseqs2/Progres) is staged separately (needs their reference DBs).

Usage:
  uv run --no-sync python analysis/baselines/runtime/measure_runtime.py
"""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from contrasted.data import EmbeddingStore
from contrasted.projection import ProjectionHead, project
from contrasted.search import VectorIndex

ROOT = Path(__file__).resolve().parents[3]


def main() -> None:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    store = EmbeddingStore.from_dir(ROOT / "data/cath-domain-seqs-S100-prostt5", require_labels=True)
    head = ProjectionHead.load(ROOT / "checkpoints/cath_s40_holdouts.ckpt").to(device).eval()
    n = len(store.ids)

    # 1) Projection throughput (raw 1024-d -> 128-d).
    t0 = time.perf_counter()
    proj = project(head, store.embeddings, device=device, desc="project").numpy().astype(np.float32)
    t_proj = time.perf_counter() - t0

    # 2) FAISS index build + query latency vs brute force.
    faiss_build = faiss_qps = None
    try:
        import faiss
        t0 = time.perf_counter()
        fidx = faiss.IndexFlatIP(proj.shape[1])
        fidx.add(proj)
        faiss_build = time.perf_counter() - t0
        q = proj[:699]
        t0 = time.perf_counter()
        fidx.search(q, 1)
        faiss_qps = len(q) / (time.perf_counter() - t0)
    except ImportError:
        pass

    # brute-force (search.py) query latency
    vindex = VectorIndex(torch.from_numpy(proj).float(), normalized=True).to(device)
    q = torch.from_numpy(proj[:699]).float()
    # warmup
    vindex.search(q, k=1)
    t0 = time.perf_counter()
    vindex.search(q, k=1)
    bf_qps = 699 / (time.perf_counter() - t0)

    # 3) discovery-scale timings from run_summary.json
    rs = json.loads((ROOT / "outputs/knn_leiden_joint_s100_ted_s40_holdouts_res015/run_summary.json").read_text())
    buckets = rs.get("buckets", [])
    total_graph_sec = sum(b.get("elapsed_sec", 0) for b in buckets)
    largest = max(buckets, key=lambda b: b.get("n_samples", 0)) if buckets else {}

    out = {
        "hardware": f"{platform.processor() or platform.machine()} / {platform.system()} {platform.release()}",
        "device": device,
        "n_reference_domains": n,
        "projection": {
            "seconds": round(t_proj, 3),
            "domains_per_sec": round(n / t_proj, 1),
        },
        "index": {
            "faiss_build_sec": round(faiss_build, 4) if faiss_build else None,
            "faiss_query_per_sec": round(faiss_qps, 1) if faiss_qps else None,
            "bruteforce_query_per_sec": round(bf_qps, 1),
            "memory_mb_128d_fp16": round(n * 128 * 2 / 1e6, 1),
            "memory_mb_128d_fp32": round(n * 128 * 4 / 1e6, 1),
        },
        "discovery_scale_21M": {
            "total_graph+leiden_sec": round(total_graph_sec, 1),
            "total_graph+leiden_hr": round(total_graph_sec / 3600, 2),
            "largest_bucket_t_code": largest.get("t_code"),
            "largest_bucket_n": largest.get("n_samples"),
            "largest_bucket_sec": round(largest.get("elapsed_sec", 0), 1),
            "n_buckets": len(buckets),
        },
    }
    out_dir = ROOT / "benchmarks" / "runtime" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "runtime.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
