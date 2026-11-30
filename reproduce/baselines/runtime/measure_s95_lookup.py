#!/usr/bin/env python3
"""Single-core throughput of the HomCheck nearest-neighbour lookup.

Exact inner-product search (FAISS IndexFlatIP, one thread) of 10,000 projected
CATH domains against the 71,806 CATH S95 c1-3 reference embeddings used by
HomCheck (production seed-40 head). Writes a JSON summary.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
MERGE = ROOT / "analysis/novel_clusters/contrasted_merge"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--s95-ids", type=Path, default=ROOT / "outputs/cath_s20/homcheck_rule/ids.txt"
    )
    parser.add_argument("--queries", type=int, default=10_000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs/cath_s20/homcheck_rule/lookup_runtime.json",
    )
    args = parser.parse_args()

    import faiss

    faiss.omp_set_num_threads(1)
    ids = (MERGE / "ids.txt").read_text().split()
    row = {domain: i for i, domain in enumerate(ids)}
    embeddings = np.load(MERGE / "emb_prod.npy").astype(np.float32)
    reference_rows = [row[d] for d in args.s95_ids.read_text().split() if d in row]
    reference = np.ascontiguousarray(embeddings[reference_rows])
    rng = np.random.default_rng(0)
    queries = np.ascontiguousarray(
        embeddings[rng.choice(len(embeddings), args.queries, replace=False)]
    )

    index = faiss.IndexFlatIP(reference.shape[1])
    index.add(reference)
    timings = []
    for _ in range(args.repeats):
        start = time.perf_counter()
        index.search(queries, 1)
        timings.append(time.perf_counter() - start)
    best = min(timings)
    summary = {
        "reference_domains": int(reference.shape[0]),
        "dimension": int(reference.shape[1]),
        "queries": args.queries,
        "threads": 1,
        "queries_per_second": round(args.queries / best, 1),
        "index_mb_fp16": round(reference.shape[0] * reference.shape[1] * 2 / 1e6, 1),
        "index_mb_fp32": round(reference.nbytes / 1e6, 1),
    }
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
