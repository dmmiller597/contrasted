#!/usr/bin/env python3
"""k-NN-1 TED v6 against CATH S95 class 1/2/3, with distance and length gates.

Accepts a query when both hold:

* ``1 - cosine <= --distance-cutoff`` (default 0.26948)
* ``min(Lq, Lt) / max(Lq, Lt) >= --min-length-ratio`` (default 0.60)

Streams the 128-d store. Never loads 296M predictions into RAM.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import tempfile
from pathlib import Path

import numpy as np
import torch

from contrasted.annotate import UNKNOWN
from contrasted.search import VectorIndex
from contrasted.utils import get_device

logger = logging.getLogger(__name__)

KNN_CUTOFF = 0.26948
MIN_LENGTH_RATIO = 0.60


def iter_ids(path: Path):
    with path.open() as handle:
        for line in handle:
            domain_id = line.strip()
            if domain_id:
                yield domain_id


def length_ratio(query_len: int, target_len: int) -> float:
    """min(Lq, Lt) / max(Lq, Lt). Zero if either length is non-positive."""
    if query_len <= 0 or target_len <= 0:
        return 0.0
    return min(query_len, target_len) / max(query_len, target_len)


def assign_knn1(
    embeddings: np.ndarray,
    ids_path: Path,
    query_lengths: np.ndarray,
    index: VectorIndex,
    target_lengths: np.ndarray,
    out_path: Path,
    *,
    distance_cutoff: float,
    min_length_ratio: float,
    block: int,
    search_chunk_size: int,
) -> dict[str, int | float]:
    n = int(embeddings.shape[0])
    if query_lengths.shape != (n,):
        raise RuntimeError(
            f"query lengths shape {query_lengths.shape} != ({n},)"
        )
    if len(index) != int(target_lengths.shape[0]):
        raise RuntimeError(
            f"index has {len(index)} rows, target_lengths {target_lengths.shape}"
        )
    labels = list(index.labels) if index.labels is not None else None
    neighbor_ids = list(index.ids) if index.ids is not None else None
    if not labels or not neighbor_ids:
        raise ValueError("k-NN index requires ids and labels")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_name = tempfile.mkstemp(
        dir=out_path.parent, suffix=".tmp", prefix=out_path.stem
    )
    tmp_path = Path(tmp_name)
    n_unknown = 0
    n_accepted = 0
    n_fail_distance = 0
    n_fail_length = 0
    n_fail_both = 0
    ids = iter_ids(ids_path)
    try:
        with open(tmp_fd, "w", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t")
            writer.writerow(
                [
                    "query_id",
                    "predicted_annotation",
                    "neighbor_id",
                    "distance",
                    "length_ratio",
                ]
            )
            for start in range(0, n, block):
                stop = min(start + block, n)
                batch_n = stop - start
                batch_ids = []
                for _ in range(batch_n):
                    try:
                        batch_ids.append(next(ids))
                    except StopIteration as exc:
                        raise RuntimeError(
                            f"ids.txt ended at row {start + len(batch_ids)}"
                        ) from exc
                queries = torch.from_numpy(
                    np.asarray(embeddings[start:stop], dtype=np.float32)
                )
                similarities, neighbor_rows = index.search(
                    queries, k=1, chunk_size=search_chunk_size
                )
                distances = (1.0 - similarities).cpu().numpy().reshape(-1)
                rows = neighbor_rows.cpu().numpy().reshape(-1)
                q_lens = np.asarray(query_lengths[start:stop])
                for i, domain_id in enumerate(batch_ids):
                    row = int(rows[i])
                    dist = float(distances[i])
                    ratio = length_ratio(int(q_lens[i]), int(target_lengths[row]))
                    dist_ok = dist <= distance_cutoff
                    len_ok = ratio >= min_length_ratio
                    if dist_ok and len_ok:
                        annotation = labels[row]
                        n_accepted += 1
                    else:
                        annotation = UNKNOWN
                        n_unknown += 1
                        if not dist_ok and not len_ok:
                            n_fail_both += 1
                        elif not dist_ok:
                            n_fail_distance += 1
                        else:
                            n_fail_length += 1
                    writer.writerow(
                        [
                            domain_id,
                            annotation,
                            neighbor_ids[row],
                            dist,
                            f"{ratio:.6f}",
                        ]
                    )
                if (start // block) % 20 == 0:
                    logger.info("assigned %s / %s", f"{stop:,}", f"{n:,}")
            leftover = next(ids, None)
            if leftover is not None:
                raise RuntimeError(f"ids.txt has extra ids (next={leftover!r})")
        tmp_path.replace(out_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return {
        "n_queries": n,
        "accepted": n_accepted,
        "unknown": n_unknown,
        "fail_distance_only": n_fail_distance,
        "fail_length_only": n_fail_length,
        "fail_both": n_fail_both,
        "coverage": n_accepted / n if n else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedding-dir", type=Path, required=True)
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--query-lengths", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--distance-cutoff", type=float, default=KNN_CUTOFF)
    parser.add_argument("--min-length-ratio", type=float, default=MIN_LENGTH_RATIO)
    parser.add_argument("--block", type=int, default=32_768)
    parser.add_argument("--search-chunk-size", type=int, default=4096)
    parser.add_argument("--device", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    store = args.embedding_dir
    embeddings = np.load(store / "embeddings.npy", mmap_mode="r")
    query_lengths = np.load(args.query_lengths, mmap_mode="r")
    index_path = args.index_dir / "index.pt"
    lengths_path = args.index_dir / "target_lengths.npy"
    device = torch.device(args.device) if args.device else get_device()
    index = VectorIndex.load(index_path, device=device)
    target_lengths = np.load(lengths_path)
    logger.info(
        "k-NN index: %d S95 domains, dim %d on %s",
        len(index),
        index.dim,
        device,
    )
    if embeddings.shape[1] != index.dim:
        raise RuntimeError(
            f"store width {embeddings.shape[1]} != index dim {index.dim}"
        )

    cutoff = float(args.distance_cutoff)
    ratio = float(args.min_length_ratio)
    stem = f"ted_v6_s95_knn1_d{cutoff:.5f}_len{ratio:.2f}"
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    tsv_path = out_dir / f"{stem}_annotations.tsv"
    summary_path = out_dir / "summary.json"
    if tsv_path.exists() and not args.overwrite:
        raise FileExistsError(f"{tsv_path} exists; pass --overwrite")

    counts = assign_knn1(
        embeddings,
        store / "ids.txt",
        query_lengths,
        index,
        target_lengths,
        tsv_path,
        distance_cutoff=cutoff,
        min_length_ratio=ratio,
        block=args.block,
        search_chunk_size=args.search_chunk_size,
    )
    summary = {
        **counts,
        "distance_cutoff": cutoff,
        "min_length_ratio": ratio,
        "method": "knn",
        "k": 1,
        "index": str(index_path),
        "n_gallery": len(index),
        "embedding_dir": str(store),
        "query_lengths": str(args.query_lengths),
        "annotations_tsv": str(tsv_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    logger.info("Wrote %s\n%s", tsv_path, json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
