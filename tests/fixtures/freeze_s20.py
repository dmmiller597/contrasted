"""Freeze locked S20 nearest-neighbour results from the pre-release implementation.

Run with the three production heads, production index and locked data installed
in a source checkout. To regenerate after the redesign, put the frozen source
revision's src directory first on PYTHONPATH.
"""

from __future__ import annotations

import argparse
import csv
import json
from inspect import signature
from pathlib import Path

import torch

from contrasted.data import (
    EmbeddingStore,
    load_domain_ids_from_fasta,
    load_domain_lengths_from_fasta,
)
from contrasted.projection import ProjectionHead, project
from contrasted.search import VectorIndex

ROOT = Path(__file__).resolve().parents[2]
FROZEN_REVISION = "7b0514826bb61dae98fe37b8b8e82bb14ad8d8d0"


def freeze(root: Path, output: Path) -> dict:
    import faiss

    if "backend" in signature(VectorIndex.search).parameters:
        raise RuntimeError(f"Run with {FROZEN_REVISION}'s src directory on PYTHONPATH.")
    torch.set_num_threads(4)
    faiss.omp_set_num_threads(4)
    split = root / "data/cath_s20_split"
    store = EmbeddingStore.from_dir(
        root / "data/embeddings/cath-s100-aa3di-concat-s20", require_labels=True
    )
    query_ids = load_domain_ids_from_fasta(split / "test.fasta")
    query_lengths = load_domain_lengths_from_fasta(split / "test.fasta")
    train_ids = load_domain_ids_from_fasta(split / "train.fasta")
    train_set = set((split / "train_ids.txt").read_text().split())
    assert len(query_ids) == 1028 and len(train_ids) == 116301
    assert train_set == set(train_ids)
    assert store.labels is not None and store.idx_to_label is not None

    def rows(ids):
        return [store.id_to_idx[did] for did in ids]

    def labels(ids):
        return [store.idx_to_label[store.labels[row]] for row in rows(ids)]

    truth = labels(query_ids)
    production = VectorIndex.load(root / "checkpoints/cath_s95_index.pt")
    assert len(production) == 71806
    assert production.ids and production.labels and production.lengths
    keep = [i for i, did in enumerate(production.ids) if did in train_set]
    assert len(keep) == 68962
    calibration = VectorIndex(
        production.embeddings[keep],
        [production.ids[i] for i in keep],
        [production.labels[i] for i in keep],
        [production.lengths[i] for i in keep],
        normalized=True,
    )
    output.mkdir(parents=True, exist_ok=True)

    def record(name, index, similarities, neighbors, *, gated=False):
        assert index.ids is not None and index.labels is not None
        records = []
        # Historical search computed 1 - similarity in the search dtype.
        for did, row, dist in zip(
            query_ids,
            neighbors.ravel().tolist(),
            (1 - similarities).ravel().tolist(),
            strict=True,
        ):
            label = index.labels[row]
            if gated:
                assert index.lengths is not None
                a, b = query_lengths[did], index.lengths[row]
                if dist > 0.25 or min(a, b) / max(a, b) < 0.60:
                    label = "unknown"
            records.append((did, index.ids[row], label, dist))
        with (output / f"{name}.tsv").open("w", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
            writer.writerow(
                ("query_id", "top1_db_id", "predicted_annotation", "distance")
            )
            writer.writerows(records)
        return records

    def fp32(index, queries):
        ref = index.embeddings.float().contiguous().numpy()
        q = torch.nn.functional.normalize(queries.float(), dim=1).contiguous().numpy()
        flat = faiss.IndexFlatIP(index.dim)
        flat.add(ref)
        scores, indices = flat.search(q, 1)
        return torch.from_numpy(scores), torch.from_numpy(indices)

    summary: dict = {"source_revision": FROZEN_REVISION, "table1_correct": {}}
    train_rows = rows(train_ids)
    train_labels = labels(train_ids)
    for seed in (40, 41, 42):
        head = ProjectionHead.load(
            root / f"checkpoints/production/aa3di_s20_seed{seed}_head.pt"
        )
        queries = project(head, store.embeddings, rows(query_ids))
        train = VectorIndex(
            project(head, store.embeddings, train_rows),
            train_ids,
            train_labels,
            normalized=True,
        )
        results = record(
            f"table1_seed{seed}", train, *train.search(queries, k=1, chunk_size=256)
        )
        summary["table1_correct"][str(seed)] = sum(
            row[2] == true for row, true in zip(results, truth, strict=True)
        )
        if seed == 40:
            deployed = record(
                "production_fp16",
                production,
                *production.search(queries, k=1, chunk_size=256),
                gated=True,
            )
            summary["production"] = {
                "assigned": sum(row[2] != "unknown" for row in deployed),
                "unknown": sum(row[2] == "unknown" for row in deployed),
                "self_retrievals": sum(row[0] == row[1] for row in deployed),
            }
            record(
                "production_fp32", production, *fp32(production, queries), gated=True
            )
            old = record(
                "calibration_fp16",
                calibration,
                *calibration.search(queries, k=1, chunk_size=256),
            )
            new = record("calibration_fp32", calibration, *fp32(calibration, queries))
            summary["calibration_changed_ids"] = [
                a[0] for a, b in zip(old, new, strict=True) if a[1] != b[1]
            ]
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "tests/fixtures/s20")
    args = parser.parse_args()
    print(json.dumps(freeze(args.root, args.output), indent=2))
