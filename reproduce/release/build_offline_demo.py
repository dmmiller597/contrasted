"""Derive the small offline demo from the locked CATH S20 inputs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from contrasted.annotate import AnnotateConfig, annotate
from contrasted.data import EmbeddingStore, read_fasta_sequences
from contrasted.projection import ProjectionHead, project
from contrasted.search import VectorIndex

ROOT = Path(__file__).resolve().parents[2]


def build(output: Path) -> None:
    torch.set_num_threads(1)
    with (ROOT / "tests/fixtures/s20/production_fp32.tsv").open(newline="") as stream:
        frozen = list(csv.DictReader(stream, delimiter="\t"))
    self_hits = [r["query_id"] for r in frozen if r["query_id"] == r["top1_db_id"]]
    ref_ids = [self_hits[i] for i in np.linspace(0, len(self_hits) - 1, 18, dtype=int)]
    store = EmbeddingStore.from_dir(
        ROOT / "data/embeddings/cath-s100-aa3di-concat-s20", require_labels=True
    )
    seqs = read_fasta_sequences(ROOT / "data/cath_s20_split/test.fasta")
    base = ProjectionHead.load(ROOT / "checkpoints/production/aa3di_s20_seed40_head.pt")
    head = ProjectionHead(2048, 16, 128, dropout=0.1).eval()
    # Retain the hidden units with the largest columns in the output weights.
    with torch.no_grad():
        keep = base.net[4].weight.norm(dim=0).topk(16).indices.sort().values
        head.net[0].weight.copy_(base.net[0].weight[keep])
        head.net[0].bias.copy_(base.net[0].bias[keep])
        for name in ("weight", "bias", "running_mean", "running_var"):
            getattr(head.net[1], name).copy_(getattr(base.net[1], name)[keep])
        head.net[4].weight.copy_(base.net[4].weight[:, keep])
        head.net[4].bias.copy_(base.net[4].bias)

    def rows(ids):
        return [store.id_to_idx[did] for did in ids]

    def project_ids(ids):
        return project(head, store.embeddings, rows(ids), desc=None)

    ref_lens = [len(seqs[did]) for did in ref_ids]
    assert store.idx_to_label is not None and store.labels is not None
    index = VectorIndex(
        project_ids(ref_ids), ids=ref_ids, lengths=ref_lens,
        labels=[store.idx_to_label[store.labels[row]] for row in rows(ref_ids)],
        normalized=True,
    )
    pool = [did for did in seqs if did not in ref_ids]
    scores, neighbors = index.search(project_ids(pool), 1)
    rejected_distance = []
    rejected_length = []
    for did, score, row in zip(pool, scores[:, 0].tolist(), neighbors[:, 0].tolist(),
                               strict=True):
        a, b = len(seqs[did]), ref_lens[row]
        ratio = min(a, b) / max(a, b)
        if 1 - score > 0.28 and ratio >= 0.65:
            rejected_distance.append(did)
        if 1 - score < 0.22 and ratio < 0.5:
            rejected_length.append(did)
    ids = ref_ids + [rejected_distance[0], rejected_length[0]]
    lengths = np.array([len(seqs[did]) for did in ids], dtype=np.int64)

    store_out = EmbeddingStore(
        store.embeddings[rows(ids)], ids, None, {did: i for i, did in enumerate(ids)},
        lengths=lengths,
    )
    store_out.save(
        output / "embeddings",
        extra_metadata={"modality": "aa_3di_concat", "source": "CATH v4.4 locked S20 test"},
    )
    fasta = output / "queries.fasta"
    fasta.write_text("".join(f">{did}\n{seqs[did]}\n" for did in ids))
    head_path = head.save(output / "demo_head.pt")
    index_path = output / "demo_index.pt"
    index.save(index_path)
    hits = annotate(AnnotateConfig(
        input=fasta, embedding_dir=output / "embeddings", head=head_path, index=index_path,
        output=output / "expected_annotations.tsv", device="cpu",
        num_threads=1, return_distance=False, return_confidence=True,
    ))
    assert sum(hit.predicted_annotation == "unknown" for hit in hits) == 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="A fresh output directory.")
    build(parser.parse_args().output)
