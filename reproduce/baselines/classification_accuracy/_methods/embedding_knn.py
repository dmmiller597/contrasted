"""Embedding-based k-NN method implementations."""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn as nn

from reproduce.baselines.classification_accuracy.shared import get_device, l2_normalize, load_labels_dict
from contrasted.data import EmbeddingStore, load_domain_ids_from_fasta
from contrasted.projection import project
from contrasted.search import VectorIndex


class ProtTuckerModel(nn.Module):
    """ProtTucker projection head."""

    def __init__(self):
        super().__init__()
        self.tucker = nn.Sequential(
            nn.Linear(1024, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.tucker(x)
        return torch.nn.functional.normalize(x, p=2, dim=1)

    @classmethod
    def from_checkpoint(cls, checkpoint_path: Path, device: torch.device):
        model = cls()
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        model.to(device)
        return model


def strip_position_from_id(domain_id: str) -> str:
    if "_" in domain_id:
        parts = domain_id.split("_")
        if len(parts) >= 2 and "-" in parts[-1] and parts[-1].replace("-", "").isdigit():
            return parts[0]
    return domain_id


def count_fasta_ids(fasta_path: Path) -> int:
    count = 0
    with open(fasta_path) as f:
        for line in f:
            if line.startswith(">"):
                count += 1
    return count


@dataclass
class EmbeddingBenchmarkConfig:
    """Configuration for embedding-based k-NN benchmark."""

    name: str
    embedding_dir: Path
    labels_file: Path
    query_fasta: Path
    lookup_fasta: Path
    k: int = 1
    distance_cutoff: float = 2.0
    batch_size: int = 2048
    model: nn.Module | None = None
    device: torch.device | None = None
    use_position_mapping: bool = False


def run_embedding_knn_benchmark(
    config: EmbeddingBenchmarkConfig,
) -> tuple[pl.DataFrame | None, float, int]:
    start_time = time.time()
    device = config.device or get_device()

    id_to_sf = load_labels_dict(config.labels_file)

    store = EmbeddingStore.from_dir(config.embedding_dir)

    def normalized_vectors(rows: list[int], desc: str) -> np.ndarray:
        if config.model is None:
            return l2_normalize(store.embeddings[rows])
        projected = project(
            config.model, store.embeddings, rows, device=device,
            batch_size=config.batch_size, desc=desc,
        )
        return l2_normalize(projected.float().numpy())

    lookup_rows, lookup_ids, _ = store.resolve(load_domain_ids_from_fasta(config.lookup_fasta))
    if not lookup_rows:
        return None, 0.0, 0
    lookup_embs = normalized_vectors(lookup_rows, "Projecting lookup")

    n_total_queries = count_fasta_ids(config.query_fasta)
    query_rows, query_ids, _ = store.resolve(load_domain_ids_from_fasta(config.query_fasta))
    if not query_rows:
        return None, 0.0, n_total_queries
    query_embs = normalized_vectors(query_rows, "Projecting query")

    index = VectorIndex(
        torch.from_numpy(lookup_embs).float(),
        ids=lookup_ids,
        normalized=True,
    ).to(device)
    similarities, indices = index.search(
        torch.from_numpy(query_embs).float(),
        config.k,
    )
    distances = (1.0 - similarities).cpu().numpy()
    indices = indices.cpu().numpy()

    results = []
    for query_id, dist_row, idx_row in zip(query_ids, distances, indices):
        top_dist = float(dist_row[0])
        if top_dist > config.distance_cutoff:
            continue
        top_id = lookup_ids[int(idx_row[0])]

        query_id_for_label = strip_position_from_id(query_id) if config.use_position_mapping else query_id
        top_id_for_label = strip_position_from_id(top_id) if config.use_position_mapping else top_id

        query_sf = id_to_sf.get(query_id_for_label, "")
        pred_sf = id_to_sf.get(top_id_for_label, "")
        if query_sf:
            results.append(
                {
                    "query_id": query_id,
                    "target_id": top_id_for_label,
                    "true_sf": query_sf,
                    "predicted_sf": pred_sf if pred_sf else "unknown",
                    "distance": float(top_dist),
                }
            )

    runtime = time.time() - start_time
    if not results:
        return None, runtime, n_total_queries

    return pl.DataFrame(results), runtime, n_total_queries
