"""Build a labeled vector index from a projected embedding store."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch

from contrasted.data import (
    load_domain_ids_from_fasta,
    load_domain_lengths_from_fasta,
    resolve_store,
    validate_store_for_projection_head,
)
from contrasted.data_home import locate, registry
from contrasted.projection import ProjectionHead, project
from contrasted.search import VectorIndex
from contrasted.utils import get_device, load_labels


def resolve_labels(
    domain_ids: list[str],
    id_to_label: dict[str, int],
    idx_to_label: dict[int, str],
) -> list[str | None]:
    """Map each domain to its annotation, with None for unlabeled domains."""
    return [
        idx_to_label[id_to_label[domain_id]] if domain_id in id_to_label else None
        for domain_id in domain_ids
    ]


@dataclass(frozen=True, slots=True)
class MakeDbConfig:
    input: str | Path
    embedding_dir: str | Path
    output: str | Path
    head: str | Path | None = None
    labels: str | Path | None = None
    dtype: Literal["float16", "float32"] = "float32"
    batch_size: int = 4096
    device: str | torch.device | None = None
    ids: list[str] | None = None


def build_index(cfg: MakeDbConfig) -> VectorIndex:
    """Project the requested rows and save the resulting index."""
    device = cfg.device or get_device()
    store = resolve_store(embedding_dir=cfg.embedding_dir)
    head = ProjectionHead.load(
        locate(cfg.head or registry()["default_head"], kind="Projection head")
    ).to(device)
    validate_store_for_projection_head(store, input_dim=head.input_dim)
    domain_ids = load_domain_ids_from_fasta(cfg.input)
    if cfg.ids is not None:
        keep = set(cfg.ids)
        domain_ids = [did for did in domain_ids if did in keep]
    rows, ids, missing = store.resolve(domain_ids)
    if missing:
        raise ValueError(
            f"{len(missing)} IDs are missing from {cfg.embedding_dir}: {missing[:5]}"
        )
    if not rows:
        raise ValueError("No embeddings found for the requested IDs.")

    vectors = project(
        head, store.embeddings, rows, device=device, batch_size=cfg.batch_size
    )
    if cfg.dtype == "float16":
        vectors = vectors.half()
    elif cfg.dtype != "float32":
        raise ValueError(f"Unknown index dtype: {cfg.dtype}")
    if cfg.labels is not None:
        labels = resolve_labels(ids, *load_labels(cfg.labels))
    elif store.labels is not None and store.idx_to_label is not None:
        labels = [store.idx_to_label.get(int(store.labels[row])) for row in rows]
    else:
        labels = None

    fasta_lengths = load_domain_lengths_from_fasta(cfg.input)
    lengths = store.residue_lengths(ids, rows, fasta_lengths)
    index = VectorIndex(
        vectors,
        ids=ids,
        labels=labels,
        lengths=lengths if any(lengths) else None,
        normalized=True,
    )
    index.save(cfg.output)
    return index
