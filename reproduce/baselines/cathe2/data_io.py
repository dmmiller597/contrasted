"""Slice an EmbeddingStore by S20/S40 split ids and modality (AA vs concat)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from contrasted.data import EmbeddingStore

MODALITIES = ("aa", "concat")


@dataclass(frozen=True)
class SplitArrays:
    """Embeddings and SF labels for one split partition."""

    ids: list[str]
    embeddings: np.ndarray  # float32 (N, D)
    sf_codes: list[str]


@dataclass(frozen=True)
class LabelSpace:
    """Contiguous class indices over train superfamilies."""

    sf_to_idx: dict[str, int]
    idx_to_sf: dict[int, str]

    @property
    def n_classes(self) -> int:
        return len(self.idx_to_sf)

    def encode(self, sf_codes: list[str]) -> np.ndarray:
        missing = sorted({sf for sf in sf_codes if sf not in self.sf_to_idx})
        if missing:
            preview = ", ".join(missing[:5])
            raise ValueError(
                f"{len(missing)} superfamilies absent from train label space "
                f"(e.g. {preview})"
            )
        return np.asarray([self.sf_to_idx[sf] for sf in sf_codes], dtype=np.int64)

    def to_json(self) -> dict:
        return {"idx_to_sf": {str(k): v for k, v in sorted(self.idx_to_sf.items())}}

    @classmethod
    def from_json(cls, payload: dict) -> LabelSpace:
        idx_to_sf = {int(k): v for k, v in payload["idx_to_sf"].items()}
        sf_to_idx = {v: k for k, v in idx_to_sf.items()}
        return cls(sf_to_idx=sf_to_idx, idx_to_sf=idx_to_sf)


def read_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def apply_modality(
    embeddings: np.ndarray, modality: str, aa_dim: int = 1024
) -> np.ndarray:
    """Select AA (first aa_dim) or full concat columns."""
    if modality not in MODALITIES:
        raise ValueError(f"modality must be one of {MODALITIES}, got {modality!r}")
    if embeddings.ndim != 2:
        raise ValueError(f"expected 2-d embeddings, got shape {embeddings.shape}")
    if modality == "concat":
        return np.asarray(embeddings, dtype=np.float32)
    if embeddings.shape[1] < aa_dim:
        raise ValueError(
            f"AA modality needs >= {aa_dim} dims, got {embeddings.shape[1]}"
        )
    return np.asarray(embeddings[:, :aa_dim], dtype=np.float32)


def _sf_for_rows(store: EmbeddingStore, rows: list[int]) -> list[str]:
    if store.labels is None or store.idx_to_label is None:
        raise ValueError(f"store {store.embedding_dir} lacks labels / idx_to_label")
    out: list[str] = []
    for row in rows:
        lab = int(store.labels[row])
        sf = store.idx_to_label.get(lab)
        if sf is None:
            raise KeyError(f"label index {lab} missing from idx_to_label")
        out.append(sf)
    return out


def load_partition(
    store: EmbeddingStore,
    ids: list[str],
    *,
    modality: str,
    aa_dim: int = 1024,
) -> SplitArrays:
    rows, found, missing = store.resolve(ids)
    if missing:
        raise FileNotFoundError(
            f"{len(missing)}/{len(ids)} ids missing from store (e.g. {missing[:3]})"
        )
    emb = apply_modality(np.asarray(store.embeddings[rows]), modality, aa_dim=aa_dim)
    return SplitArrays(ids=found, embeddings=emb, sf_codes=_sf_for_rows(store, rows))


def build_label_space(train_sfs: list[str]) -> LabelSpace:
    unique = sorted(set(train_sfs))
    idx_to_sf = {i: sf for i, sf in enumerate(unique)}
    sf_to_idx = {sf: i for i, sf in idx_to_sf.items()}
    return LabelSpace(sf_to_idx=sf_to_idx, idx_to_sf=idx_to_sf)


def load_split_bundle(
    store_dir: Path,
    split_dir: Path,
    *,
    modality: str,
    aa_dim: int = 1024,
) -> tuple[SplitArrays, SplitArrays, SplitArrays, LabelSpace]:
    """Load train/val/test arrays and the train-defined label space."""
    store = EmbeddingStore.from_dir(store_dir, require_labels=True)
    meta_aa = int(store.metadata.get("aa_dim", aa_dim))
    train = load_partition(
        store, read_ids(split_dir / "train_ids.txt"), modality=modality, aa_dim=meta_aa
    )
    val = load_partition(
        store, read_ids(split_dir / "val_ids.txt"), modality=modality, aa_dim=meta_aa
    )
    test = load_partition(
        store, read_ids(split_dir / "test_ids.txt"), modality=modality, aa_dim=meta_aa
    )
    labels = build_label_space(train.sf_codes)
    # Val/test SFs must be in train (Table 1 construction guarantees this).
    labels.encode(val.sf_codes)
    labels.encode(test.sf_codes)
    return train, val, test, labels
