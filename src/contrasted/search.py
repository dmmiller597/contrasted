"""Exact flat inner-product search for cosine-normalized vectors."""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from threading import RLock

import numpy as np
import torch

logger = logging.getLogger(__name__)

_EPS = 1e-12
_THREAD_LOCK = RLock()


def _normalize(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=1, keepdim=True).clamp_min(_EPS)


def normalize_numpy(x: np.ndarray) -> np.ndarray:
    """L2-normalize a NumPy matrix row-wise in float32."""
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), _EPS)


def search_numpy(
    queries: np.ndarray, db: np.ndarray, k: int = 1, *, device: str = "cpu"
) -> tuple[np.ndarray, np.ndarray]:
    """Return cosine similarities and database rows for NumPy callers."""
    index = VectorIndex(torch.as_tensor(db, dtype=torch.float32, device=device))
    scores, rows = index.search(torch.as_tensor(queries, dtype=torch.float32), k)
    return scores.cpu().numpy(), rows.cpu().numpy()


@contextmanager
def _search_threads(count: int | None) -> Iterator[None]:
    # PyTorch's thread count is process-wide. Serialize changes and restore on exit.
    with _THREAD_LOCK:
        old = torch.get_num_threads()
        change = count is not None and old != count
        if change:
            assert count is not None
            torch.set_num_threads(count)
        try:
            yield
        finally:
            if change:
                torch.set_num_threads(old)


def _topk(
    scores: torch.Tensor, k: int, rows: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Order by descending score, breaking exact ties by lowest row."""
    width = min(k + 1, scores.shape[1])
    ranked, columns = scores.topk(width, dim=1)
    values, local_rows = ranked[:, :k], columns[:, :k]
    # Resolve boundary ties one row at a time to avoid copying a score block.
    if width > k:
        tied_queries = (ranked[:, k - 1] == ranked[:, k]).nonzero().flatten()
        for query in tied_queries.tolist():
            limit = values[query, -1]
            tied = (scores[query] == limit).nonzero().flatten()
            if rows is not None:
                tied = tied[rows[query, tied].argsort()]
            needed = int((values[query] == limit).sum())
            local_rows[query, -needed:] = tied[:needed]
    chosen = local_rows if rows is None else rows.gather(1, local_rows)
    row_order = chosen.argsort(dim=1)
    order = values.gather(1, row_order).argsort(dim=1, descending=True, stable=True)
    order = row_order.gather(1, order)
    return values.gather(1, order), chosen.gather(1, order)


class VectorIndex:
    """Flat cosine index with float32 search and lowest-row exact ties.

    Already-normalized embeddings may be stored as float16. Search promotes one
    database block at a time to float32 without renormalizing stored vectors
    and limits the temporary score matrix to 64 MiB by default.
    """

    def __init__(
        self,
        embeddings: torch.Tensor,
        ids: list[str] | None = None,
        labels: Sequence[str | None] | None = None,
        lengths: Sequence[int] | None = None,
        *,
        normalized: bool = False,
        num_threads: int | None = None,
    ):
        if embeddings.ndim != 2:
            raise ValueError("Index embeddings must be a 2-D tensor.")
        self.embeddings = (
            embeddings
            if normalized
            else _normalize(embeddings.float()).to(embeddings.dtype)
        )
        self.ids = ids
        self.labels = labels
        self.lengths = [int(x) for x in lengths] if lengths is not None else None
        self.num_threads = num_threads

    def __len__(self) -> int:
        return self.embeddings.shape[0]

    @property
    def dim(self) -> int:
        return self.embeddings.shape[1]

    def to(self, device: torch.device | str) -> VectorIndex:
        self.embeddings = self.embeddings.to(device)
        return self

    def _torch_search(
        self, queries: torch.Tensor, k: int, db_chunk_size: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        best_scores = queries.new_empty((len(queries), 0))
        best_rows = torch.empty_like(best_scores, dtype=torch.long)
        for start in range(0, len(self), db_chunk_size):
            db = self.embeddings[start : start + db_chunk_size].float()
            scores = queries @ db.T
            if k == 1:
                values, rows = scores.max(dim=1, keepdim=True)
                rows += start
                if best_scores.shape[1]:
                    # Blocks are scanned in ascending row order.
                    replace = values > best_scores
                    best_scores = torch.where(replace, values, best_scores)
                    best_rows = torch.where(replace, rows, best_rows)
                else:
                    best_scores, best_rows = values, rows
            else:
                values, rows = _topk(scores, min(k, db.shape[0]))
                values = torch.cat((best_scores, values), dim=1)
                candidates = torch.cat((best_rows, rows + start), dim=1)
                best_scores, best_rows = _topk(
                    values, min(k, values.shape[1]), candidates
                )
            del scores
        return best_scores, best_rows

    @torch.inference_mode()
    def search(
        self,
        queries: torch.Tensor,
        k: int,
        *,
        query_chunk_size: int = 1024,
        db_chunk_size: int = 16384,
        chunk_size: int | None = None,
        num_threads: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return float32 similarities and int64 indices, padded with (0, -1).

        ``chunk_size`` is the legacy spelling of ``query_chunk_size``.
        """
        if chunk_size is not None:
            query_chunk_size = chunk_size
        threads = self.num_threads if num_threads is None else num_threads
        if k <= 0:
            raise ValueError("k must be positive.")
        if min(query_chunk_size, db_chunk_size) <= 0:
            raise ValueError("Each search chunk_size must be positive.")
        if threads is not None and threads <= 0:
            raise ValueError("num_threads must be positive.")
        if queries.ndim != 2 or queries.shape[1] != self.dim:
            raise ValueError(f"Queries must have shape (N, {self.dim}).")
        device = self.embeddings.device
        scores = torch.zeros((len(queries), k), device=device, dtype=torch.float32)
        rows = torch.full((len(queries), k), -1, dtype=torch.long, device=device)
        if not len(queries):
            return scores, rows
        if not len(self):
            raise ValueError("Cannot search an empty index (0 vectors).")

        k_eff = min(k, len(self))
        with _search_threads(threads if device.type == "cpu" else None):
            for start in range(0, len(queries), query_chunk_size):
                batch = slice(start, start + query_chunk_size)
                q = _normalize(queries[batch].to(device=device, dtype=torch.float32))
                s, i = self._torch_search(q, k_eff, db_chunk_size)
                scores[batch, :k_eff] = s
                rows[batch, :k_eff] = i
        return scores, rows

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, object] = {
            "embeddings": self.embeddings.cpu(),
            "ids": self.ids,
            "labels": self.labels,
        }
        if self.lengths is not None:
            payload["lengths"] = self.lengths
        torch.save(payload, path)
        logger.info(f"Saved index ({len(self)} vectors) to {path}")

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cpu") -> VectorIndex:
        # Index files hold only a tensor + lists of str/int/None, which load under
        # the safe weights_only=True path (no arbitrary-pickle execution).
        data = torch.load(path, map_location="cpu", weights_only=True)
        index = cls(
            data["embeddings"],
            ids=data.get("ids"),
            labels=data.get("labels"),
            lengths=data.get("lengths"),
            normalized=True,
        )
        return index.to(device)


def as_centroid_index(index: VectorIndex) -> VectorIndex:
    """Collapse labeled rows to empirical H-centroids (L2-normalized means)."""
    if index.labels is None:
        raise ValueError("Centroid index requires labels.")
    if len(index.labels) != len(index):
        raise ValueError(
            "Centroid index requires one label per embedding row, "
            f"got {len(index.labels)} labels for {len(index)} rows."
        )

    labeled_rows = [
        row_index for row_index, label in enumerate(index.labels) if label is not None
    ]
    row_labels = [label for label in index.labels if label is not None]
    if not row_labels:
        raise ValueError("Centroid index requires at least one labeled row.")

    ordered_labels = sorted(set(row_labels))
    label_to_row = {label: row_index for row_index, label in enumerate(ordered_labels)}
    device = index.embeddings.device
    embedding_rows = torch.tensor(labeled_rows, dtype=torch.long, device=device)
    # MPS has no float64 kernels, so compute there on CPU and return to MPS.
    compute_device = torch.device("cpu") if device.type == "mps" else device
    centroid_rows = torch.tensor(
        [label_to_row[label] for label in row_labels],
        dtype=torch.long,
        device=compute_device,
    )

    values = index.embeddings.index_select(0, embedding_rows).to(compute_device)
    values = values.to(dtype=torch.float64)
    centroids = values.new_zeros((len(ordered_labels), index.dim))
    centroids.index_add_(0, centroid_rows, values)
    counts = torch.bincount(centroid_rows, minlength=len(ordered_labels)).to(centroids)
    centroids /= counts.unsqueeze(1)

    if torch.any(centroids.norm(dim=1) <= _EPS):
        raise ValueError("Cannot normalize a zero centroid.")
    centroids = _normalize(centroids)
    if device.type == "mps":
        centroids = centroids.to(device=device, dtype=index.embeddings.dtype)

    return VectorIndex(
        centroids,
        ids=ordered_labels,
        labels=ordered_labels,
        normalized=True,
    )
