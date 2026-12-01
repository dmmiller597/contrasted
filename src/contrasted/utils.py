"""Utility helpers for contrasted."""

import os
import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = True) -> int:
    """Seed Python, NumPy, and PyTorch and configure deterministic kernels."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(deterministic)
    return seed


def load_labels(
    label_path: str | Path,
) -> tuple[dict[str, int], dict[int, str]]:
    """Load domain labels from a two-column whitespace-delimited text file.

    Lines starting with ``#`` are ignored. Columns: ``domain_id`` then
    ``superfamily``. Returns ``(id_to_sf_idx, idx_to_sf)``.
    """
    id_to_sf_idx: dict[str, int] = {}
    sf_to_idx: dict[str, int] = {}
    with open(label_path) as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            domain_id, superfamily = parts[0], parts[1]
            if superfamily not in sf_to_idx:
                sf_to_idx[superfamily] = len(sf_to_idx)
            id_to_sf_idx[domain_id] = sf_to_idx[superfamily]
    return id_to_sf_idx, {v: k for k, v in sf_to_idx.items()}


def require_exists(path: Path, description: str) -> Path:
    """Return ``path`` if it exists, else raise ``FileNotFoundError``."""
    if not path.exists():
        raise FileNotFoundError(f"{description} not found: {path}")
    return path


def get_device() -> torch.device:
    """Return the best available device (CUDA > MPS > CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
