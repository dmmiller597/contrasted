"""Compatibility adapters for the manuscript's baseline classification drivers."""

from pathlib import Path

import numpy as np
import polars as pl
import torch

from contrasted.data import (
    load_domain_ids_from_fasta,
    parse_fasta_header,
)
from contrasted.datamodule import extract_cath_level
from contrasted.projection import ProjectionHead
from contrasted.search import normalize_numpy
from contrasted.utils import get_device, load_labels

__all__ = [
    "compute_classification_metrics",
    "extract_cath_levels",
    "extract_domain_id_from_header",
    "extract_domain_id_from_pdb_name",
    "get_device",
    "l2_normalize",
    "load_contrasted_model",
    "load_domain_ids_from_fasta",
    "load_labels",
    "load_labels_dict",
]

extract_cath_levels = extract_cath_level


def extract_domain_id_from_header(header):
    return parse_fasta_header(">" + str(header).lstrip(">"))


def extract_domain_id_from_pdb_name(name):
    name = Path(name).name.removesuffix(".gz").removesuffix(".pdb").removesuffix(".cif")
    return name.split("_", 1)[0] if not name.startswith("AF-") else name


def load_labels_dict(path):
    ids, codes = load_labels(path)
    return {did: codes[label] for did, label in ids.items()}


def load_contrasted_model(path, device):
    return ProjectionHead.load(path, map_location=device)


def l2_normalize(values):
    if isinstance(values, torch.Tensor):
        return torch.nn.functional.normalize(values, dim=1)
    return normalize_numpy(np.asarray(values))


def compute_classification_metrics(
    predictions, method, n_total_queries, runtime_seconds=None
):
    """Compute assigned-set accuracy and full-query coverage at each CATH level."""
    rows = []
    labeled = predictions.filter(pl.col("true_sf").is_not_null() & (pl.col("true_sf") != ""))
    if labeled.is_empty():
        return None
    assigned = labeled.filter(
        pl.col("predicted_sf").is_not_null()
        & ~pl.col("predicted_sf").is_in(["", "unknown"])
    )
    pairs = list(assigned.select("true_sf", "predicted_sf").iter_rows())
    for level in "CATH":
        hits = sum(extract_cath_level(true, level) == extract_cath_level(pred, level)
                   for true, pred in pairs)
        rows.append({
            "method": method, "level": level,
            "accuracy": hits / len(pairs) if pairs else 0.0,
            "coverage": len(pairs) / n_total_queries if n_total_queries else 0.0,
            "n_correct": hits, "n_queries": len(pairs),
            "n_total_queries": n_total_queries, "runtime_seconds": runtime_seconds,
        })
    return pl.DataFrame(rows, schema_overrides={"runtime_seconds": pl.Float64})
