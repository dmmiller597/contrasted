"""Contrasted: supervised contrastive learning for protein domain classification."""

from __future__ import annotations

from typing import Any

__version__ = "1.0.0"

_EXPORT_MODULES = {
    "AnnotateConfig": "annotate",
    "ConcatStoreRequest": "concat",
    "EmbeddingStore": "data",
    "EncodeConfig": "embed",
    "MakeDbConfig": "make_db",
    "ProjectionHead": "projection",
    "ProstT5Encoder": "embed",
    "TrainConfig": "train",
    "VectorIndex": "search",
    "annotate": "annotate",
    "as_centroid_index": "search",
    "build_aa_3di_concat_store": "concat",
    "build_index": "make_db",
    "download_assets": "data_home",
    "encode_fasta": "embed",
    "get_device": "utils",
    "load_domain_ids_from_fasta": "data",
    "load_labels": "utils",
    "parse_fasta_header": "data",
    "project": "projection",
    "read_fasta_sequences": "data",
    "train": "train",
}
__all__ = list(_EXPORT_MODULES)


def __getattr__(name: str) -> Any:
    # Lazy exports keep ``import contrasted`` light until a symbol is used.
    module = _EXPORT_MODULES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value
