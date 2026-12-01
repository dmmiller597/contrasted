"""End-to-end smoke tests for build_index and annotate on synthetic fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from contrasted.annotate import AnnotateConfig, annotate, compute_metrics
from contrasted.concat import ConcatStoreRequest, build_aa_3di_concat_store
from contrasted.embed import EncodeConfig, encode_fasta_to_dir
from contrasted.make_db import MakeDbConfig, build_index
from contrasted.projection import ProjectionHead


def _write_embedding_dir(
    path: Path,
    *,
    ids: list[str],
    labels: list[int],
    dim: int = 8,
) -> None:
    path.mkdir()
    rng = np.random.default_rng(0)
    embeddings = rng.normal(size=(len(ids), dim)).astype(np.float32)
    np.save(path / "embeddings.npy", embeddings)
    np.save(path / "labels.npy", np.asarray(labels, dtype=np.int64))
    (path / "ids.txt").write_text("\n".join(ids) + "\n")
    (path / "metadata.json").write_text(
        json.dumps(
            {
                "dims": dim,
                "count": len(ids),
                "dtype": "float32",
                "idx_to_label": {i: f"SF_{i}" for i in sorted(set(labels))},
            }
        )
    )


def _write_label_file(path: Path, id_to_sf: dict[str, str]) -> None:
    lines = [f"{domain_id}\t{sf}" for domain_id, sf in id_to_sf.items()]
    path.write_text("\n".join(lines) + "\n")


def test_make_db_and_annotate_smoke(tmp_path):
    ids = ["ref_a", "ref_b", "query_a"]
    emb_dir = tmp_path / "embeddings"
    _write_embedding_dir(emb_dir, ids=ids, labels=[0, 1, 0])

    fasta = tmp_path / "domains.fasta"
    fasta.write_text(
        "".join(f">cath|1|{domain_id}/1-10\nACDEFGHIK\n" for domain_id in ids)
    )

    label_file = tmp_path / "labels.txt"
    _write_label_file(
        label_file,
        {"ref_a": "SF_0", "ref_b": "SF_1", "query_a": "SF_0"},
    )

    head = ProjectionHead(input_dim=8, hidden_dim=8, output_dim=4, dropout=0.0)
    head_path = tmp_path / "projection_head.pt"
    head.save(head_path)

    index_path = tmp_path / "index.pt"
    index = build_index(
        MakeDbConfig(
            fasta, emb_dir, index_path, head=head_path, labels=label_file, device="cpu"
        )
    )
    assert index_path.is_file()
    assert index.lengths == [9] * len(ids)

    tsv = tmp_path / "annotations.tsv"
    predictions = annotate(
        AnnotateConfig(
            input=fasta,
            head=head_path,
            index=index_path,
            embedding_dir=emb_dir,
            labels=label_file,
            output=tsv,
            device="cpu",
        )
    )
    assert tsv.is_file()
    assert "query_id" in tsv.read_text()
    assert compute_metrics(predictions)["accuracy"] == 1.0

    header_only = tmp_path / "ids.fa"
    header_only.write_text(">ref_a\n")
    with pytest.raises(ValueError, match="--min-length-ratio 0"):
        annotate(
            AnnotateConfig(
                input=header_only,
                embedding_dir=emb_dir,
                head=head_path,
                index=index_path,
                device="cpu",
            )
        )


def test_cached_and_direct_aa3di_match(tmp_path, monkeypatch):
    class FakeEncoder:
        def __init__(self, config):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

        def close(self):
            pass

        def encode(self, sequences, *, modality="aa"):
            assert set(sequences) == {"a", "b", "c"}
            return {
                did: np.random.default_rng(ord(did) + (modality == "3di") * 10)
                .normal(size=1024)
                .astype(np.float16)
                for did in reversed(sequences)
            }

    for module in ("embed", "concat", "annotate"):
        monkeypatch.setattr(f"contrasted.{module}.ProstT5Encoder", FakeEncoder)
    query = tmp_path / "queries.fa"
    query.write_text(">a\nAAAAAAAAAA\n>b\nCCCCCCCCCC\n>c\nDD\n")
    di = tmp_path / "di.fa"
    di.write_text(">b\ncccccccccc\n>c\ndd\n>a\naaaaaaaaaa\n")
    aa = tmp_path / "aa"
    cached = tmp_path / "cached"
    cfg = EncodeConfig(device=torch.device("cpu"))
    encode_fasta_to_dir(query, aa, config=cfg)
    from contrasted.data import read_fasta_sequences

    build_aa_3di_concat_store(
        ConcatStoreRequest(
            aa,
            cached,
            ["a", "b", "c"],
            di_sequences=read_fasta_sequences(di),
            encode_config=cfg,
        )
    )
    head = tmp_path / "head.pt"
    ProjectionHead(hidden_dim=4, output_dim=4).save(head)
    index = tmp_path / "index.pt"
    labels = tmp_path / "labels.tsv"
    labels.write_text("a\t1.1.1.1\nb\t2.2.2.2\nc\t3.3.3.3\n")
    built = build_index(
        MakeDbConfig(query, cached, index, head=head, labels=labels, device="cpu")
    )
    assert built.lengths == [10, 10, 2]
    common = dict(head=head, index=index, device="cpu", batch_size=2)
    cached_hits = annotate(AnnotateConfig(input=query, embedding_dir=cached, **common))
    assert annotate(AnnotateConfig(embedding_dir=cached, **common)) == cached_hits
    assert (
        annotate(AnnotateConfig(input=query, di_fasta=di, encode=cfg, **common))
        == cached_hits
    )
    assert all(hit.predicted_annotation != "unknown" for hit in cached_hits)
