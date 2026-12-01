"""Exercise the actual trainer on a small clustered embedding store."""

import csv
import json
from pathlib import Path

import numpy as np

from contrasted.train import (
    DataConfig,
    ModelConfig,
    OptimizerConfig,
    TrainConfig,
    train,
)


def _make_synthetic_embedding_dir(
    tmpdir: Path,
    *,
    n_per_class: int = 50,
    num_classes: int = 4,
    dim: int = 32,
) -> Path:
    """Build a synthetic embedding directory with clustered Gaussians."""
    rng = np.random.default_rng(seed=0)
    centers = rng.normal(size=(num_classes, dim)).astype(np.float32)
    centers = centers / np.linalg.norm(centers, axis=1, keepdims=True)

    embs: list[np.ndarray] = []
    labels: list[int] = []
    ids: list[str] = []
    for c in range(num_classes):
        for i in range(n_per_class):
            vec = centers[c] + 0.15 * rng.normal(size=dim).astype(np.float32)
            embs.append(vec)
            labels.append(c)
            ids.append(f"dom_c{c:02d}_{i:03d}")

    embeddings = np.stack(embs, axis=0).astype(np.float32)
    labels_arr = np.asarray(labels, dtype=np.int64)

    embedding_dir = tmpdir / "embeddings"
    embedding_dir.mkdir()
    np.save(embedding_dir / "embeddings.npy", embeddings)
    np.save(embedding_dir / "labels.npy", labels_arr)
    (embedding_dir / "ids.txt").write_text("\n".join(ids) + "\n")
    (embedding_dir / "metadata.json").write_text(
        json.dumps(
            {
                "dims": dim,
                "count": len(ids),
                "dtype": "float32",
                "idx_to_label": {i: f"sf_{i}" for i in range(num_classes)},
            }
        )
    )

    # Split: 70/15/15.
    rng.shuffle(ids)
    n_train = int(len(ids) * 0.7)
    n_val = int(len(ids) * 0.15)
    train_ids = ids[:n_train]
    val_ids = ids[n_train : n_train + n_val]
    test_ids = ids[n_train + n_val :]

    def _write_fasta(path: Path, items: list[str]) -> None:
        with open(path, "w") as f:
            for i, d in enumerate(items):
                f.write(f">cath|4_4_0|{d}/1-100\nSEQ{i}\n")

    _write_fasta(tmpdir / "train.fasta", train_ids)
    _write_fasta(tmpdir / "val.fasta", val_ids)
    _write_fasta(tmpdir / "test.fasta", test_ids)

    return embedding_dir


def small_config(tmp_path):
    embedding_dir = _make_synthetic_embedding_dir(tmp_path, dim=32)
    return TrainConfig(
        output_dir=str(tmp_path / "run"),
        device="cpu",
        max_epochs=2,
        data=DataConfig(
            train_fasta=str(tmp_path / "train.fasta"),
            val_fasta=str(tmp_path / "val.fasta"),
            test_fasta=str(tmp_path / "test.fasta"),
            embedding_dir=str(embedding_dir),
            batch_size=8,
            batches_per_epoch=4,
        ),
        model=ModelConfig(input_dim=32, hidden_dim=32, output_dim=16, dropout=0.0),
        optimizer=OptimizerConfig(warmup_epochs=0),
    )


def test_training_smoke(tmp_path):
    cfg = small_config(tmp_path)
    cfg.data.knn_index_fasta = cfg.data.val_fasta
    head = train(cfg)
    assert head.is_file()
    with (head.parent / "csv_logs/metrics.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3
    assert float(rows[0]["train/loss"]) > 0
    assert float(rows[0]["val/loss"]) > 0
    assert float(rows[0]["val/knn_accuracy"]) == 1.0
    assert float(rows[-1]["test/knn_accuracy"]) >= 0.8
