#!/usr/bin/env python3
"""Write Table-1-compatible prediction TSV from a trained CATHe2 checkpoint."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[3]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_io import LabelSpace, load_partition, read_ids  # noqa: E402
from model import Cathe2ANN  # noqa: E402

from contrasted.data import EmbeddingStore  # noqa: E402

logger = logging.getLogger(__name__)


@torch.no_grad()
def predict_split(
    *,
    store_dir: Path,
    split_dir: Path,
    run_dir: Path,
    pred_dir: Path,
    partition: str,
    batch_size: int,
    device: torch.device,
) -> Path:
    ckpt_path = run_dir / "best.pt"
    label_path = run_dir / "label_map.json"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    labels = LabelSpace.from_json(json.loads(label_path.read_text()))
    modality = ckpt["modality"]

    store = EmbeddingStore.from_dir(store_dir, require_labels=True)
    aa_dim = int(store.metadata.get("aa_dim", 1024))
    query = load_partition(
        store,
        read_ids(split_dir / f"{partition}_ids.txt"),
        modality=modality,
        aa_dim=aa_dim,
    )

    model = Cathe2ANN(
        input_dim=int(ckpt["input_dim"]),
        n_classes=int(ckpt["n_classes"]),
        dropout=float(ckpt.get("dropout", 0.3)),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    x = torch.from_numpy(np.ascontiguousarray(query.embeddings))
    preds: list[str] = []
    scores: list[float] = []
    for start in range(0, len(x), batch_size):
        logits = model(x[start : start + batch_size].to(device))
        probabilities = torch.softmax(logits, dim=1)
        confidence, predicted_idx = probabilities.max(dim=1)
        idx = predicted_idx.cpu().tolist()
        preds.extend(labels.idx_to_sf[i] for i in idx)
        scores.extend(confidence.cpu().tolist())

    pred_dir.mkdir(parents=True, exist_ok=True)
    filename = (
        "contrasted_results.tsv"
        if partition == "test"
        else f"contrasted_results_{partition}.tsv"
    )
    out = pred_dir / filename
    lines = ["query_id\ttarget_id\ttrue_sf\tpredicted_sf\tscore"]
    for qid, true_sf, pred_sf, score in zip(
        query.ids, query.sf_codes, preds, scores, strict=True
    ):
        lines.append(f"{qid}\tann:{pred_sf}\t{true_sf}\t{pred_sf}\t{score:.9g}")
    out.write_text("\n".join(lines) + "\n")
    logger.info("wrote %s (%d rows)", out, len(query.ids))
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--split-dir", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--pred-dir", type=Path, required=True)
    p.add_argument("--partition", choices=("val", "test"), default="test")
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    predict_split(
        store_dir=args.store,
        split_dir=args.split_dir,
        run_dir=args.run_dir,
        pred_dir=args.pred_dir,
        partition=args.partition,
        batch_size=args.batch_size,
        device=torch.device(args.device),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
