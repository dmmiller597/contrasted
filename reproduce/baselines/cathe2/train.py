#!/usr/bin/env python3
"""Train a CATHe2-style ANN on a ContrasTED S20/S40 split."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# Allow `python reproduce/baselines/cathe2/train.py` without installing as a package.
_ROOT = Path(__file__).resolve().parents[3]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_io import load_split_bundle  # noqa: E402
from model import Cathe2ANN  # noqa: E402

logger = logging.getLogger(__name__)


def _loader(
    embeddings: np.ndarray,
    y: np.ndarray,
    *,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    x = torch.from_numpy(np.ascontiguousarray(embeddings))
    labels = torch.from_numpy(np.ascontiguousarray(y))
    return DataLoader(
        TensorDataset(x, labels),
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


@torch.no_grad()
def _accuracy(model: Cathe2ANN, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        pred = model(xb).argmax(dim=1)
        correct += int((pred == yb).sum().item())
        total += int(yb.numel())
    return correct / total if total else 0.0


def train_one(
    *,
    store_dir: Path,
    split_dir: Path,
    out_dir: Path,
    modality: str,
    batch_size: int,
    max_epochs: int,
    lr: float,
    dropout: float,
    weight_decay: float,
    patience: int,
    lr_patience: int,
    seed: int,
    device: torch.device,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)

    train, val, test, labels = load_split_bundle(
        store_dir, split_dir, modality=modality
    )
    y_train = labels.encode(train.sf_codes)
    y_val = labels.encode(val.sf_codes)
    y_test = labels.encode(test.sf_codes)

    train_loader = _loader(
        train.embeddings, y_train, batch_size=batch_size, shuffle=True
    )
    val_loader = _loader(val.embeddings, y_val, batch_size=batch_size, shuffle=False)
    test_loader = _loader(test.embeddings, y_test, batch_size=batch_size, shuffle=False)

    model = Cathe2ANN(
        input_dim=train.embeddings.shape[1],
        n_classes=labels.n_classes,
        dropout=dropout,
    ).to(device)
    # AdamW when weight_decay > 0 so decay is decoupled (Keras Adam had none).
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt,
        mode="max",
        factor=0.1,
        patience=lr_patience,
        threshold=1e-4,
        min_lr=0.0,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "label_map.json").write_text(
        json.dumps(labels.to_json(), indent=2) + "\n"
    )

    history: list[dict] = []
    best_val = -1.0
    best_epoch = -1
    stall = 0
    t0 = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            opt.step()
            running_loss += float(loss.item()) * int(yb.numel())
            n_seen += int(yb.numel())

        train_acc = _accuracy(model, train_loader, device)
        val_acc = _accuracy(model, val_loader, device)
        train_loss = running_loss / n_seen if n_seen else 0.0
        scheduler.step(val_acc)
        lr_now = float(opt.param_groups[0]["lr"])
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_acc": val_acc,
            "lr": lr_now,
        }
        history.append(row)
        logger.info(
            "epoch %d/%d  loss=%.4f  train_acc=%.4f  val_acc=%.4f  lr=%.2e",
            epoch,
            max_epochs,
            train_loss,
            train_acc,
            val_acc,
            lr_now,
        )

        if val_acc > best_val + 1e-4:
            best_val = val_acc
            best_epoch = epoch
            stall = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "input_dim": train.embeddings.shape[1],
                    "n_classes": labels.n_classes,
                    "modality": modality,
                    "dropout": dropout,
                    "weight_decay": weight_decay,
                    "lr": lr,
                    "best_val_acc": best_val,
                    "best_epoch": best_epoch,
                    "seed": seed,
                },
                out_dir / "best.pt",
            )
        else:
            stall += 1
            if stall >= patience:
                logger.info("early stop at epoch %d (best=%d)", epoch, best_epoch)
                break

    ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    test_acc = _accuracy(model, test_loader, device)
    elapsed = time.perf_counter() - t0

    summary = {
        "split_dir": str(split_dir),
        "store_dir": str(store_dir),
        "modality": modality,
        "n_train": len(train.ids),
        "n_val": len(val.ids),
        "n_test": len(test.ids),
        "n_classes": labels.n_classes,
        "input_dim": int(train.embeddings.shape[1]),
        "best_epoch": best_epoch,
        "best_val_acc": best_val,
        "test_acc_closed_set": test_acc,
        "epochs_ran": len(history),
        "elapsed_sec": elapsed,
        "batch_size": batch_size,
        "max_epochs": max_epochs,
        "lr": lr,
        "dropout": dropout,
        "weight_decay": weight_decay,
        "patience": patience,
        "lr_patience": lr_patience,
        "seed": seed,
        "device": str(device),
    }
    (out_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    logger.info(
        "done modality=%s best_val=%.4f test_acc=%.4f epochs=%d (%.1f min)",
        modality,
        best_val,
        test_acc,
        len(history),
        elapsed / 60.0,
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--split-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--modality", choices=("aa", "concat"), required=True)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--max-epochs", type=int, default=200)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--lr-patience", type=int, default=10)
    p.add_argument("--seed", type=int, default=40)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    device = torch.device(args.device)
    train_one(
        store_dir=args.store,
        split_dir=args.split_dir,
        out_dir=args.out,
        modality=args.modality,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        lr=args.lr,
        dropout=args.dropout,
        weight_decay=args.weight_decay,
        patience=args.patience,
        lr_patience=args.lr_patience,
        seed=args.seed,
        device=device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
