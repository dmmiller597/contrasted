"""Single-device training and evaluation on cached domain embeddings."""

from __future__ import annotations

import csv
import json
import logging
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import torch
import yaml
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from contrasted.datamodule import EmbeddingDataModule, EmbeddingDataset
from contrasted.init_control import apply_controlled_initialization, component_seeds
from contrasted.losses import (
    BatchHardTripletLoss,
    CenterContrastiveLoss,
    ProxyAnchorLoss,
    SupConLoss,
)
from contrasted.projection import ProjectionHead, project
from contrasted.search import VectorIndex
from contrasted.utils import get_device, set_seed

logger = logging.getLogger(__name__)
LossName = Literal["ccl", "proxy_anchor", "supcon", "triplet"]
Precision = Literal["fp32", "bf16", "fp16"]
_METRICS = (
    "epoch",
    "train/loss",
    "val/loss",
    "val/knn_accuracy",
    "test/knn_accuracy",
    "lr",
)


@dataclass
class DataConfig:
    train_fasta: str
    val_fasta: str
    test_fasta: str | list[str]
    embedding_dir: str
    knn_index_fasta: str | None = None
    batch_size: int = 1024
    num_workers: int = 0
    pin_memory: bool = True
    knn_eval_batch_size: int | None = None
    balanced_sampler: bool = True
    m_per_class: int = 2
    batches_per_epoch: int = 112
    sampler_seed: int | None = None
    strict_split_checks: bool = False
    split_expectations: str = "s20"


@dataclass
class ModelConfig:
    input_dim: int = 2048
    hidden_dim: int = 512
    output_dim: int = 128
    dropout: float = 0.1


@dataclass
class LossConfig:
    name: LossName = "ccl"
    scale: float = 32.0
    margin: float | None = None
    lambda_: float = 1.0
    label_smoothing: float = 0.1
    alpha: float = 32.0
    temperature: float = 0.1


@dataclass
class OptimizerConfig:
    lr: float = 0.012
    weight_decay: float = 1e-4
    warmup_epochs: int = 10
    min_lr: float = 1e-6


@dataclass
class TrainConfig:
    data: DataConfig
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    seed: int = 40
    output_dir: str = "outputs/train"
    max_epochs: int = 80
    device: str = "auto"
    precision: Precision = "fp32"
    gradient_clip: float = 1.0
    deterministic: bool = True
    controlled_init: bool = True
    patience: int = 15
    min_delta: float = 0.001
    test_after_fit: bool = True

    @classmethod
    def from_yaml(cls, path: str | Path) -> TrainConfig:
        """Load the recipe, rejecting unknown keys and malformed sections."""
        with Path(path).open() as stream:
            doc = yaml.safe_load(stream)
        if not isinstance(doc, dict) or not isinstance(doc.get("data"), dict):
            raise ValueError("A training recipe requires a data mapping.")
        return cls(
            data=DataConfig(**doc.pop("data")),
            model=ModelConfig(**doc.pop("model", {})),
            loss=LossConfig(**doc.pop("loss", {})),
            optimizer=OptimizerConfig(**doc.pop("optimizer", {})),
            **doc,
        )


def build_loss(cfg: LossConfig, num_classes: int, dim: int) -> nn.Module:
    """Construct one of the matched training objectives."""
    margin = cfg.margin
    match cfg.name:
        case "ccl":
            return CenterContrastiveLoss(
                num_classes,
                dim,
                scale=cfg.scale,
                margin=0.3 if margin is None else margin,
                lambda_=cfg.lambda_,
                label_smoothing=cfg.label_smoothing,
            )
        case "proxy_anchor":
            return ProxyAnchorLoss(
                num_classes, dim, 0.1 if margin is None else margin, cfg.alpha
            )
        case "supcon":
            return SupConLoss(cfg.temperature)
        case "triplet":
            return BatchHardTripletLoss(0.3 if margin is None else margin)
    raise ValueError(f"Unknown loss: {cfg.name}")


def _scheduler(optimizer: AdamW, cfg: OptimizerConfig, max_epochs: int) -> LambdaLR:
    warmup_epochs = cfg.warmup_epochs
    if not 0 <= warmup_epochs < max_epochs:
        raise ValueError("warmup_epochs must be nonnegative and less than max_epochs.")
    cosine_epochs = max_epochs - warmup_epochs
    min_ratio = cfg.min_lr / cfg.lr if cfg.lr > 0 else 0.0

    def lr_scale(epoch: int) -> float:
        if epoch < warmup_epochs:
            return 0.01 + 0.99 * epoch / warmup_epochs
        progress = (epoch - warmup_epochs) / cosine_epochs
        return min_ratio + (1.0 - min_ratio) * 0.5 * (
            1.0 + math.cos(math.pi * progress)
        )

    return LambdaLR(optimizer, lr_lambda=lr_scale)


def _train_step(
    head: nn.Module,
    loss: nn.Module,
    batch: tuple[torch.Tensor, torch.Tensor],
    optimizer: AdamW,
    *,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    scaler: torch.amp.GradScaler | torch.cuda.amp.GradScaler | None,
    clip: float,
) -> torch.Tensor:
    embeddings, labels = (value.to(device, non_blocking=True) for value in batch)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
        value = loss(head(embeddings), labels).loss
    if scaler is not None:
        scaler.scale(value).backward()
        scaler.unscale_(optimizer)
    else:
        value.backward()
    if clip > 0:
        nn.utils.clip_grad_norm_(
            [
                parameter
                for group in optimizer.param_groups
                for parameter in group["params"]
            ],
            clip,
        )
    if scaler is not None:
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    return value.detach()


@torch.inference_mode()
def _evaluate(
    head: ProjectionHead,
    loss: nn.Module,
    gallery: EmbeddingDataset,
    queries: dict[str, EmbeddingDataset],
    *,
    device: torch.device,
    batch_size: int,
    include_loss: bool,
) -> dict[str, tuple[float, float]]:
    head.eval()
    loss.eval()
    gallery_vectors = project(
        head,
        gallery.embeddings,
        gallery.indices,
        device=device,
        batch_size=batch_size,
        desc=None,
    )
    index = VectorIndex(gallery_vectors.to(device), normalized=True)
    gallery_labels = torch.as_tensor(gallery.labels, device=device)[gallery.indices]
    results = {}
    for name, dataset in queries.items():
        correct = torch.zeros((), device=device, dtype=torch.long)
        loss_sum = torch.zeros((), device=device)
        for embeddings, labels in DataLoader(dataset, batch_size=batch_size):
            labels = labels.to(device)
            projected = head(embeddings.to(device))
            _, hits = index.search(projected, 1)
            correct += (gallery_labels[hits[:, 0]] == labels).sum()
            if include_loss:
                loss_sum += loss(projected, labels).loss * len(labels)
        results[name] = (float(loss_sum) / len(dataset), int(correct) / len(dataset))
    return results


def train(cfg: TrainConfig) -> Path:
    """Fit the model and return the path to the best standalone head."""
    device = get_device() if cfg.device == "auto" else torch.device(cfg.device)
    amp_dtypes = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}
    if cfg.precision not in amp_dtypes:
        raise ValueError(f"Unknown training precision: {cfg.precision}")
    amp_dtype = amp_dtypes[cfg.precision]
    if device.type not in {"cpu", "cuda", "mps"}:
        raise ValueError(f"Unsupported training device: {device}")
    if cfg.patience < 0 or cfg.min_delta < 0 or cfg.gradient_clip < 0:
        raise ValueError("patience, min_delta, and gradient_clip must be nonnegative.")
    output = Path(cfg.output_dir)
    metrics_path = output / "csv_logs/metrics.csv"
    if metrics_path.exists():
        raise FileExistsError(f"Training metrics already exist at {metrics_path}.")

    set_seed(cfg.seed, deterministic=cfg.deterministic)
    seeds = component_seeds(cfg.seed)
    data = asdict(cfg.data)
    if data["sampler_seed"] is None:
        data["sampler_seed"] = seeds["sampler"]
    data["pin_memory"] = cfg.data.pin_memory and device.type == "cuda"
    dm = EmbeddingDataModule(**data)
    dm.setup("fit")
    assert dm.store is not None
    if dm.store.dim != cfg.model.input_dim:
        raise ValueError(
            f"Store width {dm.store.dim} differs from "
            f"model input_dim {cfg.model.input_dim}."
        )
    head = ProjectionHead(**asdict(cfg.model))
    objective = build_loss(cfg.loss, dm.num_classes, head.output_dim)
    model = nn.ModuleDict({"projection_head": head, "loss": objective})
    hashes = (
        apply_controlled_initialization(model, seed=cfg.seed)
        if cfg.controlled_init
        else {}
    )
    model.to(device)
    optimizer = AdamW(
        model.parameters(), lr=cfg.optimizer.lr, weight_decay=cfg.optimizer.weight_decay
    )
    scheduler = _scheduler(optimizer, cfg.optimizer, cfg.max_epochs)
    scaler = None
    if amp_dtype == torch.float16 and device.type in {"cuda", "cpu"}:
        if hasattr(torch.amp, "GradScaler"):
            scaler = torch.amp.GradScaler(device.type)
        elif device.type == "cuda":
            scaler = torch.cuda.amp.GradScaler()

    set_seed(
        seeds["training"] if cfg.controlled_init else cfg.seed,
        deterministic=cfg.deterministic,
    )
    loader = dm.train_dataloader()
    gallery = (
        dm.knn_index_dataset if dm.knn_index_dataset is not None else dm.train_dataset
    )
    eval_batch_size = dm.knn_eval_batch_size or dm.batch_size

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_checkpoint = None
    best = early_best = -math.inf
    bad_epochs = 0
    with metrics_path.open("x", newline="") as metrics:
        resolved = asdict(cfg)
        resolved["device"] = str(device)
        resolved["data"] = data
        (output / "resolved_config.yaml").write_text(
            yaml.safe_dump(resolved, sort_keys=False)
        )
        (output / "provenance.json").write_text(
            json.dumps(
                {
                    "seed": cfg.seed,
                    "component_seeds": seeds,
                    "init_hashes": hashes,
                    "torch_version": str(torch.__version__),
                    "device": str(device),
                },
                indent=2,
            )
            + "\n"
        )
        writer = csv.DictWriter(metrics, fieldnames=_METRICS)
        writer.writeheader()
        for epoch in range(cfg.max_epochs):
            model.train()
            if dm.train_batch_sampler is not None:
                dm.train_batch_sampler.set_epoch(epoch)
            total = torch.zeros((), device=device)
            count = 0
            for batch in loader:
                size = len(batch[1])
                if size < 2:
                    continue  # BatchNorm requires at least two training samples.
                value = _train_step(
                    head,
                    objective,
                    batch,
                    optimizer,
                    device=device,
                    amp_dtype=amp_dtype,
                    scaler=scaler,
                    clip=cfg.gradient_clip,
                )
                total += value * size
                count += size
            if count == 0:
                raise ValueError("Training requires batches of at least two samples.")
            val_loss, score = _evaluate(
                head,
                objective,
                gallery,
                {"val": dm.val_dataset},
                include_loss=True,
                device=device,
                batch_size=eval_batch_size,
            )["val"]
            lr = optimizer.param_groups[0]["lr"]
            row = {
                "epoch": epoch,
                "train/loss": float(total) / count,
                "val/loss": val_loss,
                "val/knn_accuracy": score,
                "lr": lr,
            }
            writer.writerow(row)
            metrics.flush()
            logger.info("Epoch %d: %s", epoch, row)
            if score > best:
                path = checkpoint_dir / f"best-epoch={epoch}.pt"
                tmp = path.with_suffix(".tmp")
                try:
                    torch.save(
                        {
                            "state_dict": model.state_dict(),
                            "epoch": epoch,
                            "hyper_parameters": {"dropout": cfg.model.dropout},
                            "val/knn_accuracy": score,
                        },
                        tmp,
                    )
                    tmp.replace(path)
                finally:
                    tmp.unlink(missing_ok=True)
                if best_checkpoint is not None:
                    best_checkpoint.unlink()
                best_checkpoint, best = path, score

            scheduler.step()
            if score > early_best + cfg.min_delta:
                early_best, bad_epochs = score, 0
            else:
                bad_epochs += 1
                if bad_epochs >= cfg.patience:
                    break

        assert best_checkpoint is not None
        best_head = ProjectionHead.load(best_checkpoint).to(device)
        if cfg.test_after_fit:
            dm.setup("test")
            scores = _evaluate(
                best_head,
                objective,
                gallery,
                dm.test_datasets,
                include_loss=False,
                device=device,
                batch_size=eval_batch_size,
            )
            test_size = sum(len(dataset) for dataset in dm.test_datasets.values())
            if test_size == 0:
                raise ValueError("test_after_fit requires a nonempty test split.")
            score = (
                sum(len(dm.test_datasets[key]) * scores[key][1] for key in scores)
                / test_size
            )
            writer.writerow(
                {
                    "epoch": int(best_checkpoint.stem.split("=")[1]),
                    "test/knn_accuracy": score,
                }
            )
    return best_head.to("cpu").save(output / "projection_head.pt")
