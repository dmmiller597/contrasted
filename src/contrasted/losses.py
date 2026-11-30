"""Center contrastive loss (CCL) used to train the projection head.

Batch-hard triplet, supervised contrastive and Proxy-Anchor losses are kept
for the matched objective comparison; production heads use CCL only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


@dataclass
class ObjectiveOutput:
    """Structured objective result for logging component losses and diagnostics."""

    loss: Tensor
    components: dict[str, Tensor] = field(default_factory=dict)
    diagnostics: dict[str, Tensor] = field(default_factory=dict)


def _validate_proxy_hparams(
    *,
    num_classes: int,
    embedding_dim: int,
    margin: float,
    scale: float,
    label_smoothing: float,
) -> None:
    if num_classes <= 1:
        raise ValueError("num_classes must be greater than 1.")
    if embedding_dim <= 0:
        raise ValueError("embedding_dim must be positive.")
    if margin < 0:
        raise ValueError("margin must be non-negative.")
    if scale <= 0:
        raise ValueError("scale must be positive.")
    if not 0 <= label_smoothing < 1:
        raise ValueError("label_smoothing must be in the interval [0, 1).")


def _normalized_softmax_per_sample(
    embeddings: Tensor,
    labels: Tensor,
    bank: Tensor,
    *,
    scale: float,
    margin: float,
    label_smoothing: float,
) -> tuple[Tensor, Tensor]:
    """Per-sample CE and target cosines for a normalized proxy bank.

    ``bank`` is normalized differentiably (no in-place parameter mutation).
    Embeddings are promoted to FP32 before the similarity expression. Under a
    surrounding mixed-precision autocast context, PyTorch may still execute
    eligible matrix operations in the configured autocast dtype.
    """
    if embeddings.ndim != 2:
        raise ValueError("embeddings must have shape (batch_size, embedding_dim).")
    if labels.ndim != 1 or labels.shape[0] != embeddings.shape[0]:
        raise ValueError("labels must have shape (batch_size,).")

    num_classes = bank.shape[0]
    labels = labels.to(device=embeddings.device, dtype=torch.long)
    if labels.numel() and (labels.min() < 0 or labels.max() >= num_classes):
        raise ValueError("labels must be in the range [0, num_classes).")

    centers = F.normalize(bank, p=2, dim=1)
    embeddings = embeddings.float()
    cosine = embeddings @ centers.T
    target_cosine = cosine.gather(1, labels.unsqueeze(1)).squeeze(1)

    one_hot = F.one_hot(labels, num_classes=num_classes).to(cosine.dtype)
    logits = scale * cosine - one_hot * (scale * margin)
    log_probs = logits - torch.logsumexp(logits, dim=1, keepdim=True)

    if label_smoothing > 0:
        off_value = label_smoothing / (num_classes - 1)
        target_probs = torch.full_like(log_probs, off_value)
        target_probs = target_probs.scatter(
            1,
            labels.unsqueeze(1),
            1.0 - label_smoothing,
        )
        contrastive = -(target_probs * log_probs).sum(dim=1)
    else:
        contrastive = -log_probs.gather(1, labels.unsqueeze(1)).squeeze(1)

    return contrastive, target_cosine


def _init_unit_proxies(num_classes: int, embedding_dim: int) -> nn.Parameter:
    proxies = torch.empty(num_classes, embedding_dim)
    nn.init.kaiming_normal_(proxies, mode="fan_out")
    proxies = F.normalize(proxies, p=2, dim=1)
    return nn.Parameter(proxies)


class CenterContrastiveLoss(nn.Module):
    """Center Contrastive Loss (Cai et al., arXiv 2023).

    Expects L2-normalized embeddings from ProjectionHead and maintains a
    trainable, L2-normalized class center bank. This implements the paper's
    large-margin center contrast plus ``lambda_ * ||x - c_y||_2^2`` center
    constraint. For normalized vectors this is Eq. (5) plus the additive
    ``2 * lambda_`` constant that Eq. (5) drops.

    The learnable bank remains ``self.centers`` so existing checkpoints load.
    """

    def __init__(
        self,
        num_classes: int,
        embedding_dim: int,
        margin: float = 0.0,
        scale: float = 16.0,
        lambda_: float = 2.0,
        label_smoothing: float = 0.1,
    ):
        super().__init__()
        _validate_proxy_hparams(
            num_classes=num_classes,
            embedding_dim=embedding_dim,
            margin=margin,
            scale=scale,
            label_smoothing=label_smoothing,
        )
        if lambda_ < 0:
            raise ValueError("lambda_ must be non-negative.")

        self.num_classes = num_classes
        self.embedding_dim = embedding_dim
        self.margin = margin
        self.scale = scale
        self.lambda_ = lambda_
        self.label_smoothing = label_smoothing
        self.centers = _init_unit_proxies(num_classes, embedding_dim)

    def forward(self, embeddings: Tensor, labels: Tensor) -> ObjectiveOutput:
        if embeddings.shape[1] != self.embedding_dim:
            raise ValueError(
                f"Expected embeddings with dimension {self.embedding_dim}, "
                f"got {embeddings.shape[1]}."
            )
        contrastive, target_cosine = _normalized_softmax_per_sample(
            embeddings,
            labels,
            self.centers,
            scale=self.scale,
            margin=self.margin,
            label_smoothing=self.label_smoothing,
        )
        center_constraint = self.lambda_ * (2.0 - 2.0 * target_cosine)
        loss_h = contrastive.mean()
        loss_center = center_constraint.mean()
        loss = loss_h + loss_center
        return ObjectiveOutput(
            loss=loss,
            components={"loss_h_proxy": loss_h, "loss_center": loss_center},
        )

    def __repr__(self) -> str:
        return (
            f"CenterContrastiveLoss(num_classes={self.num_classes}, "
            f"embedding_dim={self.embedding_dim}, margin={self.margin}, "
            f"scale={self.scale}, lambda_={self.lambda_}, "
            f"label_smoothing={self.label_smoothing})"
        )


# Large negative fill for masked log-sum-exp; finite so empty rows keep
# well-defined (zero) gradients instead of NaN.
_MASK_FILL = -1.0e4


def _same_label_masks(labels: Tensor) -> tuple[Tensor, Tensor]:
    """Positive (same label, not self) and negative masks for a batch."""
    labels = labels.view(-1, 1)
    same = labels == labels.T
    eye = torch.eye(labels.shape[0], dtype=torch.bool, device=labels.device)
    return same & ~eye, ~same


class BatchHardTripletLoss(nn.Module):
    """Batch-hard triplet loss on cosine distance (Hermans et al., 2017).

    Each anchor uses its farthest same-label and nearest other-label domain in
    the batch. Anchors without a same-label partner in the batch contribute
    nothing, which is the limitation the CCL comparison measures.
    """

    def __init__(self, margin: float = 0.3):
        super().__init__()
        if margin < 0:
            raise ValueError("margin must be non-negative.")
        self.margin = margin

    def forward(self, embeddings: Tensor, labels: Tensor) -> ObjectiveOutput:
        embeddings = embeddings.float()
        distance = 1.0 - embeddings @ embeddings.T
        positive, negative = _same_label_masks(labels.to(embeddings.device))
        valid = positive.any(dim=1) & negative.any(dim=1)

        hardest_positive = distance.masked_fill(~positive, -1.0).amax(dim=1)
        hardest_negative = distance.masked_fill(~negative, 3.0).amin(dim=1)
        per_anchor = F.relu(hardest_positive - hardest_negative + self.margin)
        if valid.any():
            loss = per_anchor[valid].mean()
        else:
            loss = embeddings.sum() * 0.0
        return ObjectiveOutput(
            loss=loss,
            diagnostics={"valid_anchor_fraction": valid.float().mean()},
        )

    def __repr__(self) -> str:
        return f"BatchHardTripletLoss(margin={self.margin})"


class SupConLoss(nn.Module):
    """Supervised contrastive loss (Khosla et al., NeurIPS 2020).

    Anchors without a same-label partner in the batch are excluded.
    """

    def __init__(self, temperature: float = 0.1):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive.")
        self.temperature = temperature

    def forward(self, embeddings: Tensor, labels: Tensor) -> ObjectiveOutput:
        embeddings = embeddings.float()
        logits = embeddings @ embeddings.T / self.temperature
        positive, _ = _same_label_masks(labels.to(embeddings.device))
        eye = torch.eye(logits.shape[0], dtype=torch.bool, device=logits.device)
        log_prob = logits - torch.logsumexp(
            logits.masked_fill(eye, _MASK_FILL), dim=1, keepdim=True
        )
        n_positive = positive.sum(dim=1)
        valid = n_positive > 0
        if valid.any():
            mean_log_prob = (log_prob * positive).sum(dim=1)[valid] / n_positive[valid]
            loss = -mean_log_prob.mean()
        else:
            loss = embeddings.sum() * 0.0
        return ObjectiveOutput(
            loss=loss,
            diagnostics={"valid_anchor_fraction": valid.float().mean()},
        )

    def __repr__(self) -> str:
        return f"SupConLoss(temperature={self.temperature})"


class ProxyAnchorLoss(nn.Module):
    """Proxy-Anchor loss (Kim et al., CVPR 2020) with a normalized proxy bank.

    Uses masked log-sum-exp, so ``log(1 + sum exp(.))`` is evaluated stably as
    ``softplus(logsumexp(.))``.
    """

    def __init__(
        self,
        num_classes: int,
        embedding_dim: int,
        margin: float = 0.1,
        alpha: float = 32.0,
    ):
        super().__init__()
        _validate_proxy_hparams(
            num_classes=num_classes,
            embedding_dim=embedding_dim,
            margin=margin,
            scale=alpha,
            label_smoothing=0.0,
        )
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim
        self.margin = margin
        self.alpha = alpha
        self.proxies = _init_unit_proxies(num_classes, embedding_dim)

    def forward(self, embeddings: Tensor, labels: Tensor) -> ObjectiveOutput:
        embeddings = embeddings.float()
        labels = labels.to(device=embeddings.device, dtype=torch.long)
        cosine = embeddings @ F.normalize(self.proxies, p=2, dim=1).T
        is_positive = F.one_hot(labels, num_classes=self.num_classes).bool()

        positive_lse = torch.logsumexp(
            (-self.alpha * (cosine - self.margin)).masked_fill(
                ~is_positive, _MASK_FILL
            ),
            dim=0,
        )
        negative_lse = torch.logsumexp(
            (self.alpha * (cosine + self.margin)).masked_fill(is_positive, _MASK_FILL),
            dim=0,
        )
        with_positive = is_positive.any(dim=0)
        loss_positive = F.softplus(positive_lse[with_positive]).mean()
        loss_negative = F.softplus(negative_lse).sum() / self.num_classes
        return ObjectiveOutput(
            loss=loss_positive + loss_negative,
            components={"loss_pos": loss_positive, "loss_neg": loss_negative},
        )

    def __repr__(self) -> str:
        return (
            f"ProxyAnchorLoss(num_classes={self.num_classes}, "
            f"embedding_dim={self.embedding_dim}, margin={self.margin}, "
            f"alpha={self.alpha})"
        )
