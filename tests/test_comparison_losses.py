"""Comparison objectives: finite losses, gradients and positive-free batches."""

import pytest
import torch
import torch.nn.functional as F

from contrasted.losses import BatchHardTripletLoss, ProxyAnchorLoss, SupConLoss


def _batch(
    labels: list[int], dim: int = 16, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    embeddings = F.normalize(torch.randn(len(labels), dim), dim=1).requires_grad_()
    return embeddings, torch.tensor(labels)


@pytest.mark.parametrize(
    "loss",
    [
        BatchHardTripletLoss(),
        SupConLoss(),
        ProxyAnchorLoss(num_classes=4, embedding_dim=16),
    ],
)
def test_loss_is_finite_and_differentiable(loss):
    embeddings, labels = _batch([0, 0, 1, 1, 2, 3])
    output = loss(embeddings, labels)
    output.loss.backward()
    assert torch.isfinite(output.loss)
    assert torch.isfinite(embeddings.grad).all()
    assert embeddings.grad.abs().sum() > 0


@pytest.mark.parametrize("loss", [BatchHardTripletLoss(), SupConLoss()])
def test_pair_losses_ignore_batches_without_positives(loss):
    embeddings, labels = _batch([0, 1, 2, 3])
    output = loss(embeddings, labels)
    output.loss.backward()
    assert output.loss.item() == 0.0
    assert output.diagnostics["valid_anchor_fraction"].item() == 0.0
    assert torch.isfinite(embeddings.grad).all()


def test_pair_losses_report_anchor_coverage():
    embeddings, labels = _batch([0, 0, 1, 2])
    output = SupConLoss()(embeddings, labels)
    assert output.diagnostics["valid_anchor_fraction"].item() == pytest.approx(0.5)


def test_triplet_is_zero_when_classes_are_separated_by_the_margin():
    a = torch.tensor([1.0, 0.0])
    b = torch.tensor([0.0, 1.0])
    embeddings = torch.stack([a, a, b, b])
    output = BatchHardTripletLoss(margin=0.3)(embeddings, torch.tensor([0, 0, 1, 1]))
    assert output.loss.item() == pytest.approx(0.0)


def test_proxy_anchor_singleton_class_still_gets_gradient():
    loss = ProxyAnchorLoss(num_classes=4, embedding_dim=16)
    embeddings, labels = _batch([0, 1, 2, 3])
    loss(embeddings, labels).loss.backward()
    assert embeddings.grad.abs().sum() > 0
    assert loss.proxies.grad.abs().sum() > 0
