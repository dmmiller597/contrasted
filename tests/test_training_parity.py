"""Lock sampling, scheduling, objective updates, and best-head selection."""

import copy
import csv
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch.optim import AdamW

from contrasted.projection import ProjectionHead
from contrasted.samplers import BalancedMPerClassBatchSampler
from contrasted.train import (
    LossConfig,
    OptimizerConfig,
    TrainConfig,
    _scheduler,
    _train_step,
    build_loss,
    train,
)
from tests.test_training_smoke import small_config


def test_batch_schedule_is_reproducible():
    sampler = BalancedMPerClassBatchSampler(
        [0, 0, 1, 1, 1, 2, 2, 3, 3],
        batch_size=4,
        m_per_class=2,
        batches_per_epoch=5,
        seed=3040,
    )
    # Ordered batch rows from the pre-release sampler, including singleton classes.
    expected = [
        "56a81a76d1f7b25cdbbfbb49347a4bfbc3f24facec6d19f4214ea202ac001918",
        "fb9bbf917fbe27d65a9daf30f02f895b9bbf9e6c12cc0e58430ebd09b074504f",
        "baafe5bbd555e8a0aa55e449a0806c7dbeba49ba533a0bcf6355b8535013e987",
    ]
    for epoch, digest in enumerate(expected):
        sampler.set_epoch(epoch)
        list(sampler)
        assert sampler.schedule_stats()["sha256"] == digest


def test_warmup_and_cosine_learning_rates():
    cfg = OptimizerConfig(lr=0.012, warmup_epochs=3, min_lr=1e-6)
    optim = AdamW([torch.nn.Parameter(torch.zeros(1))], lr=cfg.lr)
    scheduler = _scheduler(optim, cfg, max_epochs=8)
    observed = []
    for epoch in range(9):
        observed.append(optim.param_groups[0]["lr"])
        if epoch < 8:
            optim.step()
            scheduler.step()

    expected = [cfg.lr * (0.01 + 0.99 * i / 3) for i in range(3)]
    expected += [
        cfg.min_lr + (cfg.lr - cfg.min_lr) * (1 + math.cos(math.pi * i / 5)) / 2
        for i in range(6)
    ]
    assert observed == pytest.approx(expected, rel=1e-12, abs=1e-12)


def reference_loss(name, projected, targets, objective):
    if name == "ccl":
        cosine = projected @ F.normalize(objective.centers).T
        hot = F.one_hot(targets, 3).float()
        smoothed = 0.9 * hot + 0.05 * (1 - hot)
        logits = 32 * (cosine - 0.3 * hot)
        return (
            -(smoothed * logits.log_softmax(1)).sum(1).mean()
            + (projected - F.normalize(objective.centers)[targets])
            .square()
            .sum(1)
            .mean()
        )
    if name == "proxy_anchor":
        cosine = projected @ F.normalize(objective.proxies).T
        pos = []
        neg = []
        for c in range(3):
            pos.append((-32 * (cosine[targets == c, c] - 0.1)).exp().sum().log1p())
            neg.append((32 * (cosine[targets != c, c] + 0.1)).exp().sum().log1p())
        return torch.stack(pos).mean() + torch.stack(neg).mean()

    cosine = projected @ projected.T
    terms = []
    for i, target in enumerate(targets):
        other = torch.arange(len(targets)) != i
        positives = cosine[i][other & (targets == target)]
        if name == "supcon":
            terms.append((cosine[i][other] / 0.1).logsumexp(0) - positives.mean() / 0.1)
        else:
            negatives = cosine[i][targets != target]
            terms.append((negatives.max() - positives.min() + 0.3).relu())
    return torch.stack(terms).mean()


@pytest.mark.parametrize("name", ["ccl", "proxy_anchor", "supcon", "triplet"])
def test_training_step_matches_reference(name):
    torch.manual_seed(42)
    head = ProjectionHead(8, 7, 4)
    # BatchNorm cancels this bias algebraically. AdamW magnifies its near-zero
    # rounding residual, which depends on the reference reduction order.
    head.net[0].bias.requires_grad_(False)
    loss = build_loss(LossConfig(name=name), 3, 4)
    other_head, other_loss = copy.deepcopy((head, loss))
    params = [*head.parameters(), *loss.parameters()]
    other_params = [*other_head.parameters(), *other_loss.parameters()]
    opt = AdamW(params, lr=0.001)
    other_opt = AdamW(other_params, lr=0.001)
    x = torch.randn(6, 8)
    y = torch.tensor([0, 0, 1, 1, 2, 2])
    expected = reference_loss(name, other_head(x), y, other_loss)
    expected.backward()
    torch.nn.utils.clip_grad_norm_(other_params, 1.0)
    other_opt.step()
    actual = _train_step(
        head,
        loss,
        (x, y),
        opt,
        device=torch.device("cpu"),
        amp_dtype=None,
        clip=1.0,
        scaler=None,
    )
    torch.testing.assert_close(actual, expected.detach())
    for a, b in zip(params, other_params, strict=True):
        torch.testing.assert_close(a, b, atol=1e-7, rtol=1e-5)


def test_best_checkpoint_plateau_and_export(tmp_path, monkeypatch):
    cfg = small_config(tmp_path)
    cfg.max_epochs = 10
    cfg.patience = 2
    cfg.min_delta = 0.05
    scores = iter([0.2, 0.8, 0.81, 0.81])
    states = []
    x = torch.randn(4, cfg.model.input_dim)

    def evaluate(head, loss, gallery, queries, **kwargs):
        assert len(gallery) > len(next(iter(queries.values())))
        with torch.inference_mode():
            current = head.eval()(x)
        if "val" in queries:
            states.append(current)
            return {"val": (0.0, next(scores))}
        torch.testing.assert_close(current, states[2], atol=0, rtol=0)
        return dict.fromkeys(queries, (0.0, 0.75))

    monkeypatch.setattr("contrasted.train._evaluate", evaluate)
    result = train(cfg)
    assert len(states) == 4
    (checkpoint,) = (result.parent / "checkpoints").glob("*.pt")
    assert checkpoint.name == "best-epoch=2.pt"
    assert torch.load(checkpoint, weights_only=True)["val/knn_accuracy"] == 0.81
    assert torch.load(result, weights_only=True)["output_dim"] == cfg.model.output_dim
    torch.testing.assert_close(
        ProjectionHead.load(result)(x), states[2], atol=0, rtol=0
    )
    with (result.parent / "csv_logs/metrics.csv").open() as stream:
        assert list(csv.DictReader(stream))[-1]["test/knn_accuracy"] == "0.75"


@pytest.mark.parametrize("recipe", sorted(Path("configs/train").glob("*.yaml")))
def test_public_recipe_loads(recipe):
    cfg = TrainConfig.from_yaml(recipe)
    assert cfg.model.dropout == 0.1
    assert cfg.loss == LossConfig(margin=0.3)
