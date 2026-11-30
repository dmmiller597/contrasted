#!/usr/bin/env python
"""R3: validation-locked selective threshold (replaces test-set tuning).

The headline d=0.1238 was chosen on the 699 test queries to hit ~98% precision
-- circular. This calibrates the distance threshold on the VALIDATION set (the
smallest d giving precision >= target on val), then reports the LOCKED test
coverage and precision with a Clopper-Pearson exact CI. Index = training
reference; queries = val (calibration) then test (locked).

Usage:
  uv run --no-sync python analysis/baselines/classification_accuracy/compute_locked_threshold.py --device cpu
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import beta

from contrasted.data import EmbeddingStore, load_domain_ids_from_fasta
from contrasted.projection import ProjectionHead, project
from contrasted.search import VectorIndex

ROOT = Path(__file__).resolve().parents[3]


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    lo = beta.ppf(alpha / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - alpha / 2, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def one_nn(proj, idx_rows, q_rows, labels, device):
    vindex = VectorIndex(torch.from_numpy(proj[idx_rows]).float(), normalized=True).to(device)
    sims, nbr = vindex.search(torch.from_numpy(proj[q_rows]).float(), k=1)
    dist = (1.0 - sims.squeeze(1)).cpu().numpy()
    pred = labels[idx_rows][nbr.squeeze(1).cpu().numpy()]
    correct = pred == labels[q_rows]
    return dist, correct


def nearest_centroid(proj, idx_rows, q_rows, labels, device):
    """Distance to the nearest class centroid, and whether that class is right.

    Centroids are the L2-normalised means of the projected reference embeddings
    for each class, i.e. the prototypes the deployed index would store. Under the
    center-contrastive objective these outperform 1-NN while shrinking the
    reference roughly 20-fold, so the deployed operating point has to be
    calibrated on centroid distance rather than nearest-neighbour distance --
    the two live on different scales and a threshold does not transfer.
    """
    ref_labels = labels[idx_rows]
    classes = np.unique(ref_labels)
    centroids = np.stack(
        [proj[idx_rows][ref_labels == c].mean(axis=0) for c in classes]
    )
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)

    vindex = VectorIndex(
        torch.from_numpy(centroids).float(), normalized=True
    ).to(device)
    sims, nbr = vindex.search(torch.from_numpy(proj[q_rows]).float(), k=1)
    dist = (1.0 - sims.squeeze(1)).cpu().numpy()
    pred = classes[nbr.squeeze(1).cpu().numpy()]
    correct = pred == labels[q_rows]
    return dist, correct


def calibrate_threshold(
    distances: np.ndarray,
    correct: np.ndarray,
    target_precision: float,
    *,
    precision_bound: str = "point",
    alpha: float = 0.05,
) -> float:
    """Largest distance threshold whose accepted-set precision meets the target.

    precision_bound:
      - "point": observed precision >= target (optimistic; original behaviour)
      - "lcb": Clopper--Pearson lower (1-alpha) bound >= target (risk-controlled)
    """
    ts = np.unique(distances)
    ok: list[float] = []
    for t in ts:
        accepted = distances <= t
        n = int(accepted.sum())
        if n == 0:
            continue
        k = int(correct[accepted].sum())
        if precision_bound == "lcb":
            lo, _ = clopper_pearson(k, n, alpha=alpha)
            meets = lo >= target_precision
        else:
            meets = (k / n) >= target_precision
        if meets:
            ok.append(float(t))
    return max(ok) if ok else float(ts.min())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/best.ckpt")
    ap.add_argument("--embedding_dir", type=Path, default=ROOT / "data/cath-domain-seqs-S100-prostt5")
    ap.add_argument("--train_fasta", type=Path, default=ROOT / "data/cath_s30_split/train_excl_holdouts.fasta")
    ap.add_argument("--val_fasta", type=Path, default=ROOT / "data/cath_s30_split/val.fasta")
    ap.add_argument("--test_fasta", type=Path, default=ROOT / "data/cath_s30_split/test.fasta")
    ap.add_argument("--target_precision", type=float, default=0.98)
    ap.add_argument(
        "--precision_bound",
        choices=("point", "lcb"),
        default="point",
        help="point = observed val precision; lcb = Clopper-Pearson lower bound",
    )
    ap.add_argument(
        "--metric",
        choices=("nn", "centroid"),
        default="nn",
        help="Retrieval mode the threshold is calibrated for",
    )
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "analysis/baselines/classification_accuracy/results/locked_threshold.json")
    args = ap.parse_args()

    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    store = EmbeddingStore.from_dir(args.embedding_dir, require_labels=True)
    labels = np.asarray(store.labels)
    head = ProjectionHead.load(args.checkpoint).to(device).eval()
    proj = project(head, store.embeddings, device=device, desc="project").numpy().astype(np.float32)

    def rows(fa):
        return np.array([store.id_to_idx[i] for i in load_domain_ids_from_fasta(fa) if i in store.id_to_idx])

    idx = rows(args.train_fasta)
    retrieve = one_nn if args.metric == "nn" else nearest_centroid
    val_d, val_c = retrieve(proj, idx, rows(args.val_fasta), labels, device)
    test_d, test_c = retrieve(proj, idx, rows(args.test_fasta), labels, device)

    best_t = calibrate_threshold(
        val_d, val_c, args.target_precision, precision_bound=args.precision_bound
    )

    acc = test_d <= best_t
    n_acc = int(acc.sum())
    n_correct = int(test_c[acc].sum())
    prec = n_correct / n_acc if n_acc else 0.0
    lo, hi = clopper_pearson(n_correct, n_acc)
    result = {
        "checkpoint": args.checkpoint.name,
        "metric": args.metric,
        "n_index": int(len(idx)),
        "target_precision": args.target_precision,
        "precision_bound": args.precision_bound,
        "val_calibrated_threshold": round(best_t, 5),
        "test": {
            "n": len(test_d),
            "accepted": n_acc,
            "coverage": round(n_acc / len(test_d), 4),
            "precision": round(prec, 4),
            "precision_ci95": [round(lo, 4), round(hi, 4)],
            "errors": n_acc - n_correct,
            "top1_accuracy": round(float(test_c.mean()), 4),
        },
        "note": (
            "Threshold calibrated on validation, locked on test (no test tuning). "
            f"precision_bound={args.precision_bound}."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
