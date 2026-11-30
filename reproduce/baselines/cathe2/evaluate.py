#!/usr/bin/env python3
"""Full-roster C/A/T/H accuracy for CATHe2 prediction TSVs (Table 1 protocol)."""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path

import numpy as np

LEVELS = ("C", "A", "T", "H")
logger = logging.getLogger(__name__)


def cath_level(code: str, level: str) -> str:
    parts = code.split(".")
    if level == "C":
        return parts[0] if parts else ""
    if level == "A":
        return ".".join(parts[:2])
    if level == "T":
        return ".".join(parts[:3])
    return code


def read_roster(split_dir: Path, pred_path: Path) -> list[tuple[str, str]]:
    """Return (query_id, true_sf) for every test id, in test_ids.txt order."""
    test_ids = [
        line.strip()
        for line in (split_dir / "test_ids.txt").read_text().splitlines()
        if line.strip()
    ]
    by_id: dict[str, str] = {}
    with pred_path.open() as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            by_id[row["query_id"]] = row["true_sf"]
    missing = [qid for qid in test_ids if qid not in by_id]
    if missing:
        # Fall back: use true_sf only when present; evaluate still needs truths.
        raise KeyError(
            f"{len(missing)} test ids absent from preds (e.g. {missing[:3]})"
        )
    return [(qid, by_id[qid]) for qid in test_ids]


def level_hits(
    roster: list[tuple[str, str]], pred_by_id: dict[str, str | None]
) -> dict[str, np.ndarray]:
    hits: dict[str, np.ndarray] = {}
    for level in LEVELS:
        arr = []
        for qid, true_sf in roster:
            pred = pred_by_id.get(qid)
            ok = (
                pred is not None
                and pred not in ("no_hit", "unknown", "")
                and cath_level(true_sf, level) == cath_level(pred, level)
            )
            arr.append(ok)
        hits[level] = np.asarray(arr, dtype=bool)
    return hits


def bootstrap_ci(
    hits: np.ndarray, n_replicates: int, rng: np.random.Generator
) -> tuple[float, float]:
    n = len(hits)
    draws = rng.integers(0, n, size=(n_replicates, n))
    means = hits[draws].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def evaluate_preds(
    *,
    split_dir: Path,
    pred_path: Path,
    n_replicates: int = 2000,
    seed: int = 20260806,
) -> dict:
    roster = read_roster(split_dir, pred_path)
    pred_by_id: dict[str, str | None] = {qid: None for qid, _ in roster}
    with pred_path.open() as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            pred_by_id[row["query_id"]] = row["predicted_sf"]

    hits = level_hits(roster, pred_by_id)
    rng = np.random.default_rng(seed)
    row: dict = {
        "pred_path": str(pred_path),
        "split_dir": str(split_dir),
        "n_queries": len(roster),
        "answered": sum(
            1 for v in pred_by_id.values() if v not in (None, "", "no_hit")
        ),
    }
    for level in LEVELS:
        acc = float(hits[level].mean())
        lo, hi = bootstrap_ci(hits[level], n_replicates, rng)
        row[f"acc_{level}"] = acc
        row[f"lo_{level}"] = lo
        row[f"hi_{level}"] = hi
    return row


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split-dir", type=Path, required=True)
    p.add_argument("--preds", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n-replicates", type=int, default=2000)
    p.add_argument("--seed", type=int, default=20260806)
    args = p.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    metrics = evaluate_preds(
        split_dir=args.split_dir,
        pred_path=args.preds,
        n_replicates=args.n_replicates,
        seed=args.seed,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(metrics, indent=2) + "\n")
    logger.info(
        "H=%.2f%% [%.2f-%.2f]  C=%.2f T=%.2f  n=%d -> %s",
        100 * metrics["acc_H"],
        100 * metrics["lo_H"],
        100 * metrics["hi_H"],
        100 * metrics["acc_C"],
        100 * metrics["acc_T"],
        metrics["n_queries"],
        args.out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
