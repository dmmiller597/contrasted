#!/usr/bin/env python3
"""Full-roster C/A/T/H accuracy for TEDLH prediction TSVs."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))  # repository root
from reproduce.paths import SAN, SCRATCH  # noqa: E402  (set in .env)

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from parse_hhr import VARIANTS, pred_name_for

LEVELS = ("C", "A", "T", "H")
NO_PREDICTION = frozenset({"no_hit", "unknown", ""})

METHOD_LABELS = {
    "lite": "TEDLH-lite",
    "full": "TEDLH-full",
    "trainonly": "TEDLH train-only",
}

GALLERY_NOTES = {
    "lite": "~50k CATH-mapped TED HMMs; contains test-split domains",
    "full": (
        "~934k TED-member profiles over the same ~50k CATH seeds; "
        "contains test-split domains"
    ),
    "trainonly": "full gallery restricted to profiles seeded by training-split domains",
}


def cath_level(code: str, level: str) -> str:
    parts = code.split(".")
    if level == "C":
        return parts[0] if parts else ""
    if level == "A":
        return ".".join(parts[:2])
    if level == "T":
        return ".".join(parts[:3])
    return code


def bootstrap_ci(
    hits: np.ndarray, n_replicates: int, rng: np.random.Generator
) -> tuple[float, float]:
    draws = rng.integers(0, len(hits), size=(n_replicates, len(hits)))
    means = hits[draws].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def evaluate(
    *,
    split_dir: Path,
    pred_path: Path,
    n_replicates: int,
    seed: int,
    method: str,
) -> dict:
    test_ids = [
        ln.strip()
        for ln in (split_dir / "test_ids.txt").read_text().splitlines()
        if ln.strip()
    ]
    with pred_path.open() as fh:
        by_id = {row["query_id"]: row for row in csv.DictReader(fh, delimiter="\t")}
    missing = [qid for qid in test_ids if qid not in by_id]
    if missing:
        raise KeyError(
            f"{len(missing)} test ids absent from preds (e.g. {missing[:3]})"
        )

    answered = sum(
        1 for qid in test_ids if by_id[qid]["predicted_sf"] not in NO_PREDICTION
    )
    rng = np.random.default_rng(seed)
    out: dict = {
        "method": method,
        "method_kind": "cath_mapped_ted_hmm_annotation",
        "n_queries": len(test_ids),
        "answered": answered,
        "split_dir": str(split_dir),
        "preds": str(pred_path),
    }
    for level in LEVELS:
        hits = np.asarray(
            [
                by_id[qid]["predicted_sf"] not in NO_PREDICTION
                and cath_level(by_id[qid]["true_sf"], level)
                == cath_level(by_id[qid]["predicted_sf"], level)
                for qid in test_ids
            ],
            dtype=bool,
        )
        lo, hi = bootstrap_ci(hits, n_replicates, rng)
        out[f"acc_{level}"] = float(hits.mean())
        out[f"lo_{level}"] = lo
        out[f"hi_{level}"] = hi
    return out


def caveats_for(variant: str, exclude_self: bool) -> list[str]:
    """Say plainly what each variant does and does not control for."""
    if variant == "trainonly":
        return [
            "Gallery restricted to training-split seeds, so no test/val domain and no "
            "identity-filtered domain can be retrieved.",
            "Profiles still carry TED (AFDB) members that were never "
            "identity-filtered against the test set, so this is gallery-level "
            "fairness, not leakage-free.",
            "TEDLH spans only a subset of training superfamilies, so the correct "
            "answer is unreachable for some queries; see the reachability ceiling "
            "in the supplement.",
        ]
    if exclude_self:
        return [
            "Diagnostic only. Removes the query's own profile but keeps domains "
            "the split excluded from training for >=20%/40% identity to test, so "
            "it is still leaked.",
        ]
    return [
        "NOT a fair train-gallery baseline: the gallery contains test-split domains as "
        "profile seeds.",
    ]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=("S20", "S40"), required=True)
    p.add_argument("--variant", choices=tuple(VARIANTS), default="lite")
    p.add_argument("--exclude-self", action="store_true")
    p.add_argument(
        "--root",
        type=Path,
        default=Path(SAN),
    )
    p.add_argument("--scratch", type=Path, default=Path(SCRATCH))
    p.add_argument("--n-replicates", type=int, default=2000)
    p.add_argument("--seed", type=int, default=20260806)
    args = p.parse_args()

    split_dir = args.root / f"data/cath_{args.split.lower()}_split"
    out_root = args.scratch / "outputs/classification_accuracy"
    pred_name = pred_name_for(args.split, args.variant, args.exclude_self)
    pred_path = out_root / "table1_preds" / pred_name / "tedlh_results.tsv"

    run_dir = (
        out_root / "tedlh_runs" / f"{args.split}{VARIANTS[args.variant].run_suffix}"
    )
    metrics_path = run_dir / (
        "metrics_selfexcl.json" if args.exclude_self else "metrics.json"
    )

    method = METHOD_LABELS[args.variant]
    if args.exclude_self:
        method += " (self-excluded)"

    result = evaluate(
        split_dir=split_dir,
        pred_path=pred_path,
        n_replicates=args.n_replicates,
        seed=args.seed,
        method=method,
    )
    result["variant"] = args.variant
    result["exclude_self"] = args.exclude_self
    result["gallery"] = GALLERY_NOTES[args.variant]
    result["fair_table1_train_gallery"] = args.variant == "trainonly"
    result["caveats"] = caveats_for(args.variant, args.exclude_self)

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"wrote {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
