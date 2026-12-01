#!/usr/bin/env python
"""Compute accuracy vs coverage at different distance thresholds.

For each test sample, finds nearest neighbor in lookup set and computes:
- Accuracy at CATH hierarchy levels (C, A, T, H)
- Coverage (fraction of test samples with neighbor within threshold)

This recreates the data needed for the accuracy vs coverage plot.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import polars as pl

# Add project root to path for imports
project_root = Path(__file__).resolve().parents[3]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from reproduce.baselines.classification_accuracy.shared import (
    extract_cath_levels,
    get_device,
    load_labels,
)

from contrasted.data import EmbeddingStore, load_domain_ids_from_fasta
from contrasted.projection import ProjectionHead, project
from contrasted.search import normalize_numpy, search_numpy

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def find_optimal_threshold(
    df: pl.DataFrame,
    accuracy_col: str = 'accuracy_H'
) -> dict:
    """Find optimal distance threshold using product maximization (coverage * accuracy).
    
    This is the simplest elbow method that balances coverage and accuracy equally.
    
    Args:
        df: DataFrame with columns 'threshold', 'coverage', and accuracy columns
        accuracy_col: Which accuracy column to use ('accuracy_C', 'accuracy_A', 
                     'accuracy_T', 'accuracy_H')
        
    Returns:
        Dictionary with:
        - 'threshold': Optimal threshold value
        - 'coverage': Coverage at optimal threshold
        - 'accuracy': Accuracy at optimal threshold
        - 'score': Product score (coverage * accuracy) at optimal threshold
        - 'index': Index in dataframe of optimal point
    """
    if accuracy_col not in df.columns:
        raise ValueError(f"Accuracy column '{accuracy_col}' not found in dataframe")

    # Remove any rows with NaN values
    df_clean = df.select(['threshold', 'coverage', accuracy_col]).drop_nulls()

    if len(df_clean) < 3:
        raise ValueError("Need at least 3 data points to find optimal threshold")

    thresholds = df_clean['threshold'].to_numpy()
    coverage = df_clean['coverage'].to_numpy()
    accuracy = df_clean[accuracy_col].to_numpy()

    # Maximize coverage * accuracy (simplest elbow method)
    scores = coverage * accuracy
    opt_idx = np.argmax(scores)

    return {
        'threshold': float(thresholds[opt_idx]),
        'coverage': float(coverage[opt_idx]),
        'accuracy': float(accuracy[opt_idx]),
        'score': float(scores[opt_idx]),
        'index': int(opt_idx)
    }


def compute_accuracy_coverage(
    lookup_embeddings: np.ndarray,
    lookup_labels: np.ndarray,
    lookup_superfamily_names: dict,
    test_embeddings: np.ndarray,
    test_labels: np.ndarray,
    test_superfamily_names: dict,
    thresholds: np.ndarray,
) -> pl.DataFrame:
    """Compute accuracy and coverage at different distance thresholds.
    
    Args:
        lookup_embeddings: Lookup set embeddings (database)
        lookup_labels: Lookup set superfamily labels (indices)
        lookup_superfamily_names: Mapping from label idx to CATH code for lookup set
        test_embeddings: Test set embeddings (queries)
        test_labels: Test set superfamily labels (indices)
        test_superfamily_names: Mapping from label idx to CATH code for test set
        thresholds: Array of distance thresholds to evaluate
        
    Returns:
        DataFrame with columns: threshold, coverage, accuracy_C, accuracy_A, accuracy_T, accuracy_H
    """
    logger.info(f"Computing accuracy/coverage: {len(test_embeddings)} test queries vs {len(lookup_embeddings)} lookup samples")

    logger.info("Normalizing embeddings...")
    lookup_embeddings_norm = normalize_numpy(lookup_embeddings)
    test_embeddings_norm = normalize_numpy(test_embeddings)

    # Find nearest neighbor for each test sample
    logger.info("Finding nearest neighbors...")
    similarities, indices = search_numpy(test_embeddings_norm, lookup_embeddings_norm, k=1)

    # Convert similarities to distances (cosine distance = 1 - cosine similarity)
    distances = 1.0 - similarities[:, 0]  # k=1, so take first column
    distances = np.clip(distances, 0.0, 2.0)

    # Get nearest neighbor labels
    nn_indices = indices[:, 0]
    nn_labels = lookup_labels[nn_indices]

    # Get CATH codes for test and nearest neighbors
    test_cath_codes = np.array([
        test_superfamily_names.get(int(label), '')
        for label in test_labels
    ])
    nn_cath_codes = np.array([
        lookup_superfamily_names.get(int(label), '')
        for label in nn_labels
    ])

    matches = {}
    for level in "CATH":
        truth = [extract_cath_levels(code, level) for code in test_cath_codes]
        nearest = [extract_cath_levels(code, level) for code in nn_cath_codes]
        matches[level] = np.equal(truth, nearest)

    rows = []
    for threshold in thresholds:
        within = distances <= threshold
        count = within.sum()
        row = {
            "threshold": float(threshold),
            "coverage": float(count / len(within)) if len(within) else 0.0,
        }
        for level, correct in matches.items():
            # The published curve assigns accuracy 1 at zero coverage.
            row[f"accuracy_{level}"] = float(correct[within].mean()) if count else 1.0
        rows.append(row)

    return pl.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Compute accuracy vs coverage at different distance thresholds.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", type=Path,
                       default=Path("checkpoints/holdouts66.ckpt"),
                       help="Path to model checkpoint")
    parser.add_argument(
        "--embedding_dir",
        type=Path,
        default=Path("data/cath-domain-seqs-S100-prostt5"),
        help="Embedding directory with raw embeddings",
    )
    parser.add_argument("--labels_file", type=Path, default=Path("data/cath-domain-sf-list.txt"),
                       help="CATH domain to superfamily mapping")
    parser.add_argument("--lookup_fasta", type=Path,
                       default=Path("data/clustered-datasets/train_excl_holdouts66.fasta"),
                       help="FASTA file for lookup set (database)")
    parser.add_argument("--test_fasta", type=Path,
                       default=Path("data/clustered-datasets/test.fasta"),
                       help="FASTA file for test set (queries)")
    parser.add_argument("--batch_size", type=int, default=256, help="Batch size for model projection")
    parser.add_argument("--num_workers", type=int, default=0, help="Number of workers for data loading")
    parser.add_argument("--output_dir", type=Path, default=Path(f"outputs/{Path(__file__).parent.name}"),
                       help="Output directory for results")
    parser.add_argument("--threshold_min", type=float, default=0.00, help="Minimum distance threshold")
    parser.add_argument("--threshold_max", type=float, default=0.50, help="Maximum distance threshold")
    parser.add_argument("--threshold_step", type=float, default=0.01, help="Distance threshold step size")
    parser.add_argument("--no_cache", action="store_true", help="Do not cache embeddings in RAM")
    parser.add_argument("--optimal_accuracy", type=str, default='accuracy_H',
                       choices=['accuracy_C', 'accuracy_A', 'accuracy_T', 'accuracy_H'],
                       help="Accuracy level to optimize for (default: accuracy_H)")

    args = parser.parse_args()

    # Resolve paths
    args.checkpoint = args.checkpoint.resolve()
    args.embedding_dir = args.embedding_dir.resolve()
    args.labels_file = args.labels_file.resolve()
    args.lookup_fasta = args.lookup_fasta.resolve()
    args.test_fasta = args.test_fasta.resolve()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Checkpoint: {args.checkpoint}")
    logger.info(f"Lookup set: {args.lookup_fasta}")
    logger.info(f"Test set: {args.test_fasta}")
    logger.info(f"Output directory: {args.output_dir}")

    # Load label mapping
    _, labels_idx_to_sf = load_labels(args.labels_file)

    store = EmbeddingStore.from_dir(args.embedding_dir, require_labels=True)
    lookup_rows, _, _ = store.resolve(load_domain_ids_from_fasta(args.lookup_fasta))
    test_rows, _, _ = store.resolve(load_domain_ids_from_fasta(args.test_fasta))
    if not lookup_rows or not test_rows:
        raise ValueError("No embeddings found for lookup or test set.")
    assert store.labels is not None
    idx_to_sf = store.idx_to_label or labels_idx_to_sf
    device = get_device()
    head = ProjectionHead.load(args.checkpoint, map_location=device)

    def project_rows(rows):
        return project(
            head, store.embeddings, rows, device=device, batch_size=args.batch_size,
            desc=None,
        ).numpy()

    # Generate thresholds
    thresholds = np.arange(args.threshold_min, args.threshold_max + args.threshold_step, args.threshold_step)
    logger.info(f"Evaluating {len(thresholds)} thresholds from {args.threshold_min} to {args.threshold_max}")

    # Compute accuracy and coverage
    logger.info("Computing accuracy and coverage...")
    df_results = compute_accuracy_coverage(
        project_rows(lookup_rows),
        store.labels[lookup_rows],
        idx_to_sf,
        project_rows(test_rows),
        store.labels[test_rows],
        idx_to_sf,
        thresholds,
    )

    # Save results
    output_path = args.output_dir / "accuracy_coverage.tsv"
    df_results.write_csv(output_path, separator='\t')
    logger.info(f"Saved results to {output_path}")
    logger.info(f"\nResults preview:\n{df_results.head(10)}")

    # Find optimal thresholds using product maximization (coverage * accuracy)
    logger.info("\n" + "="*60)
    logger.info("Finding optimal thresholds using product maximization (coverage × accuracy):")
    logger.info("="*60)

    accuracy_levels = ['accuracy_C', 'accuracy_A', 'accuracy_T', 'accuracy_H']
    optimal_results = {}

    for accuracy_col in accuracy_levels:
        try:
            result = find_optimal_threshold(df_results, accuracy_col=accuracy_col)
            optimal_results[accuracy_col] = result

            logger.info(f"{accuracy_col}: threshold={result['threshold']:.4f}, "
                       f"coverage={result['coverage']:.4f} ({result['coverage']*100:.2f}%), "
                       f"accuracy={result['accuracy']:.4f} ({result['accuracy']*100:.2f}%), "
                       f"product={result['score']:.4f}")
        except Exception as e:
            logger.warning(f"{accuracy_col}: Failed - {e}")

    # Save optimal thresholds summary
    summary_path = args.output_dir / "optimal_thresholds.txt"
    with open(summary_path, 'w') as f:
        f.write("Optimal Distance Thresholds (product maximization: coverage × accuracy)\n")
        f.write("="*60 + "\n\n")

        for accuracy_col in accuracy_levels:
            if accuracy_col in optimal_results:
                result = optimal_results[accuracy_col]
                f.write(f"{accuracy_col}:\n")
                f.write("-" * 40 + "\n")
                f.write(f"  threshold = {result['threshold']:.4f}\n")
                f.write(f"  coverage  = {result['coverage']:.4f} ({result['coverage']*100:.2f}%)\n")
                f.write(f"  accuracy  = {result['accuracy']:.4f} ({result['accuracy']*100:.2f}%)\n")
                f.write(f"  product   = {result['score']:.4f}\n")
                f.write("\n")

        # Recommended threshold
        rec_accuracy = args.optimal_accuracy
        if rec_accuracy in optimal_results:
            rec = optimal_results[rec_accuracy]
            f.write(f"Recommended threshold ({rec_accuracy}):\n")
            f.write("-" * 40 + "\n")
            f.write(f"threshold = {rec['threshold']:.4f}\n")
            f.write(f"coverage  = {rec['coverage']:.4f} ({rec['coverage']*100:.2f}%)\n")
            f.write(f"accuracy  = {rec['accuracy']:.4f} ({rec['accuracy']*100:.2f}%)\n")
            f.write(f"product   = {rec['score']:.4f}\n")

    logger.info(f"\nSaved optimal thresholds summary to {summary_path}")

    # Print recommended threshold
    rec_accuracy = args.optimal_accuracy
    logger.info("\n" + "="*60)
    logger.info(f"RECOMMENDED THRESHOLD ({rec_accuracy}):")
    logger.info("="*60)

    if rec_accuracy in optimal_results:
        rec = optimal_results[rec_accuracy]
        logger.info(f"Threshold: {rec['threshold']:.4f}")
        logger.info(f"Coverage: {rec['coverage']:.4f} ({rec['coverage']*100:.2f}%)")
        logger.info(f"Accuracy: {rec['accuracy']:.4f} ({rec['accuracy']*100:.2f}%)")
        logger.info(f"Product: {rec['score']:.4f}")
    else:
        logger.warning(f"Could not compute recommendation for {rec_accuracy}")

    logger.info("\nDone!")


if __name__ == "__main__":
    main()

