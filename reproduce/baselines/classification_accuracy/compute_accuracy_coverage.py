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
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import polars as pl

# Add project root to path for imports
project_root = Path(__file__).resolve().parents[3]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import torch

from analysis.lib._utils import (
    extract_cath_levels,
    get_device,
    load_contrasted_model,
    load_labels,
    load_pt_embeddings,
)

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
    # FAISS returns cosine similarities for IndexFlatIP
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

    # Extract hierarchy levels
    test_levels_C = np.array([extract_cath_levels(code, 'C') for code in test_cath_codes])
    test_levels_A = np.array([extract_cath_levels(code, 'A') for code in test_cath_codes])
    test_levels_T = np.array([extract_cath_levels(code, 'T') for code in test_cath_codes])
    test_levels_H = np.array([extract_cath_levels(code, 'H') for code in test_cath_codes])

    nn_levels_C = np.array([extract_cath_levels(code, 'C') for code in nn_cath_codes])
    nn_levels_A = np.array([extract_cath_levels(code, 'A') for code in nn_cath_codes])
    nn_levels_T = np.array([extract_cath_levels(code, 'T') for code in nn_cath_codes])
    nn_levels_H = np.array([extract_cath_levels(code, 'H') for code in nn_cath_codes])

    # Check matches at each level
    matches_C = test_levels_C == nn_levels_C
    matches_A = test_levels_A == nn_levels_A
    matches_T = test_levels_T == nn_levels_T
    matches_H = test_levels_H == nn_levels_H

    # Compute metrics for each threshold
    rows = []
    n_test = len(test_embeddings)

    for threshold in thresholds:
        # Coverage: fraction of test samples with nearest neighbor within threshold
        within_threshold = distances <= threshold
        coverage = float(within_threshold.sum() / n_test) if n_test > 0 else 0.0

        # Accuracy: of samples within threshold, what fraction have correct classification
        n_within = within_threshold.sum()
        if n_within > 0:
            acc_C = float((within_threshold & matches_C).sum() / n_within)
            acc_A = float((within_threshold & matches_A).sum() / n_within)
            acc_T = float((within_threshold & matches_T).sum() / n_within)
            acc_H = float((within_threshold & matches_H).sum() / n_within)
        else:
            # When coverage is 0, accuracy defaults to 100% (perfect when no predictions)
            acc_C = acc_A = acc_T = acc_H = 1.0

        rows.append({
            'threshold': float(threshold),
            'coverage': coverage,
            'accuracy_C': acc_C,
            'accuracy_A': acc_A,
            'accuracy_T': acc_T,
            'accuracy_H': acc_H,
        })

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

    # Load raw embeddings from .pt file (filtered by FASTA)
    logger.info("Loading lookup embeddings...")
    lookup_embeddings, lookup_labels, _, lookup_idx_to_sf = load_pt_embeddings(
        args.embedding_dir,
        args.lookup_fasta,
    )
    logger.info("Loading test embeddings...")
    test_embeddings, test_labels, _, test_idx_to_sf = load_pt_embeddings(
        args.embedding_dir,
        args.test_fasta,
    )

    if lookup_embeddings.size == 0 or test_embeddings.size == 0:
        raise ValueError("No embeddings found for lookup or test set.")

    idx_to_sf = lookup_idx_to_sf or test_idx_to_sf or labels_idx_to_sf

    # Load model with PyTorch 2.6+ compatibility
    logger.info("Loading model...")
    device = get_device()
    model = load_contrasted_model(args.checkpoint, device)

    def project_array(embeddings: np.ndarray) -> np.ndarray:
        projected_list = []
        for start in range(0, len(embeddings), args.batch_size):
            batch = (
                torch.from_numpy(embeddings[start : start + args.batch_size])
                .float()
                .to(device)
            )
            with torch.no_grad():
                projected = model(batch).cpu().numpy()
            projected_list.append(projected)
        return np.vstack(projected_list).astype(np.float32)

    logger.info("Projecting embeddings...")
    lookup_result = SimpleNamespace(
        embeddings=project_array(lookup_embeddings),
        labels=lookup_labels,
        superfamily_names=idx_to_sf,
    )
    test_result = SimpleNamespace(
        embeddings=project_array(test_embeddings),
        labels=test_labels,
        superfamily_names=idx_to_sf,
    )

    # Generate thresholds
    thresholds = np.arange(args.threshold_min, args.threshold_max + args.threshold_step, args.threshold_step)
    logger.info(f"Evaluating {len(thresholds)} thresholds from {args.threshold_min} to {args.threshold_max}")

    # Compute accuracy and coverage
    logger.info("Computing accuracy and coverage...")
    df_results = compute_accuracy_coverage(
        lookup_result.embeddings,
        lookup_result.labels,
        lookup_result.superfamily_names,
        test_result.embeddings,
        test_result.labels,
        test_result.superfamily_names,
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

