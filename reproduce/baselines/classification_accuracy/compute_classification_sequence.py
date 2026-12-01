#!/usr/bin/env python
"""Benchmark sequence-based classification methods.

Compares sequence-based methods for CATH superfamily classification:
1. ProstT5 baseline (raw embeddings k-NN without contrastive training)
2. Contrasted model (projected embeddings k-NN with contrastive training)
3. ProtT5 baseline (raw ProtT5 embeddings k-NN, using v4.3 embeddings with domain mapping)
4. ProtTucker (ProtT5 embeddings projected through ProtTucker model)
5. MMseqs2 sequence search

Outputs metrics in same format as structure benchmarks for unified plotting.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

# Add project root to path
project_root = Path(__file__).resolve().parents[3]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from reproduce.baselines.classification_accuracy.shared import (
    compute_classification_metrics,
    extract_domain_id_from_header,
    load_labels_dict,
)
from reproduce.baselines.classification_accuracy._methods import (
    create_method_registry,
    run_embedding_method,
)
from reproduce.baselines.classification_accuracy._methods.embedding_knn import strip_position_from_id

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


"""
Common utilities live in analysis.baselines.classification_accuracy._methods.
"""


# =============================================================================
# Metrics Computation
# =============================================================================

def load_seq_similarity_buckets(test_dir: Path) -> dict[str, set]:
    """Load domain IDs from sequence similarity bucket FASTA files."""
    buckets = {}
    for fasta_file in sorted(test_dir.glob("s*.fasta")):
        bucket_name = fasta_file.stem
        domain_ids = set()
        with open(fasta_file) as f:
            for line in f:
                if line.startswith('>'):
                    domain_ids.add(extract_domain_id_from_header(line.strip()))
        buckets[bucket_name] = domain_ids
        logger.debug(f"Loaded {len(domain_ids)} domains from {bucket_name}")
    return buckets


def compute_stratified_metrics(
    df_results: pl.DataFrame,
    method: str,
    buckets: dict[str, set],
    id_to_sf: dict[str, str],
) -> pl.DataFrame | None:
    """Compute classification metrics stratified by sequence similarity buckets."""
    if df_results is None or len(df_results) == 0:
        return None

    results = []
    sorted_buckets = sorted(buckets.keys(), key=lambda x: int(x[1:]))

    # Build reverse mapping: domain_id (no position) -> query_ids
    domain_id_to_query_ids = {}
    for query_id in df_results['query_id'].unique().to_list():
        domain_id = strip_position_from_id(query_id)
        domain_id_to_query_ids.setdefault(domain_id, []).append(query_id)

    for bucket_name in sorted_buckets:
        bucket_ids = buckets[bucket_name]

        # Find matching query_ids
        matching_query_ids = []
        for bucket_domain_id in bucket_ids:
            if bucket_domain_id in domain_id_to_query_ids:
                matching_query_ids.extend(domain_id_to_query_ids[bucket_domain_id])

        if not matching_query_ids:
            continue

        df_bucket = df_results.filter(pl.col('query_id').is_in(matching_query_ids))
        if len(df_bucket) == 0:
            continue

        n_total_in_bucket = sum(
            1 for qid in bucket_ids
            if id_to_sf.get(qid, '')
        )

        metrics = compute_classification_metrics(df_bucket, method, n_total_in_bucket)
        if metrics is not None:
            metrics = metrics.with_columns([
                pl.lit(bucket_name).alias('bucket'),
                pl.lit(int(bucket_name[1:])).alias('seq_sim_threshold'),
            ])
            results.append(metrics)

    return pl.concat(results) if results else None


def add_overall_accuracy_ci(metrics_df: pl.DataFrame) -> pl.DataFrame:
    """Add overall accuracy (misses count as incorrect) and 95% CI columns."""
    if metrics_df is None or len(metrics_df) == 0:
        return metrics_df

    z = 1.959963984540054  # 95% CI

    def wilson_ci(successes: float, n: float) -> tuple[float, float]:
        if n <= 0:
            return 0.0, 0.0
        phat = successes / n
        denom = 1 + (z**2) / n
        center = (phat + (z**2) / (2 * n)) / denom
        margin = (z * ((phat * (1 - phat) + (z**2) / (4 * n)) / n) ** 0.5) / denom
        return max(0.0, center - margin), min(1.0, center + margin)

    def overall_accuracy(row: dict) -> float:
        accuracy = float(row.get("accuracy", 0.0))
        coverage = float(row.get("coverage", 0.0))
        return accuracy * coverage

    def ci_low(row: dict) -> float:
        n_predictions = float(row.get("n_queries", 0.0))
        n_total = float(row.get("n_total_queries", 0.0))
        accuracy = float(row.get("accuracy", 0.0))
        successes = round(accuracy * n_predictions)
        return wilson_ci(successes, n_total)[0]

    def ci_high(row: dict) -> float:
        n_predictions = float(row.get("n_queries", 0.0))
        n_total = float(row.get("n_total_queries", 0.0))
        accuracy = float(row.get("accuracy", 0.0))
        successes = round(accuracy * n_predictions)
        return wilson_ci(successes, n_total)[1]

    return metrics_df.with_columns(
        [
            pl.struct(pl.all()).map_elements(overall_accuracy).alias("overall_accuracy"),
            pl.struct(pl.all()).map_elements(ci_low).alias("overall_accuracy_ci_low"),
            pl.struct(pl.all()).map_elements(ci_high).alias("overall_accuracy_ci_high"),
        ]
    )


"""Embedding method implementations live in _methods."""

def process_benchmark_results(
    df: pl.DataFrame,
    method_name: str,
    runtime: float,
    n_queries: int,
    output_dir: Path,
    output_file: str,
    dataset: str,
    buckets: dict[str, set],
    id_to_sf: dict[str, str],
) -> tuple[pl.DataFrame | None, pl.DataFrame | None]:
    """Process and save benchmark results."""
    if df is None or len(df) == 0:
        return None, None

    # Save raw results
    df.write_csv(output_dir / output_file, separator='\t')

    # Compute metrics
    metrics = compute_classification_metrics(df, method_name, n_queries, runtime)
    if metrics is not None:
        metrics = metrics.with_columns([pl.lit(dataset).alias('dataset')])

    # Compute stratified metrics
    stratified = None
    if buckets:
        stratified = compute_stratified_metrics(df, method_name, buckets, id_to_sf)
        if stratified is not None:
            stratified = stratified.with_columns([pl.lit(dataset).alias('dataset')])

    return metrics, stratified


# =============================================================================
# Main
# =============================================================================

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Benchmark sequence-based classification methods",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Data paths
    parser.add_argument("--query_fasta", type=Path,
                        default=Path("data/S35_random_split_c123/test.fasta"),
                        help="Query FASTA file (test set)")
    parser.add_argument("--lookup_fasta", type=Path,
                        default=Path("data/S35_random_split_c123/train.fasta"),
                        help="Lookup FASTA file (training set)")
    parser.add_argument(
        "--embedding_dir",
        type=Path,
        default=Path("data/cath-domain-seqs-S100-prostt5"),
        help="Embedding directory with ProstT5 embeddings",
    )
    parser.add_argument(
        "--prott5_embedding_dir",
        type=Path,
        default=Path("data/cath-domain-seqs-S100-prott5"),
        help="Embedding directory with ProtT5 embeddings (for ProtT5 baseline and ProtTucker)",
    )
    parser.add_argument("--tucker_checkpoint", type=Path,
                        default=Path("data/tucker/ProtTucker_ProtT5.pt"),
                        help="Path to ProtTucker model checkpoint")
    parser.add_argument(
        "--labels_file",
        type=Path,
        # Default matches local dataset layout for CATH assignments.
        default=Path("data/cath-sequence-data/cath-domain-assignments"),
        help="CATH superfamily labels file",
    )
    parser.add_argument("--model_path", type=Path,
                        default=Path("checkpoints/s35-c123-proxy.ckpt"),
                        help="Path to trained Contrasted model checkpoint")
    parser.add_argument(
        "--center_contrastive_model_path",
        type=Path,
        default=Path(
            "checkpoints/center_contrastive_robin/"
            "scale_32_margin_0.3_lambda_0.5/epoch=23-step=2568.ckpt"
        ),
        help="Path to center-contrastive model checkpoint",
    )
    parser.add_argument("--output_dir", type=Path,
                        default=Path("outputs/classification_accuracy/S35_c123"),
                        help="Output directory")
    parser.add_argument("--test_buckets_dir", type=Path,
                        default=Path("data/S35_random_split_c123/test"),
                        help="Directory containing sequence similarity bucket FASTAs")

    # Method selection
    parser.add_argument("--skip_prostt5", action="store_true", help="Skip ProstT5 baseline")
    parser.add_argument("--skip_prott5_baseline", action="store_true", help="Skip ProtT5 baseline")
    parser.add_argument("--skip_prottucker", action="store_true", help="Skip ProtTucker")
    parser.add_argument("--skip_mmseqs2", action="store_true", help="Skip MMseqs2")
    parser.add_argument("--skip_contrasted", action="store_true", help="Skip Contrasted")
    parser.add_argument(
        "--skip_center_contrastive",
        action="store_true",
        help="Skip center-contrastive model",
    )

    # Parameters
    parser.add_argument("--k", type=int, default=1, help="Number of neighbors")
    parser.add_argument("--prostt5_distance_cutoff", type=float, default=2.0)
    parser.add_argument("--prott5_distance_cutoff", type=float, default=2.0)
    parser.add_argument("--prottucker_distance_cutoff", type=float, default=1.0)
    parser.add_argument("--contrasted_distance_cutoff", type=float, default=1.0)
    parser.add_argument("--mmseqs2_sensitivity", type=float, default=7.5)
    parser.add_argument("--mmseqs2_min_seq_id", type=float, default=0.0)
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--dataset", type=str, default="S35")

    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Load common data
    id_to_sf = load_labels_dict(args.labels_file)
    buckets = load_seq_similarity_buckets(args.test_buckets_dir) if args.test_buckets_dir.exists() else {}
    if buckets:
        logger.info(f"Loaded {len(buckets)} sequence similarity buckets: {sorted(buckets.keys(), key=lambda x: int(x[1:]))}")

    all_results = []
    all_stratified = []

    # Method registry
    methods = create_method_registry()

    # Run each method
    for method_key, method_config in methods.items():
        # Check skip flag
        if getattr(args, method_config.skip_flag, False):
            continue

        # Run benchmark
        if method_config.embedding_key is not None:
            df, runtime, n_queries = run_embedding_method(method_config, args)
        elif method_config.runner is not None:
            df, runtime, n_queries = method_config.runner(
                args.query_fasta,
                args.lookup_fasta,
                args.labels_file,
                sensitivity=args.mmseqs2_sensitivity,
                min_seq_id=args.mmseqs2_min_seq_id,
                k=args.k,
            )
        else:
            continue

        # Process results
        metrics, stratified = process_benchmark_results(
            df, method_config.name, runtime, n_queries,
            args.output_dir, method_config.output_file, args.dataset,
            buckets, id_to_sf,
        )

        if metrics is not None:
            all_results.append(add_overall_accuracy_ci(metrics))
        if stratified is not None:
            all_stratified.append(stratified)

    # Save summary
    if all_results:
        df_summary = pl.concat(all_results)
        summary_file = args.output_dir / "summary_sequence.tsv"
        df_summary.write_csv(summary_file, separator='\t')

        logger.info("\n" + "=" * 70)
        logger.info("Sequence Classification Benchmark Summary")
        logger.info("=" * 70)
        logger.info(f"\n{df_summary}")
        logger.info(f"\nResults saved to: {summary_file}")
    else:
        logger.warning("No results to save")

    # Save stratified results
    if all_stratified:
        df_stratified = pl.concat(all_stratified)
        stratified_file = args.output_dir / "summary_by_seqsim.tsv"
        df_stratified.write_csv(stratified_file, separator='\t')

        logger.info("\n" + "=" * 70)
        logger.info("Stratified Results by Sequence Similarity")
        logger.info("=" * 70)

        for method in df_stratified['method'].unique().to_list():
            method_df = df_stratified.filter(pl.col('method') == method)
            logger.info(f"\n{method}:")
            logger.info(f"{method_df.select(['bucket', 'accuracy', 'n_queries', 'n_total_queries'])}")

        logger.info(f"\nStratified results saved to: {stratified_file}")


if __name__ == "__main__":
    main()
