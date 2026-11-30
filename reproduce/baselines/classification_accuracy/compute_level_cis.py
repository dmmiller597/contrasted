#!/usr/bin/env python
"""Compute confidence intervals for classification accuracy at each CATH level."""
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats


def wilson_ci(successes: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score confidence interval for a proportion.
    
    Preferred over Wald interval (normal approx) as it works well even 
    for extreme proportions or small samples.
    """
    if n == 0:
        return np.nan, np.nan

    p = successes / n
    z = stats.norm.ppf(1 - (1 - confidence) / 2)

    denominator = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denominator
    spread = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denominator

    return max(0, center - spread), min(1, center + spread)


def bootstrap_ci(
    data: np.ndarray,
    statistic_fn,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Bootstrap confidence interval for any statistic.
    
    Args:
        data: Array of data points
        statistic_fn: Function to compute statistic from data
        n_bootstrap: Number of bootstrap samples
        confidence: Confidence level
        seed: Random seed for reproducibility
    """
    if len(data) < 2:
        return np.nan, np.nan

    rng = np.random.RandomState(seed)
    bootstrap_stats = []

    for _ in range(n_bootstrap):
        idx = rng.choice(len(data), size=len(data), replace=True)
        bootstrap_stats.append(statistic_fn(data[idx]))

    alpha = 1 - confidence
    return (
        float(np.percentile(bootstrap_stats, 100 * alpha / 2)),
        float(np.percentile(bootstrap_stats, 100 * (1 - alpha / 2)))
    )


def compute_balanced_accuracy_with_ci(
    true_labels: np.ndarray,
    pred_labels: np.ndarray,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute balanced accuracy (macro recall) with bootstrap CI.
    
    Returns:
        (balanced_accuracy, ci_low, ci_high)
    """
    if len(true_labels) == 0:
        return np.nan, np.nan, np.nan

    # Compute balanced accuracy
    unique_classes = np.unique(true_labels)
    per_class_recall = []

    for cls in unique_classes:
        mask = true_labels == cls
        if mask.sum() > 0:
            recall = (pred_labels[mask] == cls).sum() / mask.sum()
            per_class_recall.append(recall)

    balanced_acc = np.mean(per_class_recall) if per_class_recall else 0.0

    # Bootstrap CI
    def balanced_acc_statistic(indices):
        true_boot = true_labels[indices]
        pred_boot = pred_labels[indices]
        unique = np.unique(true_boot)
        recalls = []
        for cls in unique:
            mask = true_boot == cls
            if mask.sum() > 0:
                recalls.append((pred_boot[mask] == cls).sum() / mask.sum())
        return np.mean(recalls) if recalls else 0.0

    indices = np.arange(len(true_labels))
    ci_low, ci_high = bootstrap_ci(indices, balanced_acc_statistic, n_bootstrap, confidence, seed)

    return float(balanced_acc), ci_low, ci_high


def extract_cath_level(code: str, level: str) -> str:
    """Extract CATH hierarchy level from code."""
    if not code or '.' not in str(code):
        return ''
    parts = str(code).split('.')
    if level == 'C':
        return parts[0] if len(parts) > 0 else ''
    elif level == 'A':
        return '.'.join(parts[:2]) if len(parts) > 1 else ''
    elif level == 'T':
        return '.'.join(parts[:3]) if len(parts) > 2 else ''
    elif level == 'H':
        return code
    return ''


def extract_domain_id_from_header(header: str) -> str:
    """Extract domain ID from FASTA header."""
    header = header.lstrip('>').split()[0]
    if '|' in header:
        domain_part = header.split('|')[-1]
        if '/' in domain_part:
            return domain_part.split('/')[0]
        elif '_' in domain_part:
            parts = domain_part.split('_')
            for i, part in enumerate(parts):
                if '-' in part and part.replace('-', '').replace(' ', '').isdigit():
                    return '_'.join(parts[:i]) if i > 0 else parts[0]
            return parts[0]
        return domain_part
    return header


def strip_position_from_id(domain_id: str) -> str:
    """Strip position range from domain ID for matching."""
    if '_' in domain_id:
        parts = domain_id.split('_')
        if len(parts) >= 2 and '-' in parts[-1] and parts[-1].replace('-', '').isdigit():
            return parts[0]
    return domain_id


def load_bucket_domain_ids(bucket_fasta: Path) -> set[str]:
    """Load domain IDs from a sequence similarity bucket FASTA file."""
    domain_ids = set()
    with open(bucket_fasta) as f:
        for line in f:
            if line.startswith('>'):
                domain_id = extract_domain_id_from_header(line.strip())
                domain_ids.add(domain_id)
                domain_ids.add(domain_id)
    return domain_ids


def compute_cath_level_cis(
    df: pl.DataFrame,
    confidence: float = 0.95,
    filter_no_hits: bool = False,
) -> dict:
    """Compute accuracy with CI for each CATH level from DataFrame.
    
    Args:
        df: DataFrame with true_sf and predicted_sf columns
        confidence: Confidence level for Wilson CI (default 0.95)
        filter_no_hits: If True, exclude no_hit/unknown from denominator.
                        If False (default), count no_hit as incorrect.
    """
    if filter_no_hits:
        # Only compute accuracy on queries that got predictions
        df_valid = df.filter(
            (pl.col('predicted_sf') != 'no_hit') &
            (pl.col('predicted_sf') != 'unknown')
        )
    else:
        # Count all queries - no_hit counts as incorrect
        df_valid = df

    n = len(df_valid)

    results = {'n_predictions': n}

    if n == 0:
        for level in ['C', 'A', 'T', 'H']:
            results[f'accuracy_{level}'] = np.nan
            results[f'accuracy_{level}_ci_low'] = np.nan
            results[f'accuracy_{level}_ci_high'] = np.nan
        return results

    for level in ['C', 'A', 'T', 'H']:
        true_levels = df_valid['true_sf'].map_elements(
            lambda x: extract_cath_level(x, level), return_dtype=pl.Utf8
        )
        pred_levels = df_valid['predicted_sf'].map_elements(
            lambda x: extract_cath_level(x, level), return_dtype=pl.Utf8
        )

        # Count correct predictions (no_hit/unknown will never match a real CATH code)
        correct = ((true_levels == pred_levels) & (true_levels != '')).sum()
        accuracy = correct / n if n > 0 else 0.0
        ci_low, ci_high = wilson_ci(correct, n, confidence)

        results[f'accuracy_{level}'] = accuracy
        results[f'accuracy_{level}_ci_low'] = ci_low
        results[f'accuracy_{level}_ci_high'] = ci_high

    return results


def compute_cath_level_cis_from_file(
    results_file: Path,
    confidence: float = 0.95,
    filter_no_hits: bool = False,
) -> dict:
    """Compute accuracy with CI for each CATH level from results file."""
    df = pl.read_csv(results_file, separator='\t')
    return compute_cath_level_cis(df, confidence, filter_no_hits)


def compute_stratified_cis(
    results_file: Path,
    buckets_dir: Path,
    confidence: float = 0.95,
    filter_no_hits: bool = False,
) -> list[dict]:
    """Compute CIs stratified by sequence similarity buckets.
    
    Args:
        filter_no_hits: If True, exclude no_hit from denominator (precision-like).
                        If False (default), count no_hit as incorrect (fair comparison).
    """
    df = pl.read_csv(results_file, separator='\t')

    # Only filter if explicitly requested
    if filter_no_hits:
        df = df.filter(
            (pl.col('predicted_sf') != 'no_hit') &
            (pl.col('predicted_sf') != 'unknown')
        )

    results = []
    bucket_files = sorted(buckets_dir.glob('s*.fasta'), key=lambda x: int(x.stem[1:]))

    for bucket_file in bucket_files:
        bucket_name = bucket_file.stem
        bucket_ids = load_bucket_domain_ids(bucket_file)

        # Match query_ids to bucket (handle position ranges in query_id)
        def matches_bucket(query_id: str) -> bool:
            # Try exact match
            if query_id in bucket_ids:
                return True
            # Try stripped version (for IDs with position ranges)
            stripped = strip_position_from_id(query_id)
            return stripped in bucket_ids

        mask = df['query_id'].map_elements(matches_bucket, return_dtype=pl.Boolean)
        df_bucket = df.filter(mask)

        if len(df_bucket) == 0:
            continue

        bucket_result = compute_cath_level_cis(df_bucket, confidence, filter_no_hits)
        bucket_result['bucket'] = bucket_name
        bucket_result['seq_sim_threshold'] = int(bucket_name[1:])
        results.append(bucket_result)

    return results


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Compute CIs for classification accuracy")
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("outputs/classification_accuracy"),
        help="Directory with *_results.tsv files",
    )
    parser.add_argument(
        "--buckets_dir",
        type=Path,
        default=Path("data/clustered-datasets/test"),
        help="Directory with sequence similarity bucket FASTAs",
    )
    parser.add_argument(
        "--stratified",
        action="store_true",
        help="Also compute CIs stratified by sequence similarity",
    )
    args = parser.parse_args()

    output_dir = args.output_dir
    buckets_dir = args.buckets_dir

    # All result files to process
    result_files = [
        ('Contrasted', 'contrasted_results.tsv'),
        ('ProstT5_Baseline', 'prostt5_baseline_results.tsv'),
        ('ProtT5_Baseline', 'prott5_baseline_results.tsv'),
        ('ProtTucker', 'prottucker_results.tsv'),
        ('MMseqs2', 'mmseqs2_results.tsv'),
        # Structure methods (S40 test set)
        ('Foldseek_S40', 'foldseek_results_s40.tsv'),
        ('Contrasted_S40', 'contrasted_results_s40.tsv'),
        ('Foldclass_S40', 'foldclass_results_s40.tsv'),
        ('Progres_S40', 'progres_results_s40.tsv'),
        # S20 test set
        ('Foldseek_S20', 'foldseek_results_s20.tsv'),
        ('Contrasted_S20', 'contrasted_results_s20.tsv'),
        ('Foldclass_S20', 'foldclass_results_s20.tsv'),
        ('Progres_S20', 'progres_results_s20.tsv'),
    ]

    # Methods that have stratified results (sequence-based on full test set)
    stratified_methods = [
        ('Contrasted', 'contrasted_results.tsv'),
        ('ProstT5_Baseline', 'prostt5_baseline_results.tsv'),
        ('ProtT5_Baseline', 'prott5_baseline_results.tsv'),
        ('ProtTucker', 'prottucker_results.tsv'),
        ('MMseqs2', 'mmseqs2_results.tsv'),
    ]

    # =====================================================================
    # Overall CIs
    # =====================================================================
    rows = []
    for method_name, filename in result_files:
        filepath = output_dir / filename
        if not filepath.exists():
            print(f"Skipping {method_name}: {filepath} not found")
            continue

        result = compute_cath_level_cis_from_file(filepath)
        result['method'] = method_name
        rows.append(result)

        # Print summary
        print(f"\n{method_name} (n={result['n_predictions']}):")
        for level in ['C', 'A', 'T', 'H']:
            acc = result[f'accuracy_{level}']
            low = result[f'accuracy_{level}_ci_low']
            high = result[f'accuracy_{level}_ci_high']
            print(f"  {level}: {acc:.4f} [{low:.4f}, {high:.4f}]")

    # Save to TSV
    df_summary = pl.DataFrame(rows)
    if df_summary.is_empty():
        print("\nNo result files found. Nothing to save.")
    else:
        # Reorder columns for readability
        col_order = ['method', 'n_predictions']
        for level in ['C', 'A', 'T', 'H']:
            col_order.extend([f'accuracy_{level}', f'accuracy_{level}_ci_low', f'accuracy_{level}_ci_high'])
        df_summary = df_summary.select(col_order)

        output_path = output_dir / 'summary_with_level_cis.tsv'
        df_summary.write_csv(output_path, separator='\t')
        print(f"\nSaved to {output_path}")

    # =====================================================================
    # Stratified CIs (by sequence similarity bucket)
    # =====================================================================
    if args.stratified and buckets_dir.exists():
        print("\n" + "=" * 70)
        print("Computing stratified CIs by sequence similarity...")
        print("=" * 70)

        all_stratified = []
        for method_name, filename in stratified_methods:
            filepath = output_dir / filename
            if not filepath.exists():
                continue

            print(f"\n{method_name}:")
            stratified_results = compute_stratified_cis(filepath, buckets_dir)

            for result in stratified_results:
                result['method'] = method_name
                all_stratified.append(result)

                bucket = result['bucket']
                n = result['n_predictions']
                acc_H = result['accuracy_H']
                ci_low = result['accuracy_H_ci_low']
                ci_high = result['accuracy_H_ci_high']
                print(f"  {bucket}: {acc_H:.4f} [{ci_low:.4f}, {ci_high:.4f}] (n={n})")

        if all_stratified:
            df_stratified = pl.DataFrame(all_stratified)

            # Reorder columns
            col_order = ['method', 'bucket', 'seq_sim_threshold', 'n_predictions']
            for level in ['C', 'A', 'T', 'H']:
                col_order.extend([f'accuracy_{level}', f'accuracy_{level}_ci_low', f'accuracy_{level}_ci_high'])
            df_stratified = df_stratified.select(col_order)

            stratified_path = output_dir / 'summary_by_seqsim_with_cis.tsv'
            df_stratified.write_csv(stratified_path, separator='\t')
            print(f"\nSaved stratified results to {stratified_path}")


if __name__ == '__main__':
    main()
