#!/usr/bin/env python
"""Benchmark Foldseek vs Foldclass vs Contrasted model for protein structure classification.

This script runs Foldseek Foldclass and Contrasted model evaluations using query vs reference
splits, computes classification metrics, and saves results for visualization.
"""
from __future__ import annotations

import argparse
import logging
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl
import torch
from tqdm import tqdm

# Add project root to path
project_root = Path(__file__).resolve().parents[3]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from analysis.lib._utils import (
    compute_classification_metrics,
    extract_domain_id_from_pdb_name,
    get_device,
    load_contrasted_model,
    load_labels_dict,
)

from contrasted.search import VectorIndex
from contrasted.utils import load_labels
from analysis.lib._utils import load_pt_embeddings

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_domain_ids(list_file: Path):
    """Load domain IDs from list file."""
    ids = []
    with open(list_file) as f:
        for line in f:
            domain_id = line.strip()
            if domain_id:
                ids.append(domain_id)
    return ids


def prepare_pdb_subsets(
    dataset_name: str,
    pdb_tgz: Path,
    query_list: Path,
    lookup_list: Path,
    work_root: Path,
) -> tuple[Path, Path]:
    """Prepare shared PDB directories for query and lookup sets.
    
    Extracts PDB files from tar.gz once and creates query/lookup subsets.
    Both Foldseek and Foldclass can reuse these directories.
    
    Args:
        dataset_name: Dataset name (e.g., 'S20', 'S40')
        pdb_tgz: Path to PDB tar.gz archive
        query_list: Path to query domain IDs list
        lookup_list: Path to lookup domain IDs list
        work_root: Root directory for work files
        
    Returns:
        Tuple of (query_pdb_dir, lookup_pdb_dir) paths
    """
    logger.info("="*70)
    logger.info("Preparing Shared PDB Directories")
    logger.info("="*70)

    work_dir = work_root / dataset_name.lower()
    extracted_dir = work_dir / "dompdb"
    query_pdb_dir = work_dir / "query_pdbs"
    lookup_pdb_dir = work_dir / "lookup_pdbs"

    # Load domain IDs
    query_ids = set(load_domain_ids(query_list))
    lookup_ids = set(load_domain_ids(lookup_list))

    # Extract PDB files if not already extracted
    if not extracted_dir.exists() or len(list(extracted_dir.glob("*"))) == 0:
        logger.info(f"Extracting PDB files from {pdb_tgz}...")
        extracted_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(pdb_tgz, 'r:gz') as tar:
            tar.extractall(extracted_dir)
        logger.info(f"Extracted PDB files to {extracted_dir}")
    else:
        logger.info(f"Reusing existing extracted PDB files in {extracted_dir}")

    # Find all PDB files in extracted directory
    dompdb_dir = extracted_dir / "dompdb"
    if not dompdb_dir.exists():
        # Try alternative structure - PDBs might be directly in extracted_dir
        all_pdbs = list(extracted_dir.rglob("*"))
        all_pdbs = [f for f in all_pdbs if f.is_file() and not f.name.startswith('.')]
    else:
        all_pdbs = list(dompdb_dir.glob("*"))
        all_pdbs = [f for f in all_pdbs if f.is_file()]

    logger.info(f"Found {len(all_pdbs)} PDB files in archive")

    # Create mapping from domain ID to PDB file (case-sensitive)
    domain_to_pdb = {}
    for pdb_file in all_pdbs:
        domain_id = pdb_file.name
        domain_to_pdb[domain_id] = pdb_file

    logger.info(f"Created domain mapping with {len(domain_to_pdb)} entries")

    # Create query and lookup directories
    query_pdb_dir.mkdir(parents=True, exist_ok=True)
    lookup_pdb_dir.mkdir(parents=True, exist_ok=True)

    # Copy query PDBs (only if not already present)
    query_matched = 0
    query_existing = 0
    for domain_id in query_ids:
        if domain_id in domain_to_pdb:
            dest_file = query_pdb_dir / f"{domain_id}.pdb"
            if not dest_file.exists():
                shutil.copy2(domain_to_pdb[domain_id], dest_file)
                query_matched += 1
            else:
                query_existing += 1

    # Copy lookup PDBs (only if not already present)
    lookup_matched = 0
    lookup_existing = 0
    for domain_id in lookup_ids:
        if domain_id in domain_to_pdb:
            dest_file = lookup_pdb_dir / f"{domain_id}.pdb"
            if not dest_file.exists():
                shutil.copy2(domain_to_pdb[domain_id], dest_file)
                lookup_matched += 1
            else:
                lookup_existing += 1

    logger.info(f"Query PDBs: {query_matched} copied, {query_existing} already existed")
    logger.info(f"Lookup PDBs: {lookup_matched} copied, {lookup_existing} already existed")
    logger.info(f"Query directory: {query_pdb_dir}")
    logger.info(f"Lookup directory: {lookup_pdb_dir}")

    return query_pdb_dir, lookup_pdb_dir


def run_foldseek_benchmark(
    query_list: Path,
    lookup_list: Path,
    query_pdb_dir: Path,
    lookup_pdb_dir: Path,
    labels_file: Path,
    output_dir: Path,
    sensitivity: float = 7.5,
    k: int = 1,
    min_tmscore: float = 0.0,
    max_seqs: int | None = None,
) -> pl.DataFrame:
    """Run Foldseek benchmark with query vs reference.

    Uses pre-prepared PDB directories to avoid redundant extraction.
    ``max_seqs`` controls Foldseek ``--max-seqs`` (prefilter depth);
    classification still uses the top hit by bitscore among returned hits
    (``k`` is retained for backward-compatible defaults when ``max_seqs``
    is omitted).
    """
    start_time = time.time()
    prefilter_max = int(max_seqs) if max_seqs is not None else int(k)
    logger.info("="*70)
    logger.info("Running Foldseek Benchmark")
    logger.info("="*70)
    logger.info(
        f"Foldseek settings: sensitivity={sensitivity}, "
        f"--max-seqs={prefilter_max}, report top hit by bits"
    )

    # Load domain IDs
    query_ids = set(load_domain_ids(query_list))
    lookup_ids = set(load_domain_ids(lookup_list))
    logger.info(f"Query set: {len(query_ids)} domains")
    logger.info(f"Lookup set: {len(lookup_ids)} domains")

    # Load labels (case-sensitive lookup)
    id_to_sf = load_labels_dict(labels_file)
    # Also load index mappings for compatibility
    id_to_sf_idx, idx_to_sf = load_labels(labels_file)
    sf_to_idx = {sf: idx for idx, sf in idx_to_sf.items()}

    # Get PDB files from pre-prepared directories
    query_pdbs = list(query_pdb_dir.glob("*.pdb"))
    lookup_pdbs = list(lookup_pdb_dir.glob("*.pdb"))

    logger.info(f"Query PDBs: {len(query_pdbs)}, Lookup PDBs: {len(lookup_pdbs)}")

    if len(query_pdbs) == 0 or len(lookup_pdbs) == 0:
        logger.warning("Not enough PDB files found. Skipping Foldseek.")
        return None

    # Create temporary directory for Foldseek work
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)

        # Create Foldseek databases
        logger.info("Creating Foldseek databases...")
        query_db = tmp_path / "queryDB"
        lookup_db = tmp_path / "lookupDB"
        results_db = tmp_path / "resultsDB"

        # Create query database
        cmd = ["foldseek", "createdb", str(query_pdb_dir), str(query_db)]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            logger.error(f"Foldseek createdb failed: {result.stderr}")
            return None

        # Create lookup database
        cmd = ["foldseek", "createdb", str(lookup_pdb_dir), str(lookup_db)]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            logger.error(f"Foldseek createdb failed: {result.stderr}")
            return None

        # Run Foldseek search (query vs lookup)
        logger.info(
            f"Running Foldseek search (sensitivity={sensitivity}, "
            f"max-seqs={prefilter_max})..."
        )
        cmd = [
            "foldseek", "search",
            str(query_db),
            str(lookup_db),
            str(results_db),
            str(tmp_path / "tmp"),
            "-s", str(sensitivity),
            "--max-seqs", str(prefilter_max),
            "-a",  # Include alignment information for convertalis
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            logger.error(f"Foldseek search failed: {result.stderr}")
            return None

        # Convert alignments to TSV (include TM-score)
        alignments_file = tmp_path / "alignments.tsv"
        cmd = [
            "foldseek", "convertalis",
            str(query_db),
            str(lookup_db),
            str(results_db),
            str(alignments_file),
            "--format-output", "query,target,fident,alnlen,mismatch,gapopen,qstart,qend,tstart,tend,evalue,bits,qtmscore,ttmscore",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            logger.error(f"Foldseek convertalis failed: {result.stderr}")
            return None

        # Parse Foldseek results
        logger.info("Parsing Foldseek results...")
        results = []
        df_foldseek = None  # Initialize to track total queries

        if alignments_file.exists() and alignments_file.stat().st_size > 0:
            try:
                df_foldseek = pl.read_csv(alignments_file, separator='\t', has_header=False)
                logger.info(f"Loaded {len(df_foldseek)} Foldseek alignment rows")

                # Foldseek TSV columns: query, target, fident, alnlen, mismatch, gapopen, qstart, qend, tstart, tend, evalue, bits, qtmscore, ttmscore
                if len(df_foldseek.columns) >= 12:
                    # Handle both with and without TM-score columns
                    has_tmscore = False
                    if len(df_foldseek.columns) >= 14:
                        # Create mapping dict from old column names to new names
                        old_cols = df_foldseek.columns
                        new_cols = ['query', 'target', 'fident', 'alnlen', 'mismatch', 'gapopen',
                                   'qstart', 'qend', 'tstart', 'tend', 'evalue', 'bits', 'qtmscore', 'ttmscore']
                        rename_dict = {old: new for old, new in zip(old_cols[:14], new_cols)}
                        df_foldseek = df_foldseek.rename(rename_dict)
                        # Check if TM-score columns actually contain valid data (not all zeros/NaN)
                        if df_foldseek['qtmscore'].is_not_null().any() and (df_foldseek['qtmscore'] > 0).any():
                            has_tmscore = True
                    else:
                        # Create mapping dict for columns without TM-score
                        old_cols = df_foldseek.columns
                        new_cols = ['query', 'target', 'fident', 'alnlen', 'mismatch', 'gapopen',
                                   'qstart', 'qend', 'tstart', 'tend', 'evalue', 'bits']
                        rename_dict = {old: new for old, new in zip(old_cols[:12], new_cols)}
                        df_foldseek = df_foldseek.rename(rename_dict)
                        df_foldseek = df_foldseek.with_columns([
                            pl.lit(0.0).alias('qtmscore'),
                            pl.lit(0.0).alias('ttmscore')
                        ])

                    # Warn if TM-score filtering requested but not available
                    if min_tmscore > 0.0 and not has_tmscore:
                        logger.warning(f"TM-score not available in Foldseek output, but min_tmscore={min_tmscore} requested.")
                        logger.warning("Skipping TM-score filtering. Consider using --min_tmscore 0.0 or ensuring Foldseek version supports TM-score output.")

                    # Group by query to get top hit
                    sample_queries = []
                    for query_name in df_foldseek['query'].unique().to_list():
                        group = df_foldseek.filter(pl.col('query') == query_name)
                        if len(group) == 0:
                            continue
                        top_hit_df = group.sort('bits', descending=True).head(1)
                        if len(top_hit_df) == 0:
                            continue
                        top_hit_dicts = top_hit_df.to_dicts()
                        if not top_hit_dicts or len(top_hit_dicts) == 0:
                            continue
                        top_hit = top_hit_dicts[0]

                        # Get TM-score (use max of query and target TM-score) if available
                        tmscore = 0.0
                        if has_tmscore:
                            qtmscore_val = top_hit.get('qtmscore', 0.0)
                            ttmscore_val = top_hit.get('ttmscore', 0.0)
                            if qtmscore_val is not None and ttmscore_val is not None:
                                tmscore = max(float(qtmscore_val), float(ttmscore_val))
                            # Apply TM-score threshold filter only if TM-score is available
                            if tmscore < min_tmscore:
                                continue

                        query_id = extract_domain_id_from_pdb_name(str(query_name))
                        target_name = top_hit.get('target', '')
                        if not target_name:
                            continue
                        target_id = extract_domain_id_from_pdb_name(str(target_name))

                        # Debug: log first few examples
                        if len(sample_queries) < 3:
                            sample_queries.append((str(query_name), query_id, str(target_name), target_id))

                        # Get superfamily labels (case-insensitive lookup)
                        query_sf = id_to_sf.get(query_id, '')
                        target_sf = id_to_sf.get(target_id, '')

                        if not query_sf and len(sample_queries) <= 3:
                            logger.debug(f"Query name from Foldseek: '{query_name}' -> extracted: '{query_id}' -> label: {query_sf}")
                        if not target_sf and len(sample_queries) <= 3:
                            logger.debug(f"Target name from Foldseek: '{target_name}' -> extracted: '{target_id}' -> label: {target_sf}")

                        if not query_sf:
                            logger.warning(f"No superfamily label found for query {query_id} (from '{query_name}')")
                        if not target_sf:
                            logger.warning(f"No superfamily label found for target {target_id} (from '{target_name}')")

                        # Only add if query has a label (we need true labels to compute accuracy)
                        if query_sf:
                            results.append({
                                'query_id': query_id,
                                'target_id': target_id,
                                'predicted_sf': target_sf if target_sf else 'unknown',
                                'true_sf': query_sf,
                                'evalue': top_hit.get('evalue', 0.0),
                                'bits': top_hit.get('bits', 0.0),
                                'fident': top_hit.get('fident', 0.0),
                                'tmscore': tmscore,
                            })

                    if sample_queries:
                        logger.info(f"Sample Foldseek query/target names: {sample_queries[:3]}")

                    logger.info(f"Parsed {len(results)} Foldseek results from {df_foldseek['query'].n_unique()} unique queries")
                else:
                    logger.warning(f"Unexpected Foldseek output format: {len(df_foldseek.columns)} columns")
            except Exception as e:
                import traceback
                logger.error(f"Error parsing Foldseek results: {e}")
                logger.error(traceback.format_exc())
                return None, None
        else:
            logger.warning(f"Foldseek alignment file missing or empty: {alignments_file}")
            return None, None

        if not results:
            logger.warning("No Foldseek results found after parsing")
            return None

        logger.info(f"Found {len(results)} Foldseek results with {sum(1 for r in results if r['true_sf'])} queries with labels")

        # Filter to only results with valid query superfamily labels (predicted can be 'unknown')
        valid_results = [r for r in results if r['true_sf'] and r['predicted_sf'] != 'unknown']
        logger.info(f"Filtered to {len(valid_results)} results with both query and target labels (out of {len(results)} total with query labels)")

        if not valid_results:
            logger.warning("No valid Foldseek results with superfamily labels")
            return None

        # Track total queries processed (before threshold filtering)
        # Count unique queries that had results from Foldseek (before TM-score and label filtering)
        # This is the number of queries that Foldseek found matches for
        if df_foldseek is not None and len(df_foldseek) > 0:
            n_total_queries = df_foldseek['query'].n_unique()
        else:
            # Fallback: use number of valid results (assumes no filtering occurred)
            n_total_queries = len(valid_results)

        # Compute metrics
        df_results = pl.DataFrame(valid_results)
        elapsed_time = time.time() - start_time
        metrics_df = compute_classification_metrics(df_results, 'Foldseek', n_total_queries=n_total_queries, runtime_seconds=elapsed_time)
        if metrics_df is not None:
            logger.info(f"Foldseek benchmark completed in {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)")
        return df_results, metrics_df

    return None, None


def run_foldclass_benchmark(
    query_list: Path,
    lookup_list: Path,
    query_pdb_dir: Path,
    lookup_pdb_dir: Path,
    labels_file: Path,
    output_dir: Path,
    dataset_name: str,
    foldclass_db_root: Path,
    k: int = 1,
    min_cos: float = 0.5,
    min_tm: float = 0.5,
    min_cov: float = 0.7,
    device: str = "cpu",
    skip_tmalign: bool = False,
    topk_output: Path | None = None,
) -> pl.DataFrame:
    """Run Foldclass benchmark with query vs reference.
    
    Uses pre-prepared PDB directories and caches Foldclass databases for reuse.
    """
    start_time = time.time()
    logger.info("="*70)
    logger.info("Running Foldclass Benchmark")
    logger.info("="*70)

    # Add merizo_search to path
    merizo_search_path = Path(__file__).parent.parent / "merizo_search"
    if str(merizo_search_path) not in sys.path:
        sys.path.insert(0, str(merizo_search_path))

    try:
        from merizo_search.programs.Foldclass.dbsearch import run_dbsearch
        from merizo_search.programs.Foldclass.makedb import run_createdb
    except ImportError as e:
        logger.error(f"Failed to import Foldclass modules: {e}")
        logger.error("Make sure merizo_search is properly installed")
        return None, None

    # Load domain IDs
    query_ids = set(load_domain_ids(query_list))
    lookup_ids = set(load_domain_ids(lookup_list))
    logger.info(f"Query set: {len(query_ids)} domains")
    logger.info(f"Lookup set: {len(lookup_ids)} domains")

    # Load labels (case-insensitive lookup)
    id_to_sf = load_labels_dict(labels_file)
    # Also load index mappings for compatibility
    id_to_sf_idx, idx_to_sf = load_labels(labels_file)
    sf_to_idx = {sf: idx for idx, sf in idx_to_sf.items()}

    # Get PDB files from pre-prepared directories
    query_pdbs = list(query_pdb_dir.glob("*.pdb"))
    lookup_pdbs_list = list(lookup_pdb_dir.glob("*.pdb"))

    logger.info(f"Query PDBs: {len(query_pdbs)}, Lookup PDBs: {len(lookup_pdbs_list)}")

    if len(query_pdbs) == 0 or len(lookup_pdbs_list) == 0:
        logger.warning("Not enough PDB files found. Skipping Foldclass.")
        return None, None

    # Determine cached database path using simplified naming: {dataset_name.lower()}_train
    # Examples: s20_train, s40_train
    foldclass_db_root.mkdir(parents=True, exist_ok=True)
    db_prefix = foldclass_db_root / f"{dataset_name.lower()}_train"
    db_pt = db_prefix.with_suffix('.pt')
    db_idx = db_prefix.with_suffix('.index')

    # Check if database already exists
    if db_pt.exists() and db_idx.exists():
        logger.info(f"Reusing existing Foldclass database: {db_prefix}")
        lookup_db = str(db_prefix)
    else:
        # Create Foldclass database from lookup PDBs
        logger.info(f"Creating Foldclass database from {len(lookup_pdbs_list)} lookup PDBs...")
        logger.info(f"Database will be saved to: {db_prefix}")
        logger.info(f"This may take a while - processing with device={device}")

        db_creation_start = time.time()
        try:
            run_createdb(
                pdb_files=str(lookup_pdb_dir),
                out_db=str(db_prefix),
                device=device
            )
            db_creation_time = time.time() - db_creation_start
            logger.info(f"Database creation completed in {db_creation_time:.1f} seconds ({db_creation_time/60:.1f} minutes)")

            # Verify database was created successfully
            if not (db_pt.exists() and db_idx.exists()):
                logger.error("Foldclass database files were not created successfully")
                return None, None
            logger.info(f"Database files verified: {db_pt} and {db_idx}")
            lookup_db = str(db_prefix)
        except Exception as e:
            logger.error(f"Foldclass database creation failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return None, None

    # Run Foldclass search (query vs lookup)
    logger.info(f"Running Foldclass search on {len(query_pdbs)} queries (k={k}, min_cos={min_cos}, min_tm={min_tm}, min_cov={min_cov})...")
    logger.info("Note: This involves neural network inference for each query + TM-align, which can be slow")

    # Create temporary directory for search work
    with tempfile.TemporaryDirectory() as tmpdir:
        search_tmp = Path(tmpdir) / "search_tmp"
        search_tmp.mkdir(parents=True)

        try:
            search_start_time = time.time()

            # Auto-detect device if "cpu" is specified (default)
            # This allows automatic fallback to MPS on Mac when CUDA is not available
            if device == "cpu":
                if torch.cuda.is_available():
                    torch_device = torch.device('cuda')
                    logger.info("Auto-detected CUDA device for Foldclass")
                elif torch.backends.mps.is_available():
                    torch_device = torch.device('mps')
                    logger.info("Auto-detected MPS device for Foldclass")
                else:
                    torch_device = torch.device('cpu')
                    logger.info("Using CPU device for Foldclass")
            else:
                # Use user-specified device
                torch_device = torch.device(device)
                logger.info(f"Using user-specified device for Foldclass: {device}")

            # Detect chain IDs from PDB files (handle files with/without chain IDs)
            detected_chains = []
            valid_pdbs = []

            for pdb in query_pdbs:
                try:
                    chains_found = set()
                    has_spaces = False
                    has_atoms = False

                    with open(pdb) as f:
                        for line in f:
                            if line[:4] == 'ATOM' and line[12:16] == ' CA ':
                                has_atoms = True
                                if len(line) > 21:
                                    chain = line[21]
                                    if chain == ' ':
                                        has_spaces = True
                                    elif chain.isprintable():
                                        chains_found.add(chain)

                    if not has_atoms:
                        logger.warning(f"PDB {pdb.name} has no CA atoms, skipping")
                        continue

                    # Determine chain ID: prefer actual chains, fallback to space, then 'A'
                    chain_id = sorted(chains_found)[0] if chains_found else (' ' if has_spaces else 'A')
                    detected_chains.append(chain_id)
                    valid_pdbs.append(pdb)

                except Exception as e:
                    logger.warning(f"Error processing {pdb.name}: {e}, using 'A'")
                    detected_chains.append('A')
                    valid_pdbs.append(pdb)

            query_pdbs = valid_pdbs
            pdb_chain_str = ",".join(detected_chains) if detected_chains else "A"

            chain_counts = Counter(detected_chains)
            logger.info(f"Detected chain IDs: {dict(chain_counts.most_common(10))} (showing top 10)")
            if len(chain_counts) > 10:
                logger.info(f"  ... and {len(chain_counts) - 10} more chain types")

            # Process queries in batches to show progress
            batch_size = max(100, len(query_pdbs) // 20)  # Process in ~20 batches, min 100 per batch
            query_pdb_paths = [str(pdb) for pdb in query_pdbs]
            pdb_chains_list = pdb_chain_str.split(",") if pdb_chain_str else ["A"] * len(query_pdbs)

            accumulated_search_results = []
            accumulated_all_search_results = []

            logger.info(f"Processing {len(query_pdbs)} queries in batches of ~{batch_size}...")

            with tqdm(total=len(query_pdbs), desc="Foldclass search", unit="query") as pbar:
                for batch_start in range(0, len(query_pdb_paths), batch_size):
                    batch_end = min(batch_start + batch_size, len(query_pdb_paths))
                    batch_paths = query_pdb_paths[batch_start:batch_end]
                    batch_chains = pdb_chains_list[batch_start:batch_end]
                    batch_chain_str = ",".join(batch_chains)

                    batch_start_time = time.time()
                    batch_results, batch_all_results = run_dbsearch(
                        inputs=batch_paths,
                        db_name=lookup_db,
                        tmp=str(search_tmp),
                        device=torch_device,
                        topk=k,
                        fastmode=False,
                        threads=-1,
                        mincos=min_cos,
                        mintm=min_tm,
                        mincov=min_cov,
                        inputs_are_ca=False,
                        pdb_chain=batch_chain_str,
                        search_batchsize=262144,
                        search_type='IP',
                        skip_tmalign=skip_tmalign
                    )
                    batch_elapsed = time.time() - batch_start_time

                    accumulated_search_results.extend(batch_results)
                    if batch_all_results:
                        accumulated_all_search_results.extend(batch_all_results)

                    pbar.update(len(batch_paths))
                    pbar.set_postfix({
                        'batch_time': f'{batch_elapsed:.1f}s',
                        'avg_time': f'{batch_elapsed/len(batch_paths):.2f}s/query'
                    })

            search_results = accumulated_search_results
            all_search_results = accumulated_all_search_results

            search_elapsed = time.time() - search_start_time
            logger.info(f"Search completed in {search_elapsed:.1f} seconds ({search_elapsed/60:.1f} minutes)")
            logger.info(f"Average time per query: {search_elapsed/len(query_pdbs):.2f} seconds")
        except Exception as e:
            logger.error(f"Foldclass search failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return None, None

    # Parse Foldclass results
    logger.info("Parsing Foldclass results...")
    results = []
    n_total_queries = len(query_pdbs)  # Track total queries

    # search_results is a list of dicts, one per query
    # Each dict has keys 0, 1, ... for top-k hits (ranked by score)
    # Results in 'results' dict have passed mincos and mintm filters
    # Results in 'all_results' dict failed mintm filter but passed mincos
    for query_idx, query_results_dict in enumerate(search_results):
        if not query_results_dict:
            # Query had no results that passed filters
            logger.debug(f"Query {query_idx} had no results that passed filters")
            continue

        # Get top hit (rank 0) - this is the best match that passed all filters
        if 0 in query_results_dict:
            hit = query_results_dict[0]

            query_name = hit.get('query', '')
            target_name = hit.get('target', '')
            emb_score = hit.get('score', 0.0)  # Cosine similarity score

            # Get TM-score if available
            tmalign_output = hit.get('tmalign_output')
            if tmalign_output:
                max_tm = max(tmalign_output.get('qtm', 0.0), tmalign_output.get('ttm', 0.0))
            else:
                max_tm = 0.0
                if not skip_tmalign:
                    logger.debug(f"TM-align output not available for {query_name} vs {target_name}")

            # Extract domain IDs from PDB filenames
            # Foldclass returns basenames without .pdb extension
            query_id = extract_domain_id_from_pdb_name(query_name)
            target_id = extract_domain_id_from_pdb_name(target_name)

            # Get superfamily labels (case-insensitive lookup)
            query_sf = id_to_sf.get(query_id, '')
            target_sf = id_to_sf.get(target_id, '')

            # Log first few matches for debugging
            if len(results) < 3:
                logger.debug(f"Match {len(results)+1}: query={query_id} (sf={query_sf}) -> target={target_id} (sf={target_sf}), score={emb_score:.3f}, tm={max_tm:.3f}")

            # Only add if query has a label (we need true labels to compute accuracy)
            if query_sf:
                results.append({
                    'query_id': query_id,
                    'target_id': target_id,
                    'predicted_sf': target_sf if target_sf else 'unknown',
                    'true_sf': query_sf,
                    'emb_score': emb_score,
                    'tmscore': max_tm,
                })

    if topk_output is not None:
        from analysis.lib.s20_preds import write_topk_tsv

        topk_rows: list[tuple[str, int, str, float]] = []
        for query_results_dict in search_results:
            if not query_results_dict:
                continue
            ranked = sorted(query_results_dict.items(), key=lambda item: int(item[0]))
            for rank, (_key, hit) in enumerate(ranked, start=1):
                query_id = extract_domain_id_from_pdb_name(str(hit.get("query", "")))
                target_id = extract_domain_id_from_pdb_name(str(hit.get("target", "")))
                score = hit.get("score", 0.0)
                if hasattr(score, "item"):
                    score = score.item()
                topk_rows.append((query_id, rank, target_id, float(score)))
        write_topk_tsv(topk_output, topk_rows)

    if not results:
        logger.warning("No Foldclass results found after parsing")
        return None, None

    logger.info(f"Found {len(results)} Foldclass results with query labels")

    # Filter to only results with valid query and target superfamily labels
    # Note: Foldclass results have already been filtered by mincos, mintm, and mincov thresholds
    valid_results = [r for r in results if r['true_sf'] and r['predicted_sf'] != 'unknown']
    logger.info(f"Filtered to {len(valid_results)} results with both query and target labels (out of {len(results)} with query labels)")

    if not valid_results:
        logger.warning("No valid Foldclass results with superfamily labels")
        return None, None

    # Compute metrics
    # Note: n_total_queries is the number of queries processed, but some may have been filtered
    # by Foldclass thresholds (mincos, mintm, mincov), so coverage will reflect this
    elapsed_time = time.time() - start_time
    df_results = pl.DataFrame(valid_results)
    metrics_df = compute_classification_metrics(df_results, 'Foldclass', n_total_queries=n_total_queries, runtime_seconds=elapsed_time)
    if metrics_df is not None:
        logger.info(f"Foldclass benchmark completed in {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)")
    return df_results, metrics_df


def run_progres_benchmark(
    query_list: Path,
    lookup_list: Path,
    query_pdb_dir: Path,
    lookup_pdb_dir: Path,
    labels_file: Path,
    output_dir: Path,
    device: str = "cpu",
    k: int = 1,
    topk_output: Path | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Run Progres benchmark with query vs reference.
    
    Uses pre-prepared PDB directories to embed structures and find nearest neighbors.
    """
    start_time = time.time()
    logger.info("="*70)
    logger.info("Running Progres Benchmark")
    logger.info("="*70)

    try:
        import progres as pg
    except ImportError:
        logger.error("Progres not installed. Install with: uv pip install -e progres-main")
        return None, None

    # Load domain IDs
    query_ids = load_domain_ids(query_list)
    lookup_ids = load_domain_ids(lookup_list)
    logger.info(f"Query set: {len(query_ids)} domains")
    logger.info(f"Lookup set: {len(lookup_ids)} domains")

    # Load labels (case-sensitive lookup)
    id_to_sf = load_labels_dict(labels_file)

    # Get PDB files from pre-prepared directories
    query_pdbs = list(query_pdb_dir.glob("*.pdb"))
    lookup_pdbs = list(lookup_pdb_dir.glob("*.pdb"))

    logger.info(f"Query PDBs: {len(query_pdbs)}, Lookup PDBs: {len(lookup_pdbs)}")

    if len(query_pdbs) == 0 or len(lookup_pdbs) == 0:
        logger.warning("Not enough PDB files found. Skipping Progres.")
        return None, None

    # Map domain IDs to PDB file paths (case-sensitive)
    def build_pdb_mapping(pdb_dir: Path, domain_ids: list[str]) -> dict[str, Path]:
        """Build mapping from domain ID to PDB file path."""
        mapping = {}
        pdb_files = list(pdb_dir.glob("*.pdb"))
        domain_ids_set = set(domain_ids)

        for pdb_file in pdb_files:
            pdb_id = extract_domain_id_from_pdb_name(pdb_file.stem)
            if pdb_id in domain_ids_set:
                # Map exact name formats (case-sensitive)
                mapping[pdb_file.stem] = pdb_file
                mapping[pdb_file.name] = pdb_file
                name_no_ext = pdb_file.name.replace(".pdb", "")
                mapping[name_no_ext] = pdb_file
        return mapping

    query_pdb_map = build_pdb_mapping(query_pdb_dir, query_ids)
    lookup_pdb_map = build_pdb_mapping(lookup_pdb_dir, lookup_ids)

    # Auto-detect device if "cpu" is specified (default)
    auto_device = os.environ.get("PROGRES_AUTO_DEVICE", "1") == "1"
    if device == "cpu" and auto_device:
        if torch.cuda.is_available():
            torch_device = torch.device('cuda')
            logger.info("Auto-detected CUDA device for Progres")
        elif torch.backends.mps.is_available():
            torch_device = torch.device('mps')
            logger.info("Auto-detected MPS device for Progres")
        else:
            torch_device = torch.device('cpu')
            logger.info("Using CPU device for Progres")
    else:
        torch_device = torch.device(device)
        logger.info(f"Using user-specified device for Progres: {device}")

    # Load Progres model once
    logger.info("Loading Progres model...")
    try:
        model = pg.load_trained_model(str(torch_device))
    except Exception as e:
        logger.error(f"Failed to load Progres model: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return None, None

    # Embed all lookup structures
    logger.info(f"Embedding {len(lookup_ids)} lookup structures with Progres...")
    lookup_embeddings_list = []
    lookup_domain_ids = []

    for domain_id in tqdm(lookup_ids, desc="Embedding lookup structures"):
        # Find PDB file for this domain ID
        pdb_path = None
        if domain_id in lookup_pdb_map:
            pdb_path = lookup_pdb_map[domain_id]

        if pdb_path is None or not pdb_path.exists():
            logger.debug(f"PDB file not found for lookup domain {domain_id}, skipping")
            continue

        try:
            embedding = pg.embed_structure(
                str(pdb_path),
                fileformat="pdb",
                device=str(torch_device),
                model=model
            )
            # Convert to numpy and flatten to 1D if needed
            embedding_np = embedding.cpu().numpy()
            if embedding_np.ndim > 1:
                embedding_np = embedding_np.flatten()
            lookup_embeddings_list.append(embedding_np)
            lookup_domain_ids.append(domain_id)
        except Exception as e:
            logger.warning(f"Failed to embed lookup {domain_id}: {e}, skipping")
            continue

    if not lookup_embeddings_list:
        logger.warning("No valid lookup embeddings generated. Skipping Progres.")
        return None, None

    # Stack and normalize lookup embeddings
    lookup_embeddings = np.vstack(lookup_embeddings_list).astype(np.float32)
    norms = np.linalg.norm(lookup_embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1.0  # Avoid division by zero
    lookup_embeddings_norm = lookup_embeddings / norms

    logger.info(f"Embedded {len(lookup_embeddings_list)} lookup structures")

    # Process query structures and find nearest neighbors
    logger.info(f"Processing {len(query_ids)} query structures...")
    results = []
    n_total_queries = len(query_ids)
    topk_rows: list[tuple[str, int, str, float]] = []

    for domain_id in tqdm(query_ids, desc="Processing queries"):
        # Find PDB file for this domain ID
        pdb_path = None
        if domain_id in query_pdb_map:
            pdb_path = query_pdb_map[domain_id]

        if pdb_path is None or not pdb_path.exists():
            logger.debug(f"PDB file not found for query domain {domain_id}, skipping")
            continue

        try:
            # Embed query structure
            query_embedding = pg.embed_structure(
                str(pdb_path),
                fileformat="pdb",
                device=str(torch_device),
                model=model
            )
            query_emb_np = query_embedding.cpu().numpy().astype(np.float32)
            # Flatten to 1D if needed (Progres may return (1, d) shape)
            if query_emb_np.ndim > 1:
                query_emb_np = query_emb_np.flatten()

            # Normalize query embedding
            query_norm = np.linalg.norm(query_emb_np)
            if query_norm == 0:
                logger.warning(f"Zero-norm embedding for query {domain_id}, skipping")
                continue
            query_emb_norm = query_emb_np / query_norm

            # Compute cosine similarities to all lookup embeddings
            # Since both are normalized, cosine similarity = dot product
            similarities = query_emb_norm @ lookup_embeddings_norm.T

            # Get top k hits
            top_k_indices = np.argsort(similarities)[::-1][:k]
            top_k_similarities = similarities[top_k_indices]
            for rank, (idx, sim) in enumerate(
                zip(top_k_indices, top_k_similarities, strict=True), start=1
            ):
                topk_rows.append(
                    (domain_id, rank, lookup_domain_ids[int(idx)], float(sim))
                )

            # Get top hit (k=1 by default)
            top_idx = top_k_indices[0]
            top_similarity = top_k_similarities[0]
            top_domain_id = lookup_domain_ids[top_idx]

            # Get superfamily labels (case-insensitive lookup)
            query_sf = id_to_sf.get(domain_id, '')
            target_sf = id_to_sf.get(top_domain_id, '')

            # Only add if query has a label (we need true labels to compute accuracy)
            if query_sf:
                results.append({
                    'query_id': domain_id,
                    'target_id': top_domain_id,
                    'predicted_sf': target_sf if target_sf else 'unknown',
                    'true_sf': query_sf,
                    'similarity': float(top_similarity),
                })
        except Exception as e:
            logger.warning(f"Error processing query {domain_id}: {e}")
            continue

    if topk_output is not None:
        from analysis.lib.s20_preds import write_topk_tsv

        write_topk_tsv(topk_output, topk_rows)

    if not results:
        logger.warning("No Progres results found after processing")
        return None, None

    logger.info(f"Found {len(results)} Progres results with query labels")

    # Filter to only results with valid query and target superfamily labels
    valid_results = [r for r in results if r['true_sf'] and r['predicted_sf'] != 'unknown']
    logger.info(f"Filtered to {len(valid_results)} results with both query and target labels (out of {len(results)} with query labels)")

    if not valid_results:
        logger.warning("No valid Progres results with superfamily labels")
        return None, None

    # Compute metrics
    elapsed_time = time.time() - start_time
    df_results = pl.DataFrame(valid_results)
    metrics_df = compute_classification_metrics(df_results, 'Progres', n_total_queries=n_total_queries, runtime_seconds=elapsed_time)
    if metrics_df is not None:
        logger.info(f"Progres benchmark completed in {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)")
    return df_results, metrics_df


def run_contrasted_benchmark(
    query_list: Path,
    lookup_list: Path,
    model_path: Path,
    embedding_dir: Path,
    labels_file: Path,
    output_dir: Path,
    k: int = 1,
    distance_cutoff: float = 1.0,
) -> pl.DataFrame:
    """Run Contrasted model benchmark with query vs reference."""
    start_time = time.time()
    logger.info("="*70)
    logger.info("Running Contrasted Model Benchmark")
    logger.info("="*70)

    # Load domain IDs
    query_ids = set(load_domain_ids(query_list))
    lookup_ids = set(load_domain_ids(lookup_list))
    logger.info(f"Query set: {len(query_ids)} domains")
    logger.info(f"Lookup set: {len(lookup_ids)} domains")

    # Load labels
    id_to_sf = load_labels_dict(labels_file)
    # Also load index mappings for compatibility
    id_to_sf_idx, idx_to_sf = load_labels(labels_file)
    sf_to_idx = {sf: idx for idx, sf in idx_to_sf.items()}

    # Setup device
    device = get_device()
    logger.info(f"Using device: {device}")

    # Load model with PyTorch 2.6+ compatibility
    logger.info(f"Loading model from {model_path}")
    model = load_contrasted_model(model_path, device)

    # Load embeddings
    logger.info(f"Loading embeddings from {embedding_dir}")
    embeddings_all, _, ids, _ = load_pt_embeddings(embedding_dir)
    id_to_idx = {domain_id: i for i, domain_id in enumerate(ids)}

    lookup_indices = [id_to_idx[did] for did in lookup_ids if did in id_to_idx]
    query_indices = [id_to_idx[did] for did in query_ids if did in id_to_idx]

    logger.info(f"Found {len(lookup_indices)} lookup embeddings, {len(query_indices)} query embeddings")
    if len(lookup_indices) == 0 or len(query_indices) == 0:
        logger.warning("Not enough embeddings found. Skipping Contrasted.")
        return None

    def project_array(embeddings: np.ndarray, desc: str) -> np.ndarray:
        projected_list = []
        for start in tqdm(range(0, len(embeddings), 2048), desc=desc):
            batch = torch.from_numpy(embeddings[start:start + 2048]).float().to(device)
            with torch.no_grad():
                projected = model(batch).cpu().numpy()
            projected_list.append(projected)
        return np.vstack(projected_list).astype(np.float32)

    lookup_embeddings = project_array(
        embeddings_all[lookup_indices],
        desc="Projecting lookup embeddings",
    )
    lookup_domain_ids = [ids[i] for i in lookup_indices]
    lookup_labels = np.array(
        [sf_to_idx.get(id_to_sf.get(did, ""), -1) for did in lookup_domain_ids]
    )

    norms = np.linalg.norm(lookup_embeddings, axis=1, keepdims=True)
    lookup_embeddings_norm = np.divide(lookup_embeddings, norms + 1e-8)
    index = VectorIndex(
        torch.from_numpy(lookup_embeddings_norm).float(),
        normalized=True,
    ).to(device)

    logger.info("Processing query embeddings and searching...")
    results = []
    n_total_queries = len(query_indices)

    query_embeddings = project_array(
        embeddings_all[query_indices],
        desc="Projecting query embeddings",
    )
    query_domain_ids = [ids[i] for i in query_indices]

    for query_id, query_emb in tqdm(
        zip(query_domain_ids, query_embeddings),
        desc="Processing queries",
        total=len(query_domain_ids),
    ):
        query_emb = query_emb.reshape(1, -1)
        norm = np.linalg.norm(query_emb, axis=1, keepdims=True)
        query_emb_norm = query_emb / (norm + 1e-8)
        sims, nbr = index.search(
            torch.from_numpy(query_emb_norm.astype(np.float32)), k=k
        )
        distances = 1.0 - sims.cpu().numpy()[0]
        top_idx = int(nbr.cpu().numpy()[0][0])
        top_distance = distances[0]
        if top_distance > distance_cutoff:
            continue

        top_domain_id = lookup_domain_ids[top_idx]
        query_sf = id_to_sf.get(query_id, '')
        top_sf = id_to_sf.get(top_domain_id, '')

        results.append({
            'query_id': query_id,
            'target_id': top_domain_id,
            'predicted_sf': top_sf,
            'true_sf': query_sf,
            'distance': top_distance,
        })

    if not results:
        logger.warning("No Contrasted results found")
        return None

    elapsed_time = time.time() - start_time
    df_results = pl.DataFrame(results)
    metrics_df = compute_classification_metrics(
        df_results,
        'Contrasted',
        n_total_queries=n_total_queries,
        runtime_seconds=elapsed_time,
    )
    if metrics_df is not None:
        logger.info(
            f"Contrasted benchmark completed in {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)"
        )
    return df_results, metrics_df


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark Foldseek, Foldclass, Progres, and Contrasted model"
    )

    # Dataset arguments (S20 or S40)
    parser.add_argument("--s20_list", type=Path, default=Path("data/structure-data/cath-dataset-nonredundant-S20.list"), help="S20 list file")
    parser.add_argument("--s20_pdb", type=Path, default=Path("data/structure-data/cath-dataset-nonredundant-S20.pdb.tgz"), help="S20 PDB tar.gz")
    parser.add_argument("--s20_fasta", type=Path, default=Path("data/structure-data/cath-dataset-nonredundant-S20.fa"), help="S20 FASTA file")

    parser.add_argument("--s40_list", type=Path, default=Path("data/structure-data/cath-dataset-nonredundant-S40.list"), help="S40 list file")
    parser.add_argument("--s40_pdb", type=Path, default=Path("data/structure-data/cath-dataset-nonredundant-S40.pdb.tgz"), help="S40 PDB tar.gz")
    parser.add_argument("--s40_fasta", type=Path, default=Path("data/structure-data/cath-dataset-nonredundant-S40.fa"), help="S40 FASTA file")

    # Query/lookup splits (auto-set based on dataset if not provided)
    parser.add_argument("--query_list", type=Path, help="Query domain IDs list (auto-set to test_S20.list or test_S40.list if not provided)")
    parser.add_argument("--lookup_list", type=Path, help="Lookup/reference domain IDs list (auto-set to train_S20.list or train_S40.list if not provided)")

    # Model and data
    parser.add_argument("--model_path", type=Path, default=Path("checkpoints/holdouts66.ckpt"), help="Contrasted model checkpoint")
    parser.add_argument(
        "--embedding_dir",
        type=Path,
        default=Path("data/cath-domain-seqs-S100-prostt5"),
        help="Embedding directory",
    )
    parser.add_argument("--labels_file", type=Path, default=Path("data/cath-domain-sf-list.txt"), help="Labels file")

    # Output
    parser.add_argument("--output_dir", type=Path, default=Path(f"outputs/{Path(__file__).parent.name}"), help="Output directory")

    # Parameters
    parser.add_argument("--k", type=int, default=1, help="Number of nearest neighbors / Foldclass top-k")
    parser.add_argument("--distance_cutoff", type=float, default=1.0, help="Distance cutoff for Contrasted")
    parser.add_argument("--foldseek_sensitivity", type=float, default=7.5, help="Foldseek sensitivity")
    parser.add_argument(
        "--foldseek_max_seqs",
        type=int,
        default=None,
        help="Foldseek --max-seqs prefilter depth (default: same as --k; use 300 for default-sensitive search)",
    )
    parser.add_argument("--min_tmscore", type=float, default=0.0, help="Minimum TM-score for Foldseek (0.0 = no filter)")
    parser.add_argument("--scenario", type=str, default="raw", help="Scenario name (e.g., 'raw', 'thresholded')")
    parser.add_argument("--test_ratio", type=float, default=0.0, help="Test ratio (unused with query_list)")

    # Foldclass parameters
    parser.add_argument("--foldclass_min_cos", type=float, default=0.5, help="Minimum cosine similarity for Foldclass (default: 0.5)")
    parser.add_argument("--foldclass_min_tm", type=float, default=0.5, help="Minimum TM-score for Foldclass (default: 0.5)")
    parser.add_argument("--foldclass_min_cov", type=float, default=0.7, help="Minimum coverage for Foldclass (default: 0.7)")
    parser.add_argument("--foldclass_device", type=str, default="cpu", help="Device for Foldclass (cpu=auto-detect CUDA→MPS→CPU, or specify cuda/mps/cpu)")
    parser.add_argument("--foldclass_skip_tmalign", action="store_true", help="Skip TM-align in Foldclass (useful if tmalign binary incompatible)")
    parser.add_argument("--foldclass_db_root", type=Path, default=Path("data/structure-data/foldclass_dbs"), help="Root directory for cached Foldclass databases")

    # Progres parameters
    parser.add_argument("--progres_device", type=str, default="cpu", choices=["cpu", "cuda", "mps"], help="Device for Progres (cpu=auto-detect CUDA→MPS→CPU, or specify cuda/mps/cpu)")

    # Flags
    parser.add_argument("--skip_foldseek", action="store_true", help="Skip Foldseek evaluation")
    parser.add_argument("--skip_contrasted", action="store_true", help="Skip Contrasted evaluation")
    parser.add_argument("--skip_foldclass", action="store_true", help="Skip Foldclass evaluation")
    parser.add_argument("--skip_progres", action="store_true", help="Skip Progres evaluation")

    args = parser.parse_args()

    # Determine which datasets to run
    datasets_to_run = []

    # Check S20 dataset availability
    if args.s20_list and args.s20_pdb and args.s20_fasta:
        if args.s20_list.exists() and args.s20_pdb.exists() and args.s20_fasta.exists():
            datasets_to_run.append({
                'name': 'S20',
                'list_file': args.s20_list,
                'pdb_tgz': args.s20_pdb,
                'source_fasta': args.s20_fasta,
            })
        else:
            logger.warning("S20 dataset files specified but not all exist. Skipping S20.")

    # Check S40 dataset availability
    if args.s40_list and args.s40_pdb and args.s40_fasta:
        if args.s40_list.exists() and args.s40_pdb.exists() and args.s40_fasta.exists():
            datasets_to_run.append({
                'name': 'S40',
                'list_file': args.s40_list,
                'pdb_tgz': args.s40_pdb,
                'source_fasta': args.s40_fasta,
            })
        else:
            logger.warning("S40 dataset files specified but not all exist. Skipping S40.")

    if not datasets_to_run:
        raise ValueError("No valid datasets found. Must provide S20 or S40 dataset files that exist.")

    logger.info(f"Will run benchmarks for {len(datasets_to_run)} dataset(s): {[d['name'] for d in datasets_to_run]}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    structure_data_dir = Path("data/structure-data")

    # Run benchmarks for each dataset
    all_results = []

    for dataset_config in datasets_to_run:
        dataset_name = dataset_config['name']
        logger.info("\n" + "="*70)
        logger.info(f"Running benchmarks for {dataset_name} dataset")
        logger.info("="*70)

        # Auto-set query/lookup lists based on dataset
        query_list = structure_data_dir / f"test_{dataset_name}.list"
        lookup_list = structure_data_dir / f"train_{dataset_name}.list"

        # Override with user-provided lists if specified
        if args.query_list is not None:
            query_list = args.query_list
        if args.lookup_list is not None:
            lookup_list = args.lookup_list

        logger.info(f"Query list: {query_list}")
        logger.info(f"Lookup list: {lookup_list}")

        # Verify query/lookup lists exist
        if not query_list.exists():
            logger.error(f"Query list not found: {query_list}. Skipping {dataset_name}.")
            continue
        if not lookup_list.exists():
            logger.error(f"Lookup list not found: {lookup_list}. Skipping {dataset_name}.")
            continue

        # Prepare shared PDB directories (used by both Foldseek and Foldclass)
        work_root = structure_data_dir / "pdbs"
        query_pdb_dir, lookup_pdb_dir = prepare_pdb_subsets(
            dataset_name=dataset_name,
            pdb_tgz=dataset_config['pdb_tgz'],
            query_list=query_list,
            lookup_list=lookup_list,
            work_root=work_root,
        )

        # Run benchmarks for this dataset
        dataset_results = []

        if not args.skip_foldseek:
            fs_raw, fs_results = run_foldseek_benchmark(
                query_list,
                lookup_list,
                query_pdb_dir,
                lookup_pdb_dir,
                args.labels_file,
                args.output_dir,
                sensitivity=args.foldseek_sensitivity,
                k=args.k,
                min_tmscore=args.min_tmscore,
                max_seqs=args.foldseek_max_seqs,
            )
            if fs_results is not None:
                # Save raw results with dataset suffix
                if fs_raw is not None and len(fs_raw) > 0:
                    output_file = args.output_dir / f"foldseek_results_{dataset_name.lower()}.tsv"
                    fs_raw.write_csv(output_file, separator='\t')
                    logger.info(f"Saved Foldseek raw results to {output_file}")

                fs_results = fs_results.with_columns([
                    pl.lit(dataset_name).alias('dataset'),
                    pl.lit(args.scenario).alias('scenario'),
                ])
                dataset_results.append(fs_results)

        if not args.skip_contrasted:
            if args.model_path is None or not args.model_path.exists():
                logger.warning(f"Model checkpoint not found: {args.model_path}. Skipping Contrasted benchmark for {dataset_name}.")
            else:
                ct_raw, ct_results = run_contrasted_benchmark(
                    query_list,
                    lookup_list,
                    args.model_path,
                    args.embedding_dir,
                    args.labels_file,
                    args.output_dir,
                    k=args.k,
                    distance_cutoff=args.distance_cutoff,
                )
                if ct_results is not None:
                    # Save raw results with dataset suffix
                    if ct_raw is not None and len(ct_raw) > 0:
                        output_file = args.output_dir / f"contrasted_results_{dataset_name.lower()}.tsv"
                        ct_raw.write_csv(output_file, separator='\t')
                        logger.info(f"Saved Contrasted raw results to {output_file}")

                    ct_results = ct_results.with_columns([
                        pl.lit(dataset_name).alias('dataset'),
                        pl.lit(args.scenario).alias('scenario'),
                    ])
                    dataset_results.append(ct_results)

        if not args.skip_foldclass:
            fc_raw, fc_results = run_foldclass_benchmark(
                query_list,
                lookup_list,
                query_pdb_dir,
                lookup_pdb_dir,
                args.labels_file,
                args.output_dir,
                dataset_name,
                args.foldclass_db_root,
                k=args.k,
                min_cos=args.foldclass_min_cos,
                min_tm=args.foldclass_min_tm,
                min_cov=args.foldclass_min_cov,
                device=args.foldclass_device,
                skip_tmalign=args.foldclass_skip_tmalign,
            )
            if fc_results is not None:
                # Save raw results with dataset suffix
                if fc_raw is not None and len(fc_raw) > 0:
                    output_file = args.output_dir / f"foldclass_results_{dataset_name.lower()}.tsv"
                    fc_raw.write_csv(output_file, separator='\t')
                    logger.info(f"Saved Foldclass raw results to {output_file}")

                fc_results = fc_results.with_columns([
                    pl.lit(dataset_name).alias('dataset'),
                    pl.lit(args.scenario).alias('scenario'),
                ])
                dataset_results.append(fc_results)

        if not args.skip_progres:
            pg_raw, pg_results = run_progres_benchmark(
                query_list,
                lookup_list,
                query_pdb_dir,
                lookup_pdb_dir,
                args.labels_file,
                args.output_dir,
                device=args.progres_device,
                k=args.k,
            )
            if pg_results is not None:
                # Save raw results with dataset suffix
                if pg_raw is not None and len(pg_raw) > 0:
                    output_file = args.output_dir / f"progres_results_{dataset_name.lower()}.tsv"
                    pg_raw.write_csv(output_file, separator='\t')
                    logger.info(f"Saved Progres raw results to {output_file}")

                pg_results = pg_results.with_columns([
                    pl.lit(dataset_name).alias('dataset'),
                    pl.lit(args.scenario).alias('scenario'),
                ])
                dataset_results.append(pg_results)

        all_results.extend(dataset_results)

    # Save results to structure-specific summary file
    if all_results:
        df_summary = pl.concat(all_results)
        summary_file = args.output_dir / "summary_structure.tsv"

        # Append to existing structure summary if it exists
        if summary_file.exists():
            existing_df = pl.read_csv(summary_file, separator='\t')
            # Remove any existing results for these dataset/scenario combinations to avoid duplicates
            if 'dataset' in existing_df.columns and 'scenario' in existing_df.columns:
                # Remove rows matching any of the datasets we just ran with this scenario
                mask = pl.lit(True)
                for dataset_config in datasets_to_run:
                    dataset_mask = (pl.col('dataset') == dataset_config['name']) & (pl.col('scenario') == args.scenario)
                    mask = mask & ~dataset_mask
                existing_df = existing_df.filter(mask)
            elif 'dataset' in existing_df.columns:
                # Remove rows matching any of the datasets we just ran
                mask = pl.lit(True)
                for dataset_config in datasets_to_run:
                    mask = mask & (pl.col('dataset') != dataset_config['name'])
                existing_df = existing_df.filter(mask)
            # Use diagonal_relaxed to handle schema differences
            df_summary = pl.concat([existing_df, df_summary], how='diagonal_relaxed')

        df_summary.write_csv(summary_file, separator='\t')

        logger.info("\n" + "="*70)
        logger.info("Structure Classification Benchmark Summary")
        logger.info("="*70)
        logger.info(f"\n{df_summary}")
        logger.info(f"\nResults saved to: {summary_file}")
    else:
        logger.warning("No results to save")


if __name__ == "__main__":
    main()
