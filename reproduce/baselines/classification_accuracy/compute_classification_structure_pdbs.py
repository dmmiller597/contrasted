#!/usr/bin/env python
"""Structure classification using Foldseek + Progres on PDB overlap subsets."""
from __future__ import annotations

import argparse
import logging
import os
import shutil
import subprocess
import sys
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
if str(project_root) not in os.sys.path:
    os.sys.path.insert(0, str(project_root))

from analysis.lib._utils import (  # noqa: E402
    compute_classification_metrics,
    extract_domain_id_from_pdb_name,
    get_device,
    load_contrasted_model,
    load_domain_ids_from_fasta,
    load_labels_dict,
    load_pt_embeddings,
)
from contrasted.search import search_numpy  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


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


def build_pdb_mapping(pdb_dir: Path) -> dict[str, Path]:
    """Build mapping from domain ID (upper) to PDB file path."""
    mapping: dict[str, Path] = {}
    for pdb_file in pdb_dir.iterdir():
        if not pdb_file.is_file() or pdb_file.name.startswith("."):
            continue
        if pdb_file.suffix.lower() == ".pdb":
            key = pdb_file.stem
        else:
            key = pdb_file.name
        mapping[key] = pdb_file
    return mapping


def filter_ids_with_pdbs(ids: list[str], pdb_map: dict[str, Path]) -> list[str]:
    """Return IDs that have available PDBs in pdb_map."""
    pdb_ids = set(pdb_map.keys())
    filtered = [domain_id for domain_id in ids if domain_id in pdb_ids]
    return filtered


def write_pdb_subset(ids: list[str], pdb_map: dict[str, Path], out_dir: Path) -> None:
    """Create PDB subset directory via symlinks."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for domain_id in ids:
        src = pdb_map[domain_id].resolve()
        dest = out_dir / f"{domain_id}.pdb"
        if dest.is_symlink() and not dest.exists():
            dest.unlink()
        if dest.exists():
            continue
        try:
            dest.symlink_to(src)
        except FileExistsError:
            continue
        except OSError:
            shutil.copy2(src, dest)


def run_foldseek(
    query_dir: Path,
    lookup_dir: Path,
    labels_file: Path,
    output_dir: Path,
    dataset: str,
    foldseek_bin: Path,
    sensitivity: float,
    k: int,
    min_tmscore: float,
) -> pl.DataFrame | None:
    """Run Foldseek benchmark on query vs lookup."""
    if not foldseek_bin.exists():
        logger.error(f"Foldseek binary not found: {foldseek_bin}")
        return None

    start_time = time.time()
    id_to_sf = load_labels_dict(labels_file)

    query_pdbs = list(query_dir.glob("*.pdb"))
    lookup_pdbs = list(lookup_dir.glob("*.pdb"))
    n_total_queries = len(query_pdbs)

    if n_total_queries == 0 or len(lookup_pdbs) == 0:
        logger.warning("Not enough PDB files for Foldseek. Skipping.")
        return None

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        query_db = tmp_path / "queryDB"
        lookup_db = tmp_path / "lookupDB"
        results_db = tmp_path / "resultsDB"

        logger.info("Creating Foldseek databases...")
        cmd = [str(foldseek_bin), "createdb", str(query_dir), str(query_db)]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            logger.error(f"Foldseek createdb failed: {result.stderr}")
            return None

        cmd = [str(foldseek_bin), "createdb", str(lookup_dir), str(lookup_db)]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            logger.error(f"Foldseek createdb failed: {result.stderr}")
            return None

        logger.info(f"Running Foldseek search (sensitivity={sensitivity})...")
        cmd = [
            str(foldseek_bin),
            "search",
            str(query_db),
            str(lookup_db),
            str(results_db),
            str(tmp_path / "tmp"),
            "-s",
            str(sensitivity),
            "--max-seqs",
            str(k),
            "-a",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            logger.error(f"Foldseek search failed: {result.stderr}")
            return None

        alignments_file = tmp_path / "alignments.tsv"
        cmd = [
            str(foldseek_bin),
            "convertalis",
            str(query_db),
            str(lookup_db),
            str(results_db),
            str(alignments_file),
            "--format-output",
            "query,target,fident,alnlen,mismatch,gapopen,qstart,qend,tstart,tend,evalue,bits,qtmscore,ttmscore",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            logger.error(f"Foldseek convertalis failed: {result.stderr}")
            return None

        if not alignments_file.exists() or alignments_file.stat().st_size == 0:
            logger.warning("Foldseek alignments file missing or empty.")
            return None

        df = pl.read_csv(alignments_file, separator="\t", has_header=False)
        if len(df.columns) >= 14:
            df = df.rename(
                {
                    f"column_{i+1}": name
                    for i, name in enumerate(
                        [
                            "query",
                            "target",
                            "fident",
                            "alnlen",
                            "mismatch",
                            "gapopen",
                            "qstart",
                            "qend",
                            "tstart",
                            "tend",
                            "evalue",
                            "bits",
                            "qtmscore",
                            "ttmscore",
                        ]
                    )
                }
            )
        else:
            df = df.rename(
                {
                    f"column_{i+1}": name
                    for i, name in enumerate(
                        [
                            "query",
                            "target",
                            "fident",
                            "alnlen",
                            "mismatch",
                            "gapopen",
                            "qstart",
                            "qend",
                            "tstart",
                            "tend",
                            "evalue",
                            "bits",
                        ]
                    )
                }
            ).with_columns(
                [
                    pl.lit(0.0).alias("qtmscore"),
                    pl.lit(0.0).alias("ttmscore"),
                ]
            )

        df = df.with_columns(
            pl.max_horizontal(["qtmscore", "ttmscore"]).alias("tmscore")
        )
        if min_tmscore > 0.0:
            df = df.filter(pl.col("tmscore") >= min_tmscore)

        top_hits = df.sort("bits", descending=True).group_by("query").head(1)

        results = []
        for row in top_hits.iter_rows(named=True):
            query_id = extract_domain_id_from_pdb_name(str(row["query"]))
            target_id = extract_domain_id_from_pdb_name(str(row["target"]))
            query_sf = id_to_sf.get(query_id, "")
            target_sf = id_to_sf.get(target_id, "")
            if not query_sf:
                continue
            results.append(
                {
                    "query_id": query_id,
                    "target_id": target_id,
                    "predicted_sf": target_sf if target_sf else "unknown",
                    "true_sf": query_sf,
                    "evalue": row.get("evalue", 0.0),
                    "bits": row.get("bits", 0.0),
                    "fident": row.get("fident", 0.0),
                    "tmscore": row.get("tmscore", 0.0),
                }
            )

    if not results:
        logger.warning("No Foldseek results found after parsing")
        return None

    runtime = time.time() - start_time
    df_results = pl.DataFrame(results)
    metrics_df = compute_classification_metrics(
        df_results, "Foldseek", n_total_queries=n_total_queries, runtime_seconds=runtime
    )
    if metrics_df is not None:
        metrics_df = metrics_df.with_columns([pl.lit(dataset).alias("dataset")])

    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / f"foldseek_results_{dataset.lower()}.tsv"
    df_results.write_csv(raw_path, separator="\t")
    logger.info(f"Saved Foldseek raw results to {raw_path}")

    return metrics_df


def run_progres(
    query_dir: Path,
    lookup_dir: Path,
    labels_file: Path,
    output_dir: Path,
    dataset: str,
    device: str,
    k: int,
) -> pl.DataFrame | None:
    """Run Progres benchmark on query vs lookup."""
    try:
        import progres as pg
    except ImportError:
        logger.error("Progres not installed. Install with: uv pip install progres")
        return None

    id_to_sf = load_labels_dict(labels_file)

    query_pdbs = list(query_dir.glob("*.pdb"))
    lookup_pdbs = list(lookup_dir.glob("*.pdb"))
    n_total_queries = len(query_pdbs)

    if n_total_queries == 0 or len(lookup_pdbs) == 0:
        logger.warning("Not enough PDB files for Progres. Skipping.")
        return None

    # Honour the requested device literally. "cpu" must stay CPU: Progres uses
    # sparse ops that are unimplemented on MPS and would fail every embed.
    torch_device = torch.device(device)
    logger.info("Progres device: %s", torch_device)

    output_dir.mkdir(parents=True, exist_ok=True)
    lookup_npz = output_dir / f"progres_lookup_embeddings_{dataset.lower()}.npz"
    lookup_ids = [pdb_path.stem for pdb_path in lookup_pdbs]

    lookup_embeddings_norm = None
    if lookup_npz.exists():
        try:
            cached = np.load(lookup_npz, allow_pickle=True)
            cached_ids = cached["ids"].astype(str).tolist()
            if len(cached_ids) == len(lookup_ids) and set(cached_ids) == set(lookup_ids):
                lookup_embeddings_norm = cached["embeddings"].astype(np.float32)
                logger.info(f"Reusing cached Progres lookup embeddings from {lookup_npz}")
            else:
                logger.warning(
                    "Cached Progres embeddings do not match lookup IDs; re-embedding."
                )
        except Exception as e:
            logger.warning(f"Failed to load cached Progres embeddings: {e}")

    if lookup_embeddings_norm is None:
        logger.info("Loading Progres model...")
        model = pg.load_trained_model(str(torch_device))

        logger.info(f"Embedding {len(lookup_pdbs)} lookup structures with Progres...")
        lookup_embeddings_list = []
        lookup_ids = []
        for pdb_path in tqdm(lookup_pdbs, desc="Embedding lookup structures"):
            try:
                embedding = pg.embed_structure(
                    str(pdb_path), fileformat="pdb", device=str(torch_device), model=model
                )
            except Exception as e:
                logger.debug(f"Failed to embed lookup {pdb_path.name}: {e}")
                continue
            embedding_np = embedding.cpu().numpy().astype(np.float32)
            if embedding_np.ndim > 1:
                embedding_np = embedding_np.flatten()
            lookup_embeddings_list.append(embedding_np)
            lookup_ids.append(pdb_path.stem)

        if not lookup_embeddings_list:
            logger.warning("No valid lookup embeddings generated. Skipping Progres.")
            return None

        lookup_embeddings = np.vstack(lookup_embeddings_list).astype(np.float32)
        norms = np.linalg.norm(lookup_embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        lookup_embeddings_norm = lookup_embeddings / norms
        np.savez(
            lookup_npz,
            embeddings=lookup_embeddings_norm.astype(np.float32),
            ids=np.array(lookup_ids),
        )
        logger.info(f"Saved Progres lookup embeddings to {lookup_npz}")

    logger.info(f"Processing {len(query_pdbs)} query structures...")
    results = []
    for pdb_path in tqdm(query_pdbs, desc="Processing queries"):
        try:
            query_embedding = pg.embed_structure(
                str(pdb_path), fileformat="pdb", device=str(torch_device), model=model
            )
        except Exception as e:
            logger.debug(f"Error processing query {pdb_path.name}: {e}")
            continue
        query_emb_np = query_embedding.cpu().numpy().astype(np.float32)
        if query_emb_np.ndim > 1:
            query_emb_np = query_emb_np.flatten()

        query_norm = np.linalg.norm(query_emb_np)
        if query_norm == 0:
            continue
        query_emb_norm = query_emb_np / query_norm

        similarities = query_emb_norm @ lookup_embeddings_norm.T
        top_k_indices = np.argsort(similarities)[::-1][:k]
        top_idx = top_k_indices[0]

        query_id = pdb_path.stem
        target_id = lookup_ids[top_idx]
        query_sf = id_to_sf.get(query_id, "")
        target_sf = id_to_sf.get(target_id, "")
        if not query_sf:
            continue

        results.append(
            {
                "query_id": query_id,
                "target_id": target_id,
                "predicted_sf": target_sf if target_sf else "unknown",
                "true_sf": query_sf,
                "similarity": float(similarities[top_idx]),
            }
        )

    if not results:
        logger.warning("No Progres results found after processing")
        return None

    runtime = None
    df_results = pl.DataFrame(results)
    metrics_df = compute_classification_metrics(
        df_results, "Progres", n_total_queries=n_total_queries, runtime_seconds=runtime
    )
    if metrics_df is not None:
        metrics_df = metrics_df.with_columns([pl.lit(dataset).alias("dataset")])

    raw_path = output_dir / f"progres_results_{dataset.lower()}.tsv"
    df_results.write_csv(raw_path, separator="\t")
    logger.info(f"Saved Progres raw results to {raw_path}")

    return metrics_df


def run_foldclass(
    query_dir: Path,
    lookup_dir: Path,
    labels_file: Path,
    output_dir: Path,
    dataset: str,
    k: int,
    min_cos: float,
    min_tm: float,
    min_cov: float,
    device: str,
    skip_tmalign: bool,
    foldclass_db_root: Path,
) -> pl.DataFrame | None:
    """Run Foldclass benchmark on query vs lookup."""
    start_time = time.time()
    logger.info("Running Foldclass benchmark...")

    merizo_search_root = Path("analysis/tools/merizo_search")
    if merizo_search_root.exists() and str(merizo_search_root) not in sys.path:
        sys.path.insert(0, str(merizo_search_root))

    try:
        from merizo_search.programs.Foldclass.dbsearch import run_dbsearch
        from merizo_search.programs.Foldclass.makedb import run_createdb
    except ImportError as e:
        logger.error(f"Failed to import Foldclass modules: {e}")
        logger.error("Make sure merizo_search is available under analysis/tools/merizo_search")
        return None

    id_to_sf = load_labels_dict(labels_file)

    query_pdbs = list(query_dir.glob("*.pdb"))
    lookup_pdbs = list(lookup_dir.glob("*.pdb"))
    n_total_queries = len(query_pdbs)

    if n_total_queries == 0 or len(lookup_pdbs) == 0:
        logger.warning("Not enough PDB files for Foldclass. Skipping.")
        return None

    foldclass_db_root.mkdir(parents=True, exist_ok=True)
    db_prefix = foldclass_db_root / f"{dataset.lower()}_train"
    db_pt = db_prefix.with_suffix(".pt")
    db_idx = db_prefix.with_suffix(".index")

    if db_pt.exists() and db_idx.exists():
        logger.info(f"Reusing Foldclass database: {db_prefix}")
    else:
        logger.info(f"Creating Foldclass database from {len(lookup_pdbs)} lookup PDBs...")
        try:
            run_createdb(pdb_files=str(lookup_dir), out_db=str(db_prefix), device=device)
        except Exception as e:
            logger.error(f"Foldclass database creation failed: {e}")
            return None
        if not (db_pt.exists() and db_idx.exists()):
            logger.error("Foldclass database files were not created successfully")
            return None

    # Honour the requested device literally (same rationale as Progres).
    torch_device = torch.device(device)
    logger.info("Foldclass device: %s", torch_device)

    detected_chains = []
    valid_pdbs: list[Path] = []
    for pdb in query_pdbs:
        try:
            chains_found = set()
            has_spaces = False
            has_atoms = False
            with pdb.open() as handle:
                for line in handle:
                    if line[:4] == "ATOM" and line[12:16] == " CA ":
                        has_atoms = True
                        if len(line) > 21:
                            chain = line[21]
                            if chain == " ":
                                has_spaces = True
                            elif chain.isprintable():
                                chains_found.add(chain)
            if not has_atoms:
                logger.warning(f"PDB {pdb.name} has no CA atoms, skipping")
                continue
            chain_id = sorted(chains_found)[0] if chains_found else (" " if has_spaces else "A")
            detected_chains.append(chain_id)
            valid_pdbs.append(pdb)
        except Exception as e:
            logger.warning(f"Error processing {pdb.name}: {e}, using 'A'")
            detected_chains.append("A")
            valid_pdbs.append(pdb)

    query_pdbs = valid_pdbs
    if not query_pdbs:
        logger.warning("No valid query PDBs after chain detection. Skipping Foldclass.")
        return None

    chain_counts = Counter(detected_chains)
    logger.info(f"Detected chain IDs: {dict(chain_counts.most_common(10))}")
    pdb_chain_str = ",".join(detected_chains) if detected_chains else "A"

    with tempfile.TemporaryDirectory() as tmpdir:
        search_tmp = Path(tmpdir) / "search_tmp"
        search_tmp.mkdir(parents=True, exist_ok=True)

        query_pdb_paths = [str(pdb) for pdb in query_pdbs]
        batch_size = max(50, len(query_pdb_paths) // 10 or 1)
        accumulated_results = []

        with tqdm(total=len(query_pdb_paths), desc="Foldclass search", unit="query") as pbar:
            for batch_start in range(0, len(query_pdb_paths), batch_size):
                batch_end = min(batch_start + batch_size, len(query_pdb_paths))
                batch_paths = query_pdb_paths[batch_start:batch_end]
                batch_chains = pdb_chain_str.split(",")[batch_start:batch_end]
                batch_chain_str = ",".join(batch_chains) if batch_chains else "A"

                try:
                    batch_results, _ = run_dbsearch(
                        inputs=batch_paths,
                        db_name=str(db_prefix),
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
                        search_type="IP",
                        skip_tmalign=skip_tmalign,
                    )
                    accumulated_results.extend(batch_results)
                except Exception as e:
                    logger.warning(
                        "Foldclass batch %d-%d failed (%s); retrying per-query",
                        batch_start,
                        batch_end,
                        e,
                    )
                    for qi, (qpath, qchain) in enumerate(
                        zip(batch_paths, batch_chains or ["A"] * len(batch_paths))
                    ):
                        try:
                            one_results, _ = run_dbsearch(
                                inputs=[qpath],
                                db_name=str(db_prefix),
                                tmp=str(search_tmp / f"q{batch_start + qi}"),
                                device=torch_device,
                                topk=k,
                                fastmode=False,
                                threads=-1,
                                mincos=min_cos,
                                mintm=min_tm,
                                mincov=min_cov,
                                inputs_are_ca=False,
                                pdb_chain=qchain,
                                search_batchsize=262144,
                                search_type="IP",
                                skip_tmalign=skip_tmalign,
                            )
                            accumulated_results.extend(one_results)
                        except Exception as qe:
                            logger.warning("Foldclass query failed %s: %s", qpath, qe)
                pbar.update(len(batch_paths))

    results = []
    for query_results in accumulated_results:
        if not query_results or 0 not in query_results:
            continue
        hit = query_results[0]
        query_id = extract_domain_id_from_pdb_name(str(hit.get("query", "")))
        target_id = extract_domain_id_from_pdb_name(str(hit.get("target", "")))
        query_sf = id_to_sf.get(query_id, "")
        target_sf = id_to_sf.get(target_id, "")
        if not query_sf or not target_sf:
            continue

        tmalign_output = hit.get("tmalign_output")
        if tmalign_output:
            tmscore = max(tmalign_output.get("qtm", 0.0), tmalign_output.get("ttm", 0.0))
        else:
            tmscore = 0.0

        results.append(
            {
                "query_id": query_id,
                "target_id": target_id,
                "predicted_sf": target_sf,
                "true_sf": query_sf,
                "emb_score": float(hit.get("score", 0.0)),
                "tmscore": tmscore,
            }
        )

    if not results:
        logger.warning("No Foldclass results found after parsing")
        return None

    runtime = time.time() - start_time
    df_results = pl.DataFrame(results)
    metrics_df = compute_classification_metrics(
        df_results, "Foldclass", n_total_queries=n_total_queries, runtime_seconds=runtime
    )
    if metrics_df is not None:
        metrics_df = metrics_df.with_columns([pl.lit(dataset).alias("dataset")])

    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / f"foldclass_results_{dataset.lower()}.tsv"
    df_results.write_csv(raw_path, separator="\t")
    logger.info(f"Saved Foldclass raw results to {raw_path}")

    return metrics_df


def run_contrasted(
    query_ids: list[str],
    lookup_ids: list[str],
    model_path: Path,
    embedding_dir: Path,
    labels_file: Path,
    output_dir: Path,
    dataset: str,
    distance_cutoff: float,
    batch_size: int,
) -> pl.DataFrame | None:
    """Run Contrasted model benchmark on overlap IDs."""
    if not model_path.exists():
        logger.error(f"Model checkpoint not found: {model_path}")
        return None

    if not embedding_dir.exists():
        logger.error(f"Embedding directory not found: {embedding_dir}")
        return None

    start_time = time.time()
    id_to_sf = load_labels_dict(labels_file)

    device = get_device()

    logger.info(f"Using device: {device}")
    logger.info(f"Loading model from {model_path}")

    model = load_contrasted_model(model_path, device)

    logger.info(f"Loading embeddings from {embedding_dir}")
    embeddings_all, _, ids, _ = load_pt_embeddings(embedding_dir)

    id_to_idx = {domain_id: i for i, domain_id in enumerate(ids)}
    lookup_indices = [id_to_idx[did] for did in lookup_ids if did in id_to_idx]
    query_indices = [id_to_idx[did] for did in query_ids if did in id_to_idx]

    logger.info(
        "Found %d lookup embeddings, %d query embeddings",
        len(lookup_indices),
        len(query_indices),
    )

    if not lookup_indices or not query_indices:
        logger.warning("Not enough embeddings found. Skipping Contrasted.")
        return None

    def project_array(embeddings: np.ndarray, desc: str) -> np.ndarray:
        projected_list = []
        for start in tqdm(range(0, len(embeddings), batch_size), desc=desc):
            batch = torch.from_numpy(embeddings[start : start + batch_size]).to(device)
            with torch.no_grad():
                projected = model(batch).cpu().numpy()
            projected_list.append(projected)
        return np.vstack(projected_list).astype(np.float32)

    lookup_embeddings = project_array(
        embeddings_all[lookup_indices],
        desc="Projecting lookup embeddings",
    )
    lookup_domain_ids = [ids[i] for i in lookup_indices]
    lookup_norms = np.linalg.norm(lookup_embeddings, axis=1, keepdims=True)
    lookup_embeddings_norm = lookup_embeddings / (lookup_norms + 1e-8)

    query_embeddings = project_array(
        embeddings_all[query_indices],
        desc="Projecting query embeddings",
    )
    query_domain_ids = [ids[i] for i in query_indices]

    results = []
    n_total_queries = len(query_domain_ids)
    for query_id, query_emb in tqdm(
        zip(query_domain_ids, query_embeddings),
        desc="Processing queries",
        total=len(query_domain_ids),
    ):
        query_emb = query_emb.reshape(1, -1)
        query_norm = np.linalg.norm(query_emb, axis=1, keepdims=True)
        query_emb_norm = query_emb / (query_norm + 1e-8)

        similarities, indices = search_numpy(
            query_emb_norm, lookup_embeddings_norm, 1, device=device
        )
        distances = 1.0 - similarities[0]
        top_idx = indices[0][0]
        top_distance = distances[0]

        if top_distance > distance_cutoff:
            continue

        top_domain_id = lookup_domain_ids[top_idx]
        query_sf = id_to_sf.get(query_id, "")
        top_sf = id_to_sf.get(top_domain_id, "")

        if query_sf:
            results.append(
                {
                    "query_id": query_id,
                    "target_id": top_domain_id,
                    "predicted_sf": top_sf if top_sf else "unknown",
                    "true_sf": query_sf,
                    "distance": float(top_distance),
                }
            )

    if not results:
        logger.warning("No Contrasted results found")
        return None

    runtime = time.time() - start_time
    df_results = pl.DataFrame(results)
    metrics_df = compute_classification_metrics(
        df_results, "Contrasted", n_total_queries=n_total_queries, runtime_seconds=runtime
    )
    if metrics_df is not None:
        metrics_df = metrics_df.with_columns([pl.lit(dataset).alias("dataset")])

    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / f"contrasted_results_{dataset.lower()}.tsv"
    df_results.write_csv(raw_path, separator="\t")
    logger.info(f"Saved Contrasted raw results to {raw_path}")

    return metrics_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark Foldseek + Progres on S35 PDB overlap"
    )
    parser.add_argument(
        "--train_fasta",
        type=Path,
        default=Path("data/S35_random_split_c123/train.fasta"),
        help="Train FASTA file",
    )
    parser.add_argument(
        "--test_fasta",
        type=Path,
        default=Path("data/S35_random_split_c123/test.fasta"),
        help="Test FASTA file",
    )
    parser.add_argument(
        "--pdb_dir",
        type=Path,
        default=Path("data/structure-data/cath_v4_4_0.dompdb_s100/pdb"),
        help="Directory with PDB files",
    )
    parser.add_argument(
        "--labels_file",
        type=Path,
        default=Path("data/cath-domain-sf-list.txt"),
        help="Labels file",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("outputs/classification_accuracy/S35_c123"),
        help="Output directory",
    )
    parser.add_argument("--dataset", type=str, default="S35")
    parser.add_argument("--k", type=int, default=1)

    parser.add_argument(
        "--foldseek_bin",
        type=Path,
        default=Path("analysis/tools/foldseek"),
        help="Path to Foldseek binary",
    )
    parser.add_argument("--foldseek_sensitivity", type=float, default=7.5)
    parser.add_argument("--min_tmscore", type=float, default=0.0)

    parser.add_argument(
        "--progres_device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda", "mps"],
        help="Device for Progres (cpu=auto-detect CUDA→MPS→CPU)",
    )

    parser.add_argument("--skip_foldseek", action="store_true")
    parser.add_argument("--skip_progres", action="store_true")
    parser.add_argument("--skip_contrasted", action="store_true")
    parser.add_argument("--skip_foldclass", action="store_true")

    parser.add_argument(
        "--model_path",
        type=Path,
        default=Path("checkpoints/s35-c123-proxy.ckpt"),
        help="Contrasted model checkpoint",
    )
    parser.add_argument(
        "--foldclass_min_cos",
        type=float,
        default=0.5,
        help="Minimum cosine similarity for Foldclass",
    )
    parser.add_argument(
        "--foldclass_min_tm",
        type=float,
        default=0.5,
        help="Minimum TM-score for Foldclass",
    )
    parser.add_argument(
        "--foldclass_min_cov",
        type=float,
        default=0.7,
        help="Minimum coverage for Foldclass",
    )
    parser.add_argument(
        "--foldclass_device",
        type=str,
        default="cpu",
        help="Device for Foldclass (cpu=auto-detect CUDA→MPS→CPU)",
    )
    parser.add_argument(
        "--foldclass_skip_tmalign",
        action="store_true",
        help="Skip TM-align in Foldclass",
    )
    parser.add_argument(
        "--foldclass_db_root",
        type=Path,
        default=Path("data/structure-data/foldclass_dbs"),
        help="Root directory for cached Foldclass databases",
    )
    parser.add_argument(
        "--embedding_dir",
        type=Path,
        default=Path("data/cath-domain-seqs-S100-prostt5"),
        help="Embedding directory",
    )
    parser.add_argument(
        "--distance_cutoff",
        type=float,
        default=1.0,
        help="Distance cutoff for Contrasted",
    )
    parser.add_argument("--batch_size", type=int, default=2048)

    args = parser.parse_args()

    if not args.train_fasta.exists() or not args.test_fasta.exists():
        raise FileNotFoundError("Train/test FASTA files not found.")

    if not args.pdb_dir.exists():
        raise FileNotFoundError(f"PDB directory not found: {args.pdb_dir}")

    pdb_map = build_pdb_mapping(args.pdb_dir)
    logger.info(f"Found {len(pdb_map)} PDB files in {args.pdb_dir}")

    train_ids = load_domain_ids_from_fasta(args.train_fasta)
    test_ids = load_domain_ids_from_fasta(args.test_fasta)

    train_overlap = filter_ids_with_pdbs(train_ids, pdb_map)
    test_overlap = filter_ids_with_pdbs(test_ids, pdb_map)

    logger.info(
        "Overlap with PDBs: train %d/%d, test %d/%d",
        len(train_overlap),
        len(train_ids),
        len(test_overlap),
        len(test_ids),
    )

    work_dir = args.output_dir / "pdb_subsets"
    query_dir = work_dir / "query_pdbs"
    lookup_dir = work_dir / "lookup_pdbs"

    write_pdb_subset(test_overlap, pdb_map, query_dir)
    write_pdb_subset(train_overlap, pdb_map, lookup_dir)

    metrics = []
    if not args.skip_foldseek:
        foldseek_metrics = run_foldseek(
            query_dir=query_dir,
            lookup_dir=lookup_dir,
            labels_file=args.labels_file,
            output_dir=args.output_dir,
            dataset=args.dataset,
            foldseek_bin=args.foldseek_bin,
            sensitivity=args.foldseek_sensitivity,
            k=args.k,
            min_tmscore=args.min_tmscore,
        )
        if foldseek_metrics is not None:
            metrics.append(add_overall_accuracy_ci(foldseek_metrics))

    if not args.skip_progres:
        progres_metrics = run_progres(
            query_dir=query_dir,
            lookup_dir=lookup_dir,
            labels_file=args.labels_file,
            output_dir=args.output_dir,
            dataset=args.dataset,
            device=args.progres_device,
            k=args.k,
        )
        if progres_metrics is not None:
            metrics.append(add_overall_accuracy_ci(progres_metrics))

    if not args.skip_foldclass:
        foldclass_metrics = run_foldclass(
            query_dir=query_dir,
            lookup_dir=lookup_dir,
            labels_file=args.labels_file,
            output_dir=args.output_dir,
            dataset=args.dataset,
            k=args.k,
            min_cos=args.foldclass_min_cos,
            min_tm=args.foldclass_min_tm,
            min_cov=args.foldclass_min_cov,
            device=args.foldclass_device,
            skip_tmalign=args.foldclass_skip_tmalign,
            foldclass_db_root=args.foldclass_db_root,
        )
        if foldclass_metrics is not None:
            metrics.append(add_overall_accuracy_ci(foldclass_metrics))

    if not args.skip_contrasted:
        contrasted_metrics = run_contrasted(
            query_ids=test_overlap,
            lookup_ids=train_overlap,
            model_path=args.model_path,
            embedding_dir=args.embedding_dir,
            labels_file=args.labels_file,
            output_dir=args.output_dir,
            dataset=args.dataset,
            distance_cutoff=args.distance_cutoff,
            batch_size=args.batch_size,
        )
        if contrasted_metrics is not None:
            metrics.append(add_overall_accuracy_ci(contrasted_metrics))

    if metrics:
        df_summary = pl.concat(metrics, how="diagonal_relaxed")
        summary_file = args.output_dir / "summary_structure.tsv"
        if summary_file.exists():
            existing = pl.read_csv(summary_file, separator="\t")
            if "method" in existing.columns and "dataset" in existing.columns:
                methods = set(df_summary["method"].unique().to_list())
                existing = existing.filter(
                    ~(pl.col("method").is_in(list(methods)) & (pl.col("dataset") == args.dataset))
                )
            df_summary = pl.concat([existing, df_summary], how="diagonal_relaxed")
        df_summary.write_csv(summary_file, separator="\t")
        logger.info(f"Summary saved to {summary_file}")
    else:
        logger.warning("No results to save")


if __name__ == "__main__":
    main()
