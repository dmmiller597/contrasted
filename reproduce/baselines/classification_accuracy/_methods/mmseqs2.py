"""MMseqs2 method implementation."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import polars as pl

from reproduce.baselines.classification_accuracy.shared import extract_domain_id_from_header, load_labels_dict


def parse_fasta(fasta_path: Path, id_extractor: Callable[[str], str] | None = None) -> dict[str, str]:
    if id_extractor is None:
        id_extractor = extract_domain_id_from_header

    sequences = {}
    current_id = None
    current_seq = []

    with open(fasta_path) as f:
        for line in f:
            if line.startswith(">"):
                if current_id is not None:
                    sequences[current_id] = "".join(current_seq)
                current_id = id_extractor(line.strip())
                current_seq = []
            else:
                current_seq.append(line.strip())
        if current_id is not None:
            sequences[current_id] = "".join(current_seq)

    return sequences


def run_mmseqs2_benchmark(
    query_fasta: Path,
    lookup_fasta: Path,
    labels_file: Path,
    sensitivity: float = 7.5,
    min_seq_id: float = 0.0,
    k: int = 1,
) -> tuple[pl.DataFrame | None, float, int]:
    if shutil.which("mmseqs") is None:
        return None, 0.0, 0

    start_time = time.time()
    id_to_sf = load_labels_dict(labels_file)

    all_query_ids = list(parse_fasta(query_fasta).keys())
    n_total_queries = len(all_query_ids)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        query_db = tmp_path / "queryDB"
        lookup_db = tmp_path / "lookupDB"
        result_db = tmp_path / "resultDB"

        for db, fasta in [(query_db, query_fasta), (lookup_db, lookup_fasta)]:
            result = subprocess.run(
                ["mmseqs", "createdb", str(fasta), str(db)],
                capture_output=True,
                text=True,
            )
            if result.returncode != 0:
                return None, 0.0, n_total_queries

        result = subprocess.run(
            [
                "mmseqs",
                "search",
                str(query_db),
                str(lookup_db),
                str(result_db),
                str(tmp_path / "tmp"),
                "-s",
                str(sensitivity),
                "--max-seqs",
                str(k),
                "-a",
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            return None, 0.0, n_total_queries

        alignments_file = tmp_path / "alignments.tsv"
        result = subprocess.run(
            [
                "mmseqs",
                "convertalis",
                str(query_db),
                str(lookup_db),
                str(result_db),
                str(alignments_file),
                "--format-output",
                "query,target,fident,alnlen,mismatch,gapopen,qstart,qend,tstart,tend,evalue,bits",
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            return None, 0.0, n_total_queries

        hits_by_query = {}
        if alignments_file.exists() and alignments_file.stat().st_size > 0:
            df_mmseqs = pl.read_csv(alignments_file, separator="\t", has_header=False)
            cols = [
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
            df_mmseqs = df_mmseqs.rename({f"column_{i+1}": c for i, c in enumerate(cols)})

            for query_name in df_mmseqs["query"].unique().to_list():
                group = df_mmseqs.filter(pl.col("query") == query_name)
                top_hit = group.sort("bits", descending=True).head(1).row(0, named=True)

                if min_seq_id > 0 and top_hit["fident"] < min_seq_id:
                    continue

                query_id = extract_domain_id_from_header(str(query_name))
                target_id = extract_domain_id_from_header(str(top_hit["target"]))
                target_sf = id_to_sf.get(target_id, "")

                hits_by_query[query_id] = {
                    "target_id": target_id,
                    "predicted_sf": target_sf if target_sf else "unknown",
                    "evalue": top_hit["evalue"],
                    "bits": top_hit["bits"],
                    "fident": top_hit["fident"],
                }

        results = []
        for query_id in all_query_ids:
            query_sf = id_to_sf.get(query_id, "")
            if not query_sf:
                continue

            if query_id in hits_by_query:
                hit = hits_by_query[query_id]
                results.append(
                    {
                        "query_id": query_id,
                        "target_id": hit["target_id"],
                        "true_sf": query_sf,
                        "predicted_sf": hit["predicted_sf"],
                        "evalue": hit["evalue"],
                        "bits": hit["bits"],
                        "fident": hit["fident"],
                    }
                )
            else:
                results.append(
                    {
                        "query_id": query_id,
                        "target_id": "no_hit",
                        "true_sf": query_sf,
                        "predicted_sf": "no_hit",
                        "evalue": float("inf"),
                        "bits": 0.0,
                        "fident": 0.0,
                    }
                )

    runtime = time.time() - start_time
    return (pl.DataFrame(results) if results else None), runtime, n_total_queries
