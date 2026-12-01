#!/usr/bin/env python3
"""Verify the locked S20 predictions and benchmark CPU inference in child processes.

Run from the repository with the canonical assets available. Set --baseline-src
to the src directory of the pre-release checkout to also measure the original,
unstreamed fp16 annotation on the same machine.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[3]
STORE = "data/embeddings/cath-s100-aa3di-concat-s20"
SPLIT = "data/cath_s20_split"
HEAD = "checkpoints/production/aa3di_s20_seed40_head.pt"
INDEX = "checkpoints/cath_s95_index.pt"
S100_FASTA = "data/cath-domain-seqs-S100-v4_4.fasta"
FIXTURES = ROOT / "tests/fixtures/s20"


def verify(root, threads):
    import numpy as np
    import torch

    from contrasted.annotate import knn_vote
    from contrasted.data import (
        EmbeddingStore,
        load_domain_ids_from_fasta,
        load_domain_lengths_from_fasta,
    )
    from contrasted.data_home import locate
    from contrasted.projection import ProjectionHead, project
    from contrasted.search import VectorIndex

    torch.set_num_threads(threads)
    split = root / SPLIT
    store = EmbeddingStore.from_dir(root / STORE, require_labels=True)
    query_ids = load_domain_ids_from_fasta(split / "test.fasta")
    train_ids = load_domain_ids_from_fasta(split / "train.fasta")
    query_lengths = load_domain_lengths_from_fasta(split / "test.fasta")
    train_set = set((split / "train_ids.txt").read_text().split())
    assert len(query_ids) == 1028 and len(train_set) == len(train_ids) == 116301
    assert train_set == set(train_ids)
    labels = store.labels
    sf = store.idx_to_label
    assert labels is not None and sf is not None

    head = ProjectionHead.load(locate(root / HEAD, kind="Projection head"))
    assert (head.input_dim, head.hidden_dim, head.output_dim) == (2048, 512, 128)
    query_rows = [store.id_to_idx[did] for did in query_ids]
    queries = project(head, store.embeddings, query_rows, desc=None)
    truth = [sf[labels[row]] for row in query_rows]
    prod = VectorIndex.load(locate(root / INDEX, kind="Vector index"))
    assert len(prod) == 71806 and prod.ids and prod.labels
    assert prod.embeddings.dtype == torch.float16
    mask = [i for i, did in enumerate(prod.ids) if did in train_set]
    calibration = VectorIndex(
        prod.embeddings[mask], [prod.ids[i] for i in mask],
        [prod.labels[i] for i in mask], normalized=True,
    )
    assert len(calibration) == 68962

    def check(name, index, vectors, *, gated=False):
        assert index.ids is not None
        index.num_threads = threads
        hits = knn_vote(
            vectors, query_ids, [], index, k=1,
            distance_cutoff=0.25 if gated else 2.0,
            min_length_ratio=0.60 if gated else None,
            query_lengths=[query_lengths[q] for q in query_ids] if gated else None,
            id_to_annotation={}, idx_to_annotation={},
        )
        actual = [
            (p.query_id, index.ids[p.top1_db_idx], p.predicted_annotation) for p in hits
        ]
        distances = np.asarray([p.distance for p in hits])
        with (FIXTURES / f"{name}.tsv").open(newline="") as file:
            frozen = list(csv.DictReader(file, delimiter="\t"))
        expected = [
            (r["query_id"], r["top1_db_id"], r["predicted_annotation"]) for r in frozen
        ]
        different = [a[0] for a, b in zip(actual, expected, strict=True) if a != b]
        assert not different, (name, different)
        error = float(np.abs(distances - [float(r["distance"]) for r in frozen]).max())
        assert error < 1e-5, (name, error)
        return {
            "reference_rows": len(index),
            "matching_queries": len(expected),
            "max_frozen_distance_delta": error,
            "assigned": sum(row[2] != "unknown" for row in expected),
            "correct": sum(row[2] == label for row, label in zip(expected, truth, strict=True)),
            "unknown": sum(row[2] == "unknown" for row in expected),
            "self_retrievals": sum(row[0] == row[1] for row in expected),
        }

    result = {
        "production_fp32": check("production_fp32", prod, queries, gated=True),
        "calibration_fp32": check("calibration_fp32", calibration, queries),
    }
    train_rows = [store.id_to_idx[did] for did in train_ids]
    for seed in (40, 41, 42):
        if seed != 40:
            head = ProjectionHead.load(root / HEAD.replace("seed40", f"seed{seed}"))
            queries = project(head, store.embeddings, query_rows, desc=None)
        train = VectorIndex(
            project(head, store.embeddings, train_rows, desc=None), train_ids,
            [sf[labels[row]] for row in train_rows], normalized=True,
        )
        key = f"table1_seed{seed}"
        result[key] = check(key, train, queries)
    return result


def worker(args):
    import torch

    from contrasted.data import EmbeddingStore
    from contrasted.projection import ProjectionHead, project
    from contrasted.search import VectorIndex

    torch.set_num_threads(args.threads)
    root = args.root
    stage, implementation, n = args.worker
    n = int(n)
    if stage in {"annotation", "legacy"}:
        start = perf_counter()
    head = ProjectionHead.load(root / HEAD) if stage != "annotation" else None
    store = EmbeddingStore.from_dir(root / STORE) if stage != "annotation" or not n else None
    if n == 0:
        n = len(store.ids)
    selection = slice(0, n)
    if stage == "projection":
        project(head, store.embeddings, slice(0, 32), desc=None)
        start = perf_counter()
        vectors = project(head, store.embeddings, selection, desc=None)
        assert len(vectors) == n
    elif stage == "lookup":
        vectors = project(head, store.embeddings, selection, desc=None)
        index = VectorIndex.load(root / INDEX)
        index.search(vectors[:32], 1, num_threads=args.threads)
        start = perf_counter()
        _, rows = index.search(vectors, 1, num_threads=args.threads)
        assert len(rows) == n
    elif stage == "annotation":
        from contrasted.annotate import AnnotateConfig, annotate

        predictions = annotate(AnnotateConfig(
            input=args.queries,
            embedding_dir=root / STORE, head=root / HEAD, index=root / INDEX,
            device="cpu", num_threads=args.threads,
        ))
        assert len(predictions) == n
    else:
        from contrasted.annotate import knn_vote
        from contrasted.data import load_domain_lengths_from_fasta

        lengths = load_domain_lengths_from_fasta(args.queries)
        ids = store.ids[:n]
        index = VectorIndex.load(root / INDEX)
        vectors = project(head, store.embeddings, list(range(n)), desc="Projecting")
        predictions = knn_vote(
            vectors, ids, [], index, k=1, distance_cutoff=0.25,
            min_length_ratio=0.60, query_lengths=[lengths[did] for did in ids],
            id_to_annotation={}, idx_to_annotation={},
        )
        assert len(predictions) == n

    elapsed = perf_counter() - start
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "stage": stage, "implementation": implementation, "threads": args.threads,
        "domains": n,
        "seconds": round(elapsed, 4), "domains_per_second": round(n / elapsed, 1),
        "peak_rss_mb": round(rss / (1e6 if sys.platform == "darwin" else 1e6 / 1024), 1),
        "torch_version": str(torch.__version__),
    }


def _cpu_name():
    if sys.platform == "darwin":
        info = subprocess.check_output(["system_profiler", "SPHardwareDataType"], text=True)
        return next((line.partition(":")[2].strip() for line in info.splitlines()
                     if line.strip().startswith(("Chip:", "Processor Name:"))), platform.machine())
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        return next((line.partition(":")[2].strip() for line in cpuinfo.read_text().splitlines()
                     if line.startswith("model name")), platform.machine())
    return platform.processor() or platform.machine()


def benchmark(args):
    from contrasted.data import load_domain_lengths_from_fasta

    lengths = load_domain_lengths_from_fasta(args.root / S100_FASTA)
    ids = (args.root / STORE / "ids.txt").read_text().split()
    if hasattr(os, "sched_getaffinity"):
        all_threads = len(os.sched_getaffinity(0))
    else:
        all_threads = os.cpu_count() or 1
    rows = []
    with tempfile.TemporaryDirectory(prefix="contrasted-benchmark-") as directory:
        folder = Path(directory)
        for threads in dict.fromkeys((1, all_threads)):
            env = os.environ.copy()
            for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                        "VECLIB_MAXIMUM_THREADS"):
                env[key] = str(threads)
            runs = [(stage, "release", n)
                    for stage, counts in (
                        ("projection", (10_000, len(ids))),
                        ("lookup", (10_000,)),
                        ("annotation", (10_000, len(ids))),
                    )
                    for n in counts]
            if args.baseline_src is not None:
                runs += [("legacy", "pre-release-fp16", n) for n in (10_000, len(ids))]
            for stage, implementation, n in runs:
                fasta = folder / f"{n}.fasta"
                if not fasta.exists():
                    # Query projection uses the cached embeddings. This FASTA provides
                    # the exact residue counts and order without reloading sequences.
                    fasta.write_text("".join(f">{did}\n{'X' * lengths[did]}\n" for did in ids[:n]))
                cmd = [sys.executable, __file__, "--root", str(args.root), "--threads",
                       str(threads), "--worker", stage, implementation, str(n), "--queries", str(fasta)]
                worker_env = env.copy()
                if stage == "legacy":
                    source = args.baseline_src.resolve()
                    worker_env["PYTHONPATH"] = os.pathsep.join((str(source), str(source.parent)))
                output = subprocess.check_output(cmd, env=worker_env, text=True)
                row = json.loads(output)
                rows.append(row)
                print(json.dumps(row), file=sys.stderr, flush=True)
    return {"cpu": _cpu_name(), "os": platform.platform(), "all_threads": all_threads,
            "measurements": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--benchmark-only", action="store_true")
    parser.add_argument("--baseline-src", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--queries", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(args)))
        return
    result = {}
    if not args.benchmark_only:
        result["equivalence"] = verify(args.root, args.threads)
    if not args.verify_only:
        result["benchmark"] = benchmark(args)
    report = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report)
    print(report, end="")


if __name__ == "__main__":
    main()
